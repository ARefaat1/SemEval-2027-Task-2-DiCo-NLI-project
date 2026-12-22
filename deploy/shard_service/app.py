"""FP32 model shard service for one 5-fold backbone of ens_cv5_slsqp_check.

Runs strictly in float32 (no quantization, no bf16) using the repository's
``EquivariantDiCoCrossEncoder`` architecture. Each shard loads its 5 fold
checkpoints once and returns the 5-fold mean 4-class logits per request.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

try:
    import resource
except ImportError:  # pragma: no cover - Windows
    resource = None  # type: ignore[assignment]

import torch
from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field
from transformers import AutoTokenizer

from deploy.common.config import SHARD_META
from models.equivariant_nli import EquivariantDiCoCrossEncoder

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("shard_service")

SHARD_REQUESTS = Counter("shard_requests_total", "Total shard predict requests", ["shard", "status"])
SHARD_LATENCY = Histogram(
    "shard_inference_seconds",
    "Shard 5-fold inference latency in seconds",
    ["shard"],
    buckets=(0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.5, 5.0, 10.0),
)
SHARD_READY_GAUGE = Gauge("shard_ready", "1 if all 5 fold models are loaded and ready", ["shard"])
SHARD_FOLDS_LOADED = Gauge("shard_folds_loaded", "Number of fold models loaded in memory", ["shard"])
SHARD_RSS_BYTES = Gauge("shard_process_rss_bytes", "Resident set size in bytes", ["shard"])


class PredictRequest(BaseModel):
    text1: str = Field(..., min_length=1, max_length=256)
    text2: str = Field(..., min_length=1, max_length=256)


class PredictResponse(BaseModel):
    shard: str
    model_name: str
    folds_used: int
    dtype: str
    logits: list[float]
    latency_ms: float


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _current_rss_bytes() -> int:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    try:
        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
    except Exception:
        return 0


class BackboneShardEngine:
    """Holds the tokenizer and all 5 fp32 fold models for one backbone."""

    def __init__(
        self,
        shard_name: str,
        weights_dir: Path,
        manifest_path: Optional[Path] = None,
        max_length: int = 64,
        num_threads: int = 1,
        verify_checksums: bool = True,
    ) -> None:
        if shard_name not in SHARD_META:
            raise ValueError(f"Unknown shard '{shard_name}'. Expected one of {list(SHARD_META)}")
        meta = SHARD_META[shard_name]
        self.shard_name = shard_name
        self.model_name = str(meta["model_name"])
        self.release_prefix = str(meta["release_prefix"])
        self.num_folds = int(meta["folds"])
        self.weights_dir = weights_dir
        self.manifest_path = manifest_path
        self.max_length = max_length
        self.num_threads = max(1, num_threads)
        self.verify_checksums = verify_checksums

        self.tokenizer = None
        self.models: list[EquivariantDiCoCrossEncoder] = []
        self.ready = False
        self.load_error: Optional[str] = None
        self._infer_lock = threading.Lock()

    def _expected_hashes(self) -> dict[str, str]:
        if not self.manifest_path or not self.manifest_path.exists():
            return {}
        data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        return {
            f["release_asset_name"]: str(f["sha256"]).lower()
            for f in data.get("files", [])
            if f.get("backbone_key") == self.shard_name
        }

    def load(self) -> None:
        torch.set_num_threads(self.num_threads)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass

        expected = self._expected_hashes() if self.verify_checksums else {}
        logger.info(
            "Loading shard '%s' (%s, %d folds, fp32, threads=%d) from %s",
            self.shard_name,
            self.model_name,
            self.num_folds,
            self.num_threads,
            self.weights_dir,
        )
        t0 = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)

        loaded: list[EquivariantDiCoCrossEncoder] = []
        for fold in range(1, self.num_folds + 1):
            fname = f"{self.release_prefix}_fold{fold}.pt"
            ckpt_path = self.weights_dir / fname
            if not ckpt_path.exists():
                raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

            if fname in expected:
                actual = _sha256_file(ckpt_path).lower()
                if actual != expected[fname]:
                    raise ValueError(
                        f"SHA-256 mismatch for {fname}: expected {expected[fname]}, got {actual}"
                    )

            model = EquivariantDiCoCrossEncoder(
                model_name=self.model_name,
                use_nli_head=True,
                hidden_dim=512,
                dropout=0.15,
                multi_sample_dropout=5,
                gradient_checkpointing=False,
                load_pretrained_backbone=False,
            )
            state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            model.load_state_dict(state, strict=True)
            model.float()
            model.eval()
            loaded.append(model)
            SHARD_FOLDS_LOADED.labels(shard=self.shard_name).set(len(loaded))
            SHARD_RSS_BYTES.labels(shard=self.shard_name).set(_current_rss_bytes())
            logger.info("Shard '%s': loaded fold %d/%d", self.shard_name, fold, self.num_folds)

        self.models = loaded
        # Warm-up pass so lazy buffers are allocated before readiness turns green
        self.predict("Gray cat", "A cat")
        self.ready = True
        SHARD_READY_GAUGE.labels(shard=self.shard_name).set(1)
        SHARD_RSS_BYTES.labels(shard=self.shard_name).set(_current_rss_bytes())
        logger.info("Shard '%s' ready in %.2fs", self.shard_name, time.perf_counter() - t0)

    def predict(self, text1: str, text2: str) -> tuple[list[float], float]:
        if not self.models or self.tokenizer is None:
            raise RuntimeError("Shard models are not loaded.")
        t0 = time.perf_counter()
        ab = self.tokenizer(
            [text1], [text2], truncation=True, max_length=self.max_length, return_tensors="pt"
        )
        ba = self.tokenizer(
            [text2], [text1], truncation=True, max_length=self.max_length, return_tensors="pt"
        )
        ab_dict = dict(ab)
        ba_dict = dict(ba)

        with self._infer_lock, torch.inference_mode():
            logits_sum = torch.zeros((1, 4), dtype=torch.float32)
            for model in self.models:
                logits_sum += model(ab_dict, ba_dict)["logits"].float()
            mean_logits = (logits_sum / float(len(self.models))).squeeze(0).tolist()

        elapsed_s = time.perf_counter() - t0
        return [float(x) for x in mean_logits], elapsed_s * 1000.0


def create_shard_app(engine: Optional[BackboneShardEngine] = None) -> FastAPI:
    shard_name = engine.shard_name if engine else os.getenv("SHARD_NAME", "deberta")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.engine is None:
            eng = BackboneShardEngine(
                shard_name=os.getenv("SHARD_NAME", "deberta"),
                weights_dir=Path(os.getenv("WEIGHTS_DIR", "/weights")),
                manifest_path=Path(os.getenv("MANIFEST_PATH", "docs/bonus/weights_manifest.json")),
                max_length=int(os.getenv("MAX_LENGTH", "64")),
                num_threads=int(os.getenv("TORCH_NUM_THREADS", "1")),
                verify_checksums=os.getenv("VERIFY_CHECKSUMS", "true").lower() == "true",
            )
            app.state.engine = eng
            SHARD_READY_GAUGE.labels(shard=eng.shard_name).set(0)
            try:
                eng.load()
            except Exception as exc:
                eng.load_error = str(exc)
                logger.exception("Shard '%s' failed to load: %s", eng.shard_name, exc)
        yield

    app = FastAPI(title=f"TagTree Model Shard ({shard_name})", lifespan=lifespan)
    app.state.engine = engine

    @app.get("/health")
    def health() -> dict[str, object]:
        eng: Optional[BackboneShardEngine] = app.state.engine
        return {
            "status": "ok",
            "shard": eng.shard_name if eng else shard_name,
            "ready": bool(eng and eng.ready),
        }

    @app.get("/ready")
    def ready() -> dict[str, object]:
        eng: Optional[BackboneShardEngine] = app.state.engine
        if not eng or not eng.ready:
            raise HTTPException(
                status_code=503,
                detail=eng.load_error if eng and eng.load_error else "Shard still loading",
            )
        return {
            "status": "ready",
            "shard": eng.shard_name,
            "model_name": eng.model_name,
            "folds_loaded": len(eng.models),
            "dtype": "float32",
        }

    @app.post("/predict", response_model=PredictResponse)
    def predict(req: PredictRequest) -> PredictResponse:
        eng: Optional[BackboneShardEngine] = app.state.engine
        if not eng or not eng.ready:
            SHARD_REQUESTS.labels(shard=shard_name, status="503").inc()
            raise HTTPException(status_code=503, detail="Shard not ready")

        t1 = req.text1.strip()
        t2 = req.text2.strip()
        if not t1 or not t2:
            SHARD_REQUESTS.labels(shard=eng.shard_name, status="422").inc()
            raise HTTPException(status_code=422, detail="text1 and text2 must be non-empty")

        try:
            logits, latency_ms = eng.predict(t1, t2)
            SHARD_LATENCY.labels(shard=eng.shard_name).observe(latency_ms / 1000.0)
            SHARD_REQUESTS.labels(shard=eng.shard_name, status="200").inc()
            SHARD_RSS_BYTES.labels(shard=eng.shard_name).set(_current_rss_bytes())
            return PredictResponse(
                shard=eng.shard_name,
                model_name=eng.model_name,
                folds_used=len(eng.models),
                dtype="float32",
                logits=logits,
                latency_ms=round(latency_ms, 2),
            )
        except Exception as exc:
            SHARD_REQUESTS.labels(shard=eng.shard_name, status="500").inc()
            logger.exception("Shard '%s' inference error: %s", eng.shard_name, exc)
            raise HTTPException(status_code=500, detail="Inference failed") from exc

    @app.get("/metrics")
    def metrics() -> Response:
        eng: Optional[BackboneShardEngine] = app.state.engine
        if eng:
            SHARD_RSS_BYTES.labels(shard=eng.shard_name).set(_current_rss_bytes())
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app


app = create_shard_app()
