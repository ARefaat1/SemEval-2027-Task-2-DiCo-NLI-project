"""Stateless TagTree Ensemble API service (deployed as 2 replicas behind Nginx).

Responsibilities:
  - API key authentication (X-API-Key, constant-time compare, never logged).
  - Strict input validation and length/batch limits.
  - Redis read-through cache (non-degraded full-ensemble predictions only).
  - Parallel fan-out to the 3 fp32 model shards with per-shard timeouts and retries.
  - Exact recorded calibration blending for ens_cv5_slsqp_check (no dev recalibration).
  - Automatic fallback to tfidf_pair_lr marked ``degraded: true`` when ANY shard
    is down, unhealthy, or exceeds timeout (never serves a partial ensemble).
  - Async bulk job submission into Postgres + Redis queue for the worker.
  - Audit logging to Postgres and Prometheus metrics at /metrics.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Optional

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field

from deploy.common.blend import blend_shard_logits
from deploy.common.config import (
    CALIBRATION_VERSION,
    ENSEMBLE_ID,
    SHARD_ORDER,
    ApiSettings,
)
from deploy.common.db import DatabaseStore
from deploy.common.fallback import TfidfFallbackClassifier

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("api_service")

JOB_QUEUE_KEY = "tagtree:jobs:queue"

API_REQUESTS = Counter(
    "tagtree_api_requests_total",
    "Total API requests by endpoint, status, and mode",
    ["endpoint", "status", "mode"],
)
API_DEGRADED = Counter(
    "tagtree_degraded_requests_total",
    "Total requests served by the TF-IDF degraded fallback",
    ["reason_type"],
)
API_CACHE = Counter(
    "tagtree_cache_events_total",
    "Redis cache outcomes",
    ["outcome"],
)
API_LATENCY = Histogram(
    "tagtree_request_duration_seconds",
    "End-to-end classify request latency in seconds",
    ["mode"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 15.0),
)
API_SHARD_LATENCY = Histogram(
    "tagtree_shard_call_duration_seconds",
    "API-observed per-shard HTTP latency in seconds",
    ["shard"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0),
)
API_SHARD_ERRORS = Counter(
    "tagtree_shard_errors_total",
    "Errors calling model shards from the API",
    ["shard", "error_type"],
)
API_SHARD_UP = Gauge(
    "tagtree_shard_up",
    "Latest observed availability of each model shard (1=up, 0=down)",
    ["shard"],
)


class TagPairInput(BaseModel):
    text1: str = Field(..., min_length=1)
    text2: str = Field(..., min_length=1)


class ClassifyRequest(TagPairInput):
    bypass_cache: bool = False


class ClassifyResponse(BaseModel):
    request_id: str
    text1: str
    text2: str
    label: str
    confidence: float
    probabilities: dict[str, float]
    tag_action: str
    action_summary: str
    model_source: str
    degraded: bool
    degraded_reason: Optional[str] = None
    cache_hit: bool
    latency_ms: float
    replica_id: str
    shard_latencies_ms: Optional[dict[str, float]] = None


class BatchJobRequest(BaseModel):
    pairs: list[TagPairInput] = Field(..., min_length=1)


def _cache_key(text1: str, text2: str) -> str:
    payload = json.dumps([text1, text2], ensure_ascii=False).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    return f"tagtree:cache:{CALIBRATION_VERSION}:{digest}"


def _clean_pair(text1: str, text2: str, max_chars: int) -> tuple[str, str]:
    t1 = text1.strip()
    t2 = text2.strip()
    if not t1 or not t2:
        raise HTTPException(status_code=422, detail="text1 and text2 must be non-empty after trimming.")
    if len(t1) > max_chars or len(t2) > max_chars:
        raise HTTPException(
            status_code=422,
            detail=f"Input length exceeds limit of {max_chars} characters per tag.",
        )
    return t1, t2


async def _call_single_shard(
    client: httpx.AsyncClient,
    shard: str,
    url: str,
    text1: str,
    text2: str,
    timeout_s: float,
    max_retries: int,
) -> tuple[str, list[float], float]:
    last_err = "unknown error"
    t0 = time.perf_counter()
    for attempt in range(max_retries + 1):
        try:
            resp = await client.post(
                f"{url}/predict",
                json={"text1": text1, "text2": text2},
                timeout=timeout_s,
            )
            if resp.status_code == 200:
                data = resp.json()
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                API_SHARD_LATENCY.labels(shard=shard).observe(elapsed_ms / 1000.0)
                API_SHARD_UP.labels(shard=shard).set(1)
                return shard, [float(x) for x in data["logits"]], round(elapsed_ms, 2)
            last_err = f"HTTP {resp.status_code}"
            if resp.status_code not in (502, 503, 504):
                API_SHARD_ERRORS.labels(shard=shard, error_type=f"http_{resp.status_code}").inc()
                break
            API_SHARD_ERRORS.labels(shard=shard, error_type=f"http_{resp.status_code}").inc()
        except httpx.TimeoutException:
            last_err = f"timeout>{timeout_s}s"
            API_SHARD_ERRORS.labels(shard=shard, error_type="timeout").inc()
        except httpx.HTTPError as exc:
            last_err = type(exc).__name__
            API_SHARD_ERRORS.labels(shard=shard, error_type="transport").inc()

        if attempt < max_retries:
            await asyncio.sleep(0.1 * (attempt + 1))

    API_SHARD_UP.labels(shard=shard).set(0)
    raise RuntimeError(f"{shard}:{last_err}")


def create_api_app(
    settings: Optional[ApiSettings] = None,
    redis_client: Any = None,
    db_store: Optional[DatabaseStore] = None,
    fallback: Optional[TfidfFallbackClassifier] = None,
    http_client: Optional[httpx.AsyncClient] = None,
) -> FastAPI:
    cfg = settings or ApiSettings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.fallback is None:
            app.state.fallback = TfidfFallbackClassifier(
                train_csv_path=cfg.train_csv_path,
                artifact_path=cfg.fallback_artifact_path,
                seed=42,
            )
        if app.state.redis is None and cfg.redis_url:
            try:
                import redis

                app.state.redis = redis.Redis.from_url(
                    cfg.redis_url,
                    decode_responses=True,
                    socket_connect_timeout=2,
                    socket_timeout=2,
                )
            except Exception as exc:
                logger.warning("Redis client init failed: %s", exc)
                app.state.redis = None

        if app.state.db is None:
            app.state.db = DatabaseStore(cfg.database_url)
        app.state.db.init_schema()

        owns_http = app.state.http is None
        if owns_http:
            app.state.http = httpx.AsyncClient()
        try:
            yield
        finally:
            if owns_http and app.state.http is not None:
                await app.state.http.aclose()

    app = FastAPI(title="TagTree DiCo-NLI Ensemble API", version="1.0.0", lifespan=lifespan)
    app.state.settings = cfg
    app.state.redis = redis_client
    app.state.db = db_store
    app.state.fallback = fallback
    app.state.http = http_client

    def require_api_key(x_api_key: Optional[str] = Header(default=None, alias="X-API-Key")) -> None:
        expected = app.state.settings.api_key
        if not expected:
            raise HTTPException(status_code=503, detail="API key is not configured on server.")
        if not x_api_key or not hmac.compare_digest(x_api_key, expected):
            raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key header.")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "replica_id": app.state.settings.replica_id}

    @app.get("/ready")
    def ready() -> dict[str, object]:
        fb_ready = app.state.fallback is not None
        if not fb_ready:
            raise HTTPException(status_code=503, detail="Fallback classifier not initialized.")
        return {
            "status": "ready",
            "replica_id": app.state.settings.replica_id,
            "ensemble_id": ENSEMBLE_ID,
            "fallback_ready": fb_ready,
        }

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/api/v1/status", dependencies=[Depends(require_api_key)])
    async def system_status() -> dict[str, object]:
        s: ApiSettings = app.state.settings
        client: httpx.AsyncClient = app.state.http

        async def probe(shard: str, url: str) -> tuple[str, dict[str, object]]:
            try:
                resp = await client.get(f"{url}/ready", timeout=2.0)
                ok = resp.status_code == 200
                API_SHARD_UP.labels(shard=shard).set(1 if ok else 0)
                return shard, {"ready": ok, "status_code": resp.status_code}
            except Exception as exc:
                API_SHARD_UP.labels(shard=shard).set(0)
                return shard, {"ready": False, "error": type(exc).__name__}

        shard_results = dict(
            await asyncio.gather(*(probe(sh, s.shard_urls[sh]) for sh in SHARD_ORDER))
        )
        redis_ok = False
        if app.state.redis is not None:
            try:
                redis_ok = bool(app.state.redis.ping())
            except Exception:
                redis_ok = False
        db_ok = bool(app.state.db and app.state.db.ping())

        all_shards_ready = all(v["ready"] for v in shard_results.values())
        return {
            "replica_id": s.replica_id,
            "ensemble_id": ENSEMBLE_ID,
            "mode": "ensemble" if all_shards_ready else "degraded_fallback",
            "shards": shard_results,
            "redis_ok": redis_ok,
            "database_ok": db_ok,
            "fallback_ready": app.state.fallback is not None,
        }

    @app.post("/api/v1/classify", response_model=ClassifyResponse, dependencies=[Depends(require_api_key)])
    async def classify(req: ClassifyRequest) -> ClassifyResponse:
        s: ApiSettings = app.state.settings
        t1, t2 = _clean_pair(req.text1, req.text2, s.max_text_chars)
        request_id = str(uuid.uuid4())
        t0 = time.perf_counter()

        # 1. Check Redis cache (only non-degraded full-ensemble predictions are cached)
        ckey = _cache_key(t1, t2)
        if not req.bypass_cache and app.state.redis is not None:
            try:
                cached_raw = app.state.redis.get(ckey)
                if cached_raw:
                    cached = json.loads(cached_raw)
                    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    API_CACHE.labels(outcome="hit").inc()
                    API_REQUESTS.labels(endpoint="classify", status="200", mode="cached").inc()
                    API_LATENCY.labels(mode="cached").observe(latency_ms / 1000.0)
                    result = ClassifyResponse(
                        request_id=request_id,
                        text1=t1,
                        text2=t2,
                        label=cached["label"],
                        confidence=cached["confidence"],
                        probabilities=cached["probabilities"],
                        tag_action=cached["tag_action"],
                        action_summary=cached["action_summary"],
                        model_source=ENSEMBLE_ID,
                        degraded=False,
                        degraded_reason=None,
                        cache_hit=True,
                        latency_ms=latency_ms,
                        replica_id=s.replica_id,
                        shard_latencies_ms=None,
                    )
                    if app.state.db:
                        app.state.db.log_classification(
                            {
                                "request_id": request_id,
                                "text1_len": len(t1),
                                "text2_len": len(t2),
                                "label": result.label,
                                "confidence": result.confidence,
                                "tag_action": result.tag_action,
                                "model_source": result.model_source,
                                "degraded": False,
                                "degraded_reason": None,
                                "cache_hit": True,
                                "latency_ms": latency_ms,
                                "replica_id": s.replica_id,
                            }
                        )
                    return result
                API_CACHE.labels(outcome="miss").inc()
            except Exception as exc:
                API_CACHE.labels(outcome="error").inc()
                logger.warning("Redis cache read error (continuing uncached): %s", exc)

        # 2. Fan out in parallel to all 3 fp32 model shards
        client: httpx.AsyncClient = app.state.http
        tasks = [
            _call_single_shard(
                client,
                shard,
                s.shard_urls[shard],
                t1,
                t2,
                s.shard_timeout_seconds,
                s.shard_max_retries,
            )
            for shard in SHARD_ORDER
        ]
        outcomes = await asyncio.gather(*tasks, return_exceptions=True)

        shard_logits: dict[str, list[float]] = {}
        shard_latencies: dict[str, float] = {}
        failures: list[str] = []

        for shard, item in zip(SHARD_ORDER, outcomes):
            if isinstance(item, Exception):
                failures.append(str(item))
            else:
                sh_name, logits, sh_ms = item
                shard_logits[sh_name] = logits
                shard_latencies[sh_name] = sh_ms

        # 3. Full ensemble path vs strict TF-IDF degraded fallback (never partial ensemble)
        if not failures:
            pred = blend_shard_logits(shard_logits)
            degraded = False
            degraded_reason = None
            model_source = ENSEMBLE_ID
            mode_label = "ensemble"

            if app.state.redis is not None:
                try:
                    app.state.redis.setex(ckey, s.cache_ttl_seconds, json.dumps(pred))
                except Exception as exc:
                    logger.warning("Redis cache write error: %s", exc)
        else:
            pred = app.state.fallback.predict_one(t1, t2)
            degraded = True
            degraded_reason = "Model shard(s) unavailable or slow: " + ", ".join(failures)
            model_source = "fallback_tfidf_pair_lr"
            mode_label = "degraded"
            reason_type = "timeout" if any("timeout" in f for f in failures) else "shard_down"
            API_DEGRADED.labels(reason_type=reason_type).inc()

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        API_REQUESTS.labels(endpoint="classify", status="200", mode=mode_label).inc()
        API_LATENCY.labels(mode=mode_label).observe(latency_ms / 1000.0)

        if app.state.db:
            app.state.db.log_classification(
                {
                    "request_id": request_id,
                    "text1_len": len(t1),
                    "text2_len": len(t2),
                    "label": pred["label"],
                    "confidence": pred["confidence"],
                    "tag_action": pred["tag_action"],
                    "model_source": model_source,
                    "degraded": degraded,
                    "degraded_reason": degraded_reason,
                    "cache_hit": False,
                    "latency_ms": latency_ms,
                    "replica_id": s.replica_id,
                }
            )

        return ClassifyResponse(
            request_id=request_id,
            text1=t1,
            text2=t2,
            label=str(pred["label"]),
            confidence=float(pred["confidence"]),
            probabilities=dict(pred["probabilities"]),  # type: ignore[arg-type]
            tag_action=str(pred["tag_action"]),
            action_summary=str(pred["action_summary"]),
            model_source=model_source,
            degraded=degraded,
            degraded_reason=degraded_reason,
            cache_hit=False,
            latency_ms=latency_ms,
            replica_id=s.replica_id,
            shard_latencies_ms=shard_latencies if not degraded else None,
        )

    @app.post("/api/v1/jobs", status_code=202, dependencies=[Depends(require_api_key)])
    def submit_batch_job(req: BatchJobRequest) -> dict[str, Any]:
        s: ApiSettings = app.state.settings
        if len(req.pairs) > s.max_batch_size:
            raise HTTPException(
                status_code=422,
                detail=f"Batch exceeds maximum allowed size of {s.max_batch_size} pairs.",
            )
        cleaned = []
        for pair in req.pairs:
            t1, t2 = _clean_pair(pair.text1, pair.text2, s.max_text_chars)
            cleaned.append({"text1": t1, "text2": t2})

        if not app.state.db or not app.state.db.enabled:
            raise HTTPException(status_code=503, detail="Database is unavailable for batch jobs.")
        if app.state.redis is None:
            raise HTTPException(status_code=503, detail="Redis queue is unavailable for batch jobs.")

        job = app.state.db.create_job(cleaned)
        try:
            app.state.redis.rpush(JOB_QUEUE_KEY, job["job_id"])
        except Exception as exc:
            app.state.db.update_job_progress(
                job["job_id"],
                status="failed",
                completed_pairs=0,
                degraded_count=0,
                error_message=f"Queue push failed: {exc}",
            )
            raise HTTPException(status_code=503, detail="Failed to enqueue batch job.") from exc

        API_REQUESTS.labels(endpoint="jobs_create", status="202", mode="async").inc()
        return job

    @app.get("/api/v1/jobs/{job_id}", dependencies=[Depends(require_api_key)])
    def get_batch_job(job_id: str) -> dict[str, Any]:
        if not app.state.db or not app.state.db.enabled:
            raise HTTPException(status_code=503, detail="Database is unavailable.")
        job = app.state.db.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found.")
        return job

    @app.get("/api/v1/jobs", dependencies=[Depends(require_api_key)])
    def list_batch_jobs(limit: int = 10) -> dict[str, Any]:
        if not app.state.db or not app.state.db.enabled:
            raise HTTPException(status_code=503, detail="Database is unavailable.")
        bounded = max(1, min(limit, 50))
        return {"jobs": app.state.db.list_recent_jobs(limit=bounded)}

    return app


app = create_api_app()
