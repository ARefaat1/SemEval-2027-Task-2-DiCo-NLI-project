"""Phase 2 automated verification tests for TagTree DiCo-NLI deployment services."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Optional

import httpx
import numpy as np
import pandas as pd
import pytest
import torch
from fastapi.testclient import TestClient

from deploy.api_service.app import JOB_QUEUE_KEY, create_api_app
from deploy.common.blend import blend_shard_logits
from deploy.common.config import ApiSettings, ENSEMBLE_ID, SHARD_ORDER
from deploy.common.fallback import TfidfFallbackClassifier
from deploy.worker_service.worker import process_one_job
from evaluation_functions.scorer import score_files
from models.ensemble import align_logits_by_id, load_logits_npz
from models.equivariant_nli import EquivariantDiCoCrossEncoder

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAIN_CSV = REPO_ROOT / "final_data" / "train" / "dico_nli_train_track1_reference.csv"
DEV_CSV = REPO_ROOT / "final_data" / "dev" / "dico_nli_dev_track1_reference.csv"


class FakeRedis:
    def __init__(self) -> None:
        self.kv: dict[str, str] = {}
        self.lists: dict[str, list[str]] = {}

    def ping(self) -> bool:
        return True

    def get(self, key: str) -> Optional[str]:
        return self.kv.get(key)

    def setex(self, key: str, _ttl: int, value: str) -> None:
        self.kv[key] = value

    def rpush(self, key: str, value: str) -> int:
        self.lists.setdefault(key, []).append(value)
        return len(self.lists[key])

    def lpop(self, key: str) -> Optional[str]:
        arr = self.lists.get(key) or []
        return arr.pop(0) if arr else None


class FakeDB:
    def __init__(self) -> None:
        self.enabled = True
        self.logs: list[dict[str, Any]] = []
        self.jobs: dict[str, dict[str, Any]] = {}

    def init_schema(self) -> bool:
        return True

    def ping(self) -> bool:
        return True

    def log_classification(self, record: dict[str, Any]) -> None:
        self.logs.append(record)

    def create_job(self, pairs: list[dict[str, str]]) -> dict[str, Any]:
        job_id = f"job-{len(self.jobs) + 1}"
        rec = {
            "job_id": job_id,
            "status": "queued",
            "total_pairs": len(pairs),
            "completed_pairs": 0,
            "degraded_count": 0,
            "input_pairs": pairs,
            "results": None,
            "error_message": None,
            "created_at": "2026-12-22T00:00:00+00:00",
            "updated_at": "2026-12-22T00:00:00+00:00",
            "completed_at": None,
        }
        self.jobs[job_id] = rec
        return {k: rec[k] for k in ("job_id", "status", "total_pairs", "completed_pairs", "degraded_count", "created_at")}

    def get_job(self, job_id: str) -> Optional[dict[str, Any]]:
        return self.jobs.get(job_id)

    def list_recent_jobs(self, limit: int = 20) -> list[dict[str, Any]]:
        return list(self.jobs.values())[:limit]

    def update_job_progress(
        self,
        job_id: str,
        *,
        status: str,
        completed_pairs: int,
        degraded_count: int,
        results: Optional[list[dict[str, Any]]] = None,
        error_message: Optional[str] = None,
    ) -> None:
        rec = self.jobs[job_id]
        rec["status"] = status
        rec["completed_pairs"] = completed_pairs
        rec["degraded_count"] = degraded_count
        if results is not None:
            rec["results"] = results
        rec["error_message"] = error_message


@pytest.fixture(scope="module")
def real_fallback() -> TfidfFallbackClassifier:
    return TfidfFallbackClassifier(train_csv_path=TRAIN_CSV, artifact_path=None, seed=42)


def test_blend_matches_recorded_ens_cv5_slsqp_check_660_of_660() -> None:
    """deploy.common.blend reproduces all 660/660 recorded dev predictions with lexical dropped."""
    dev_df = pd.read_csv(DEV_CSV, dtype=str, keep_default_na=False)
    dev_ids = dev_df["instance_id"].to_numpy()
    recorded = pd.read_csv(
        REPO_ROOT / "experiments" / "ens_cv5_slsqp_check" / "dev_predictions.csv", dtype=str
    ).set_index("instance_id")["label"]

    runs = {
        "deberta": REPO_ROOT / "experiments" / "cv5_eq_deberta_v3_base_nli" / "dev_logits.npz",
        "roberta": REPO_ROOT / "experiments" / "cv5_eq_roberta_base_nli" / "dev_logits.npz",
        "modernbert": REPO_ROOT / "experiments" / "cv5_eq_modernbert_base" / "dev_logits.npz",
    }
    aligned = {
        key: align_logits_by_id(dev_ids, *load_logits_npz(path))
        for key, path in runs.items()
    }

    matches = 0
    for i, iid in enumerate(dev_ids):
        out = blend_shard_logits({k: aligned[k][i] for k in SHARD_ORDER})
        if out["label"] == recorded[iid]:
            matches += 1
        assert abs(sum(out["probabilities"].values()) - 1.0) < 1e-4

    assert matches == len(dev_ids) == 660


def test_tfidf_fallback_matches_repo_baseline_score(real_fallback: TfidfFallbackClassifier) -> None:
    """TF-IDF fallback reproduces the documented tfidf_pair_lr dev score (~0.5495 W-F1)."""
    dev_df = pd.read_csv(DEV_CSV, dtype=str, keep_default_na=False)
    preds = real_fallback.predict_batch(dev_df["text1"].tolist(), dev_df["text2"].tolist())

    with tempfile.TemporaryDirectory() as tmp:
        pred_path = Path(tmp) / "preds.csv"
        pd.DataFrame({"instance_id": dev_df["instance_id"], "label": preds}).to_csv(pred_path, index=False)
        report = score_files(DEV_CSV, pred_path, output_dir=None, write_outputs=False)

    assert abs(report.weighted_f1 - 0.5495) < 0.002
    one = real_fallback.predict_one("Gray cat", "A cat")
    assert one["label"] in ("EQUIVALENCE", "FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT", "NEGATIVE_OTHER")
    assert one["tag_action"]


def test_from_config_checkpoint_load_matches_from_pretrained() -> None:
    """Loading a saved .pt into load_pretrained_backbone=False produces bit-identical logits."""
    ckpt = REPO_ROOT / "experiments" / "retrain_cv5_eq_roberta_base_nli" / "model_fold1.pt"
    if not ckpt.exists():
        pytest.skip("Retrained checkpoint not present locally.")

    hf_cache = REPO_ROOT / ".venv" / "cache" / "hf"
    if hf_cache.exists():
        os.environ.setdefault("HF_HOME", str(hf_cache))
        os.environ.setdefault("HF_HUB_OFFLINE", "1")

    from transformers import AutoTokenizer

    model_name = "cross-encoder/nli-roberta-base"
    tok = AutoTokenizer.from_pretrained(model_name)
    state = torch.load(ckpt, map_location="cpu", weights_only=True)

    m_cfg = EquivariantDiCoCrossEncoder(model_name, use_nli_head=True, load_pretrained_backbone=False).eval()
    m_cfg.load_state_dict(state, strict=True)

    m_pre = EquivariantDiCoCrossEncoder(model_name, use_nli_head=True, load_pretrained_backbone=True).eval()
    m_pre.load_state_dict(state, strict=True)

    ab = dict(tok(["Gray cat"], ["A cat"], truncation=True, max_length=64, return_tensors="pt"))
    ba = dict(tok(["A cat"], ["Gray cat"], truncation=True, max_length=64, return_tensors="pt"))
    with torch.inference_mode():
        z_cfg = m_cfg(ab, ba)["logits"]
        z_pre = m_pre(ab, ba)["logits"]

    max_diff = float((z_cfg - z_pre).abs().max().item())
    assert max_diff < 1e-6


def _build_test_client(real_fallback: TfidfFallbackClassifier, shard_state: dict[str, str]):
    """Construct an API TestClient backed by an in-memory mock transport for the 3 shards."""
    calls: dict[str, int] = {"deberta": 0, "roberta": 0, "modernbert": 0}
    fixed_logits = {
        "deberta": [-0.5, 3.2, -1.2, -1.5],
        "roberta": [-0.4, 2.8, -1.0, -1.4],
        "modernbert": [-0.2, 2.5, -0.9, -1.1],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        shard = host.replace("shard-", "")
        mode = shard_state[shard]
        if request.url.path == "/ready":
            if mode == "ok":
                return httpx.Response(200, json={"status": "ready", "shard": shard})
            return httpx.Response(503, json={"detail": "down"})

        calls[shard] += 1
        if mode == "ok":
            return httpx.Response(200, json={"shard": shard, "logits": fixed_logits[shard], "folds_used": 5, "latency_ms": 12.0})
        if mode == "timeout":
            raise httpx.ReadTimeout("simulated shard timeout")
        if mode == "down":
            raise httpx.ConnectError("simulated shard offline")
        return httpx.Response(503, json={"detail": "shard unavailable"})

    transport = httpx.MockTransport(handler)
    async_client = httpx.AsyncClient(transport=transport)
    fake_redis = FakeRedis()
    fake_db = FakeDB()
    settings = ApiSettings(
        replica_id="test-api-1",
        api_key="test-secret-key",
        max_text_chars=256,
        max_batch_size=50,
        shard_urls={
            "deberta": "http://shard-deberta:8001",
            "roberta": "http://shard-roberta:8002",
            "modernbert": "http://shard-modernbert:8003",
        },
        shard_timeout_seconds=1.0,
        shard_max_retries=1,
        redis_url="",
        cache_ttl_seconds=3600,
        database_url="",
        train_csv_path=str(TRAIN_CSV),
        fallback_artifact_path="",
    )
    app = create_api_app(
        settings=settings,
        redis_client=fake_redis,
        db_store=fake_db,
        fallback=real_fallback,
        http_client=async_client,
    )
    return TestClient(app), fake_redis, fake_db, calls


def test_api_auth_limits_cache_degraded_recovery_and_worker(real_fallback: TfidfFallbackClassifier) -> None:
    shard_state = {"deberta": "ok", "roberta": "ok", "modernbert": "ok"}
    client, fake_redis, fake_db, calls = _build_test_client(real_fallback, shard_state)
    headers = {"X-API-Key": "test-secret-key"}

    with client:
        # 1. Health & metrics are accessible without auth
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 200
        assert "tagtree_api_requests_total" in client.get("/metrics").text

        # 2. Auth enforcement
        assert client.post("/api/v1/classify", json={"text1": "Gray cat", "text2": "A cat"}).status_code == 401
        assert client.post(
            "/api/v1/classify",
            headers={"X-API-Key": "wrong-key"},
            json={"text1": "Gray cat", "text2": "A cat"},
        ).status_code == 401

        # 3. Input limits enforcement
        assert client.post("/api/v1/classify", headers=headers, json={"text1": "   ", "text2": "A cat"}).status_code == 422
        assert client.post("/api/v1/classify", headers=headers, json={"text1": "x" * 257, "text2": "A cat"}).status_code == 422
        too_big = {"pairs": [{"text1": "a", "text2": "b"}] * 51}
        assert client.post("/api/v1/jobs", headers=headers, json=too_big).status_code == 422

        # 4. Normal ensemble call -> cache miss then cache hit
        r1 = client.post("/api/v1/classify", headers=headers, json={"text1": "Gray cat", "text2": "A cat"})
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["degraded"] is False
        assert d1["cache_hit"] is False
        assert d1["model_source"] == ENSEMBLE_ID
        assert d1["label"] == "FORWARD_ENTAILMENT"
        assert d1["tag_action"] == "LINK_A_CHILD_OF_B"
        assert calls == {"deberta": 1, "roberta": 1, "modernbert": 1}

        r2 = client.post("/api/v1/classify", headers=headers, json={"text1": "Gray cat", "text2": "A cat"})
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["cache_hit"] is True
        assert d2["degraded"] is False
        assert calls == {"deberta": 1, "roberta": 1, "modernbert": 1}

        # 5. Single shard down -> strict degraded fallback (never partial ensemble) & does NOT poison cache
        shard_state["modernbert"] = "down"
        r3 = client.post("/api/v1/classify", headers=headers, json={"text1": "dressed in", "text2": "wearing"})
        assert r3.status_code == 200
        d3 = r3.json()
        assert d3["degraded"] is True
        assert d3["model_source"] == "fallback_tfidf_pair_lr"
        assert "modernbert" in (d3["degraded_reason"] or "")
        assert d3["cache_hit"] is False

        # 6. Timeout on shard -> degraded fallback
        shard_state["modernbert"] = "timeout"
        r4 = client.post("/api/v1/classify", headers=headers, json={"text1": "dressed in", "text2": "wearing"})
        assert r4.status_code == 200
        assert r4.json()["degraded"] is True
        assert "timeout" in (r4.json()["degraded_reason"] or "")

        # 7. Recovery -> shard back up, previous degraded pair was NOT cached so live ensemble runs
        shard_state["modernbert"] = "ok"
        r5 = client.post("/api/v1/classify", headers=headers, json={"text1": "dressed in", "text2": "wearing"})
        assert r5.status_code == 200
        d5 = r5.json()
        assert d5["degraded"] is False
        assert d5["cache_hit"] is False
        assert d5["model_source"] == ENSEMBLE_ID

        # 8. Async bulk job + worker processing
        jresp = client.post(
            "/api/v1/jobs",
            headers=headers,
            json={"pairs": [{"text1": "Gray cat", "text2": "A cat"}, {"text1": "dressed in", "text2": "wearing"}]},
        )
        assert jresp.status_code == 202
        job_id = jresp.json()["job_id"]
        assert fake_redis.lpop(JOB_QUEUE_KEY) == job_id

        # Run worker helper against the TestClient directly
        worker_out = process_one_job(
            job_id=job_id,
            db=fake_db,
            http_client=client,  # type: ignore[arg-type]
            api_base_url="",
            api_key="test-secret-key",
        )
        assert worker_out["status"] == "completed"
        assert worker_out["completed_pairs"] == 2
        assert worker_out["degraded_count"] == 0

        poll = client.get(f"/api/v1/jobs/{job_id}", headers=headers)
        assert poll.status_code == 200
        jdata = poll.json()
        assert jdata["status"] == "completed"
        assert len(jdata["results"]) == 2

        # 9. Metrics reflect degraded events and shard health
        metrics_text = client.get("/metrics").text
        assert "tagtree_degraded_requests_total" in metrics_text
        assert "tagtree_cache_events_total" in metrics_text
        assert "tagtree_shard_up" in metrics_text


def test_deploy_configs_hygiene_and_security() -> None:
    """No real secrets in .env.example; Compose binds localhost only and has healthchecks + restarts."""
    env_example = (REPO_ROOT / "deploy" / ".env.example").read_text(encoding="utf-8")
    assert "ghp_" not in env_example
    assert "github_pat_" not in env_example
    assert "CHANGE_ME" in env_example

    compose = (REPO_ROOT / "deploy" / "docker-compose.yml").read_text(encoding="utf-8")
    assert '"127.0.0.1:8080:8080"' in compose
    for svc in (
        "nginx:",
        "ensemble-api-1:",
        "ensemble-api-2:",
        "shard-deberta:",
        "shard-roberta:",
        "shard-modernbert:",
        "worker:",
        "redis:",
        "postgres:",
    ):
        assert svc in compose
    assert compose.count("restart: unless-stopped") == 9
    assert compose.count("healthcheck:") == 9

    nginx_conf = (REPO_ROOT / "deploy" / "nginx" / "nginx.conf").read_text(encoding="utf-8")
    assert "limit_req_zone" in nginx_conf
    assert "client_max_body_size 64k" in nginx_conf
    assert "ensemble-api-1:8000" in nginx_conf
    assert "ensemble-api-2:8000" in nginx_conf
    assert "proxy_next_upstream" in nginx_conf
