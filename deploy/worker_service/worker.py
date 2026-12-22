"""Lightweight TagTree background worker for slow/bulk tag-cleanup jobs.

Carries NO model weights (~100 MB RAM). Pops job IDs from Redis queue
``tagtree:jobs:queue``, calls the Nginx load balancer for each pair (with retries
and API key), and stores per-item taxonomy actions in PostgreSQL.
"""

from __future__ import annotations

import logging
import os
import signal
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Optional

import httpx
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, generate_latest

from deploy.common.db import DatabaseStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("worker_service")

JOB_QUEUE_KEY = "tagtree:jobs:queue"

JOBS_PROCESSED = Counter("tagtree_worker_jobs_total", "Batch jobs processed", ["status"])
PAIRS_PROCESSED = Counter("tagtree_worker_pairs_total", "Batch pairs processed", ["mode"])
WORKER_UP = Gauge("tagtree_worker_up", "1 when worker loop is running")


def process_one_job(
    job_id: str,
    db: DatabaseStore,
    http_client: httpx.Client,
    api_base_url: str,
    api_key: str,
    timeout_s: float = 15.0,
    max_retries: int = 2,
) -> dict[str, Any]:
    job = db.get_job(job_id)
    if job is None:
        logger.warning("Job %s not found in DB; skipping.", job_id)
        return {"status": "missing"}

    pairs = job["input_pairs"] or []
    db.update_job_progress(
        job_id,
        status="processing",
        completed_pairs=0,
        degraded_count=0,
        results=[],
    )

    results: list[dict[str, Any]] = []
    degraded_count = 0

    for idx, pair in enumerate(pairs, start=1):
        resp_data: Optional[dict[str, Any]] = None
        last_err: Optional[str] = None
        for attempt in range(max_retries + 1):
            try:
                r = http_client.post(
                    f"{api_base_url.rstrip('/')}/api/v1/classify",
                    headers={"X-API-Key": api_key},
                    json={"text1": pair["text1"], "text2": pair["text2"]},
                    timeout=timeout_s,
                )
                if r.status_code == 200:
                    resp_data = r.json()
                    break
                last_err = f"HTTP {r.status_code}"
            except Exception as exc:
                last_err = str(exc)
            if attempt < max_retries:
                time.sleep(0.25 * (attempt + 1))

        if resp_data is None:
            db.update_job_progress(
                job_id,
                status="failed",
                completed_pairs=idx - 1,
                degraded_count=degraded_count,
                results=results,
                error_message=f"Pair {idx} failed: {last_err}",
            )
            JOBS_PROCESSED.labels(status="failed").inc()
            return {"status": "failed", "error": last_err}

        if resp_data.get("degraded"):
            degraded_count += 1
            PAIRS_PROCESSED.labels(mode="degraded").inc()
        else:
            PAIRS_PROCESSED.labels(mode="cached" if resp_data.get("cache_hit") else "ensemble").inc()

        results.append(
            {
                "text1": pair["text1"],
                "text2": pair["text2"],
                "label": resp_data["label"],
                "confidence": resp_data["confidence"],
                "tag_action": resp_data["tag_action"],
                "action_summary": resp_data["action_summary"],
                "model_source": resp_data["model_source"],
                "degraded": resp_data["degraded"],
                "cache_hit": resp_data["cache_hit"],
                "latency_ms": resp_data["latency_ms"],
                "replica_id": resp_data["replica_id"],
            }
        )
        db.update_job_progress(
            job_id,
            status="processing",
            completed_pairs=idx,
            degraded_count=degraded_count,
            results=results,
        )

    db.update_job_progress(
        job_id,
        status="completed",
        completed_pairs=len(pairs),
        degraded_count=degraded_count,
        results=results,
    )
    JOBS_PROCESSED.labels(status="completed").inc()
    logger.info(
        "Completed job %s (%d pairs, %d degraded)", job_id, len(pairs), degraded_count
    )
    return {"status": "completed", "completed_pairs": len(pairs), "degraded_count": degraded_count}


def _start_health_server(port: int) -> HTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            if self.path == "/health":
                body = b'{"status":"ok","service":"worker"}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/metrics":
                body = generate_latest()
                self.send_response(200)
                self.send_header("Content-Type", CONTENT_TYPE_LATEST)
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, format, *args):  # noqa: A002
            return

    server = HTTPServer(("0.0.0.0", port), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def main() -> None:
    import redis

    redis_url = os.getenv("REDIS_URL", "redis://redis:6379/0")
    db_url = os.getenv("DATABASE_URL", "")
    api_base_url = os.getenv("API_BASE_URL", "http://nginx:8080")
    api_key = os.getenv("TAGTREE_API_KEY", "")
    health_port = int(os.getenv("WORKER_HEALTH_PORT", "8005"))

    db = DatabaseStore(db_url)
    for _ in range(15):
        if db.init_schema():
            break
        time.sleep(2)

    rclient = redis.Redis.from_url(redis_url, decode_responses=True, socket_connect_timeout=5)
    http_client = httpx.Client()
    server = _start_health_server(health_port)

    stop = False

    def handle_stop(*_args):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, handle_stop)
    signal.signal(signal.SIGINT, handle_stop)

    WORKER_UP.set(1)
    logger.info("Worker listening on Redis queue '%s' (health on :%d)", JOB_QUEUE_KEY, health_port)

    try:
        while not stop:
            try:
                item = rclient.blpop(JOB_QUEUE_KEY, timeout=2)
                if item is None:
                    continue
                _, job_id = item
                logger.info("Dequeued batch job %s", job_id)
                process_one_job(job_id, db, http_client, api_base_url, api_key)
            except Exception as exc:
                logger.exception("Worker loop error: %s", exc)
                time.sleep(2)
    finally:
        WORKER_UP.set(0)
        http_client.close()
        server.shutdown()


if __name__ == "__main__":
    main()
