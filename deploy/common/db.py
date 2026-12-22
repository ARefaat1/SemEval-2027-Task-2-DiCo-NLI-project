"""PostgreSQL persistence for TagTree classification audit logs and batch jobs."""

from __future__ import annotations

import json
import logging
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator, Optional

logger = logging.getLogger(__name__)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS classification_logs (
    id BIGSERIAL PRIMARY KEY,
    request_id TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    text1_len INTEGER NOT NULL,
    text2_len INTEGER NOT NULL,
    label TEXT NOT NULL,
    confidence DOUBLE PRECISION NOT NULL,
    tag_action TEXT NOT NULL,
    model_source TEXT NOT NULL,
    degraded BOOLEAN NOT NULL,
    degraded_reason TEXT,
    cache_hit BOOLEAN NOT NULL,
    latency_ms DOUBLE PRECISION NOT NULL,
    replica_id TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS batch_jobs (
    job_id TEXT PRIMARY KEY,
    status TEXT NOT NULL,
    total_pairs INTEGER NOT NULL,
    completed_pairs INTEGER NOT NULL DEFAULT 0,
    degraded_count INTEGER NOT NULL DEFAULT 0,
    input_pairs_json JSONB NOT NULL,
    results_json JSONB,
    error_message TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    completed_at TIMESTAMPTZ
);
"""


class DatabaseStore:
    """Thin psycopg2 wrapper with safe connection lifecycle and schema init."""

    def __init__(self, database_url: str) -> None:
        self.database_url = database_url.strip()

    @property
    def enabled(self) -> bool:
        return bool(self.database_url)

    @contextmanager
    def _conn(self) -> Iterator[Any]:
        import psycopg2

        conn = psycopg2.connect(self.database_url, connect_timeout=3)
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> bool:
        if not self.enabled:
            return False
        try:
            with self._conn() as conn, conn.cursor() as cur:
                cur.execute(SCHEMA_SQL)
            return True
        except Exception as exc:
            logger.warning("Database schema init skipped/failed: %s", exc)
            return False

    def ping(self) -> bool:
        if not self.enabled:
            return False
        try:
            with self._conn() as conn, conn.cursor() as cur:
                cur.execute("SELECT 1")
            return True
        except Exception:
            return False

    def log_classification(self, record: dict[str, Any]) -> None:
        if not self.enabled:
            return
        try:
            with self._conn() as conn, conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO classification_logs (
                        request_id, text1_len, text2_len, label, confidence,
                        tag_action, model_source, degraded, degraded_reason,
                        cache_hit, latency_ms, replica_id
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        record["request_id"],
                        record["text1_len"],
                        record["text2_len"],
                        record["label"],
                        record["confidence"],
                        record["tag_action"],
                        record["model_source"],
                        record["degraded"],
                        record.get("degraded_reason"),
                        record["cache_hit"],
                        record["latency_ms"],
                        record["replica_id"],
                    ),
                )
        except Exception as exc:
            logger.warning("Failed to persist classification log: %s", exc)

    def create_job(self, pairs: list[dict[str, str]]) -> dict[str, Any]:
        job_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc)
        if not self.enabled:
            raise RuntimeError("DATABASE_URL is required for batch jobs.")
        with self._conn() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO batch_jobs (
                    job_id, status, total_pairs, completed_pairs, degraded_count,
                    input_pairs_json, created_at, updated_at
                ) VALUES (%s, 'queued', %s, 0, 0, %s::jsonb, %s, %s)
                """,
                (job_id, len(pairs), json.dumps(pairs), now, now),
            )
        return {
            "job_id": job_id,
            "status": "queued",
            "total_pairs": len(pairs),
            "completed_pairs": 0,
            "degraded_count": 0,
            "created_at": now.isoformat(),
        }

    def get_job(self, job_id: str) -> Optional[dict[str, Any]]:
        if not self.enabled:
            return None
        with self._conn() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT job_id, status, total_pairs, completed_pairs, degraded_count,
                       input_pairs_json, results_json, error_message,
                       created_at, updated_at, completed_at
                FROM batch_jobs
                WHERE job_id = %s
                """,
                (job_id,),
            )
            row = cur.fetchone()
        if row is None:
            return None
        return {
            "job_id": row[0],
            "status": row[1],
            "total_pairs": row[2],
            "completed_pairs": row[3],
            "degraded_count": row[4],
            "input_pairs": row[5],
            "results": row[6],
            "error_message": row[7],
            "created_at": row[8].isoformat() if row[8] else None,
            "updated_at": row[9].isoformat() if row[9] else None,
            "completed_at": row[10].isoformat() if row[10] else None,
        }

    def list_recent_jobs(self, limit: int = 20) -> list[dict[str, Any]]:
        if not self.enabled:
            return []
        with self._conn() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT job_id, status, total_pairs, completed_pairs, degraded_count,
                       created_at, completed_at
                FROM batch_jobs
                ORDER BY created_at DESC
                LIMIT %s
                """,
                (limit,),
            )
            rows = cur.fetchall()
        return [
            {
                "job_id": r[0],
                "status": r[1],
                "total_pairs": r[2],
                "completed_pairs": r[3],
                "degraded_count": r[4],
                "created_at": r[5].isoformat() if r[5] else None,
                "completed_at": r[6].isoformat() if r[6] else None,
            }
            for r in rows
        ]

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
        now = datetime.now(timezone.utc)
        completed_at = now if status in ("completed", "failed") else None
        with self._conn() as conn, conn.cursor() as cur:
            cur.execute(
                """
                UPDATE batch_jobs
                SET status = %s,
                    completed_pairs = %s,
                    degraded_count = %s,
                    results_json = CASE WHEN %s::jsonb IS NOT NULL THEN %s::jsonb ELSE results_json END,
                    error_message = %s,
                    updated_at = %s,
                    completed_at = COALESCE(%s, completed_at)
                WHERE job_id = %s
                """,
                (
                    status,
                    completed_pairs,
                    degraded_count,
                    json.dumps(results) if results is not None else None,
                    json.dumps(results) if results is not None else None,
                    error_message,
                    now,
                    completed_at,
                    job_id,
                ),
            )
