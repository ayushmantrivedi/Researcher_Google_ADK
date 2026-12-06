"""Persistent SQLite storage for zero-pruning staging, caching, and audit trails."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any

from ..config import DB_PATH, ensure_data_dirs
from ..schemas import (
    ClaimRecord,
    ConflictRecord,
    EvidenceLifecycle,
    RuleDiffEntry,
    ScreeningEntry,
    SourceRecord,
)


class ResearchEvidenceStore:
    """Synchronous/lightweight SQLite store for evidence, caches, and audit logs.

    All retrieved sources enter with ``status = 'UNREVIEWED'`` so nothing is
    pruned before Stage 3 MeTTa + peer auditing.
    """

    def __init__(self, db_path: Path = DB_PATH) -> None:
        ensure_data_dirs()
        self.db_path = db_path
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sources (
                    source_id TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    dag_node_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    url_or_path TEXT NOT NULL,
                    origin TEXT NOT NULL,
                    tier TEXT NOT NULL,
                    published_year INTEGER,
                    trust_score REAL NOT NULL,
                    status TEXT NOT NULL,
                    artifact_id TEXT,
                    snippet TEXT NOT NULL,
                    audit_rationale TEXT NOT NULL DEFAULT '',
                    PRIMARY KEY (run_id, source_id)
                );

                CREATE TABLE IF NOT EXISTS claims (
                    claim_id TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    dag_node_id TEXT NOT NULL,
                    topic TEXT NOT NULL,
                    statement TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    derived_from_claim_id TEXT,
                    quote TEXT NOT NULL,
                    entailment TEXT NOT NULL,
                    quant_verified INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL,
                    PRIMARY KEY (run_id, claim_id)
                );

                CREATE TABLE IF NOT EXISTS conflicts (
                    conflict_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    claim_a_id TEXT NOT NULL,
                    claim_b_id TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    summary TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS screening_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    dag_node_id TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    query TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS rule_diffs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    round_num INTEGER NOT NULL,
                    action TEXT NOT NULL,
                    atom TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS search_cache (
                    cache_key TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL,
                    expires_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS quota_usage (
                    day_utc TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    calls INTEGER NOT NULL DEFAULT 0,
                    est_tokens INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (day_utc, provider)
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    source_id UNINDEXED,
                    doc_title,
                    section_anchor,
                    content
                );
                """
            )
            # Upgrade legacy single-column PK tables cleanly while preserving existing runs
            pk_cols = conn.execute(
                "SELECT count(*) FROM pragma_table_info('sources') WHERE pk > 0"
            ).fetchone()[0]
            if pk_cols == 1:
                conn.executescript(
                    """
                    CREATE TABLE sources_v2 (
                        source_id TEXT NOT NULL,
                        run_id TEXT NOT NULL,
                        dag_node_id TEXT NOT NULL,
                        title TEXT NOT NULL,
                        url_or_path TEXT NOT NULL,
                        origin TEXT NOT NULL,
                        tier TEXT NOT NULL,
                        published_year INTEGER,
                        trust_score REAL NOT NULL,
                        status TEXT NOT NULL,
                        artifact_id TEXT,
                        snippet TEXT NOT NULL,
                        audit_rationale TEXT NOT NULL DEFAULT '',
                        PRIMARY KEY (run_id, source_id)
                    );
                    INSERT OR IGNORE INTO sources_v2 SELECT * FROM sources;
                    DROP TABLE sources;
                    ALTER TABLE sources_v2 RENAME TO sources;

                    CREATE TABLE claims_v2 (
                        claim_id TEXT NOT NULL,
                        run_id TEXT NOT NULL,
                        dag_node_id TEXT NOT NULL,
                        topic TEXT NOT NULL,
                        statement TEXT NOT NULL,
                        source_id TEXT NOT NULL,
                        derived_from_claim_id TEXT,
                        quote TEXT NOT NULL,
                        entailment TEXT NOT NULL,
                        quant_verified INTEGER NOT NULL DEFAULT 0,
                        status TEXT NOT NULL,
                        PRIMARY KEY (run_id, claim_id)
                    );
                    INSERT OR IGNORE INTO claims_v2 SELECT * FROM claims;
                    DROP TABLE claims;
                    ALTER TABLE claims_v2 RENAME TO claims;
                    """
                )

    def upsert_source(self, record: SourceRecord) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO sources (
                    source_id, run_id, dag_node_id, title, url_or_path, origin,
                    tier, published_year, trust_score, status, artifact_id,
                    snippet, audit_rationale
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id, source_id) DO UPDATE SET
                    tier=excluded.tier,
                    trust_score=excluded.trust_score,
                    status=excluded.status,
                    artifact_id=COALESCE(excluded.artifact_id, sources.artifact_id),
                    snippet=CASE WHEN length(excluded.snippet) > 0 THEN excluded.snippet ELSE sources.snippet END,
                    audit_rationale=CASE WHEN length(excluded.audit_rationale) > 0 THEN excluded.audit_rationale ELSE sources.audit_rationale END
                """,
                (
                    record.source_id,
                    record.run_id,
                    record.dag_node_id,
                    record.title,
                    record.url_or_path,
                    record.origin,
                    record.tier,
                    record.published_year,
                    record.trust_score,
                    record.status,
                    record.artifact_id,
                    record.snippet,
                    record.audit_rationale,
                ),
            )

    def update_source_audit(
        self,
        source_id: str,
        status: EvidenceLifecycle,
        trust_score: float,
        rationale: str,
        run_id: str | None = None,
    ) -> None:
        with self._connect() as conn:
            if run_id:
                conn.execute(
                    """
                    UPDATE sources
                    SET status = ?, trust_score = ?, audit_rationale = ?
                    WHERE run_id = ? AND source_id = ?
                    """,
                    (status, trust_score, rationale, run_id, source_id),
                )
            else:
                conn.execute(
                    """
                    UPDATE sources
                    SET status = ?, trust_score = ?, audit_rationale = ?
                    WHERE source_id = ?
                    """,
                    (status, trust_score, rationale, source_id),
                )

    def list_sources(self, run_id: str) -> list[SourceRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM sources WHERE run_id = ? ORDER BY rowid",
                (run_id,),
            ).fetchall()
        return [SourceRecord(**dict(row)) for row in rows]

    def upsert_claim(self, claim: ClaimRecord) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO claims (
                    claim_id, run_id, dag_node_id, topic, statement, source_id,
                    derived_from_claim_id, quote, entailment, quant_verified, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id, claim_id) DO UPDATE SET
                    entailment=excluded.entailment,
                    quant_verified=excluded.quant_verified,
                    status=excluded.status
                """,
                (
                    claim.claim_id,
                    claim.run_id,
                    claim.dag_node_id,
                    claim.topic,
                    claim.statement,
                    claim.source_id,
                    claim.derived_from_claim_id,
                    claim.quote,
                    claim.entailment,
                    int(claim.quant_verified),
                    claim.status,
                ),
            )

    def list_claims(self, run_id: str) -> list[ClaimRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM claims WHERE run_id = ? ORDER BY rowid",
                (run_id,),
            ).fetchall()
        return [
            ClaimRecord(**{**dict(r), "quant_verified": bool(r["quant_verified"])})
            for r in rows
        ]

    def add_conflict(self, conflict: ConflictRecord) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO conflicts (
                    conflict_id, run_id, claim_a_id, claim_b_id, kind, summary
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    conflict.conflict_id,
                    conflict.run_id,
                    conflict.claim_a_id,
                    conflict.claim_b_id,
                    conflict.kind,
                    conflict.summary,
                ),
            )

    def list_conflicts(self, run_id: str) -> list[ConflictRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM conflicts WHERE run_id = ? ORDER BY rowid",
                (run_id,),
            ).fetchall()
        return [ConflictRecord(**dict(r)) for r in rows]

    def log_screening(self, entry: ScreeningEntry) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO screening_log (
                    run_id, dag_node_id, source_id, query, decision, reason, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry.run_id,
                    entry.dag_node_id,
                    entry.source_id,
                    entry.query,
                    entry.decision,
                    entry.reason,
                    entry.created_at,
                ),
            )

    def list_screening_log(self, run_id: str) -> list[ScreeningEntry]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT run_id, dag_node_id, source_id, query, decision, reason, created_at "
                "FROM screening_log WHERE run_id = ? ORDER BY id",
                (run_id,),
            ).fetchall()
        return [ScreeningEntry(**dict(r)) for r in rows]

    def log_rule_diff(self, diff: RuleDiffEntry) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO rule_diffs (
                    run_id, round_num, action, atom, reason, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    diff.run_id,
                    diff.round_num,
                    diff.action,
                    diff.atom,
                    diff.reason,
                    diff.created_at,
                ),
            )

    def list_rule_diffs(self, run_id: str) -> list[RuleDiffEntry]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT run_id, round_num, action, atom, reason, created_at "
                "FROM rule_diffs WHERE run_id = ? ORDER BY id",
                (run_id,),
            ).fetchall()
        return [RuleDiffEntry(**dict(r)) for r in rows]

    def get_cache(self, cache_key: str) -> Any | None:
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json, expires_at FROM search_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
            if not row:
                return None
            if row["expires_at"] < now_iso:
                conn.execute("DELETE FROM search_cache WHERE cache_key = ?", (cache_key,))
                return None
            return json.loads(row["payload_json"])

    def set_cache(self, cache_key: str, payload: Any, ttl_hours: int = 24) -> None:
        expires_at = (datetime.now(timezone.utc) + timedelta(hours=ttl_hours)).isoformat()
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO search_cache (cache_key, payload_json, expires_at) VALUES (?, ?, ?)",
                (cache_key, json.dumps(payload), expires_at),
            )

    def record_quota(self, provider: str, est_tokens: int) -> None:
        day_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO quota_usage (day_utc, provider, calls, est_tokens)
                VALUES (?, ?, 1, ?)
                ON CONFLICT(day_utc, provider) DO UPDATE SET
                    calls = quota_usage.calls + 1,
                    est_tokens = quota_usage.est_tokens + excluded.est_tokens
                """,
                (day_utc, provider, est_tokens),
            )

    def get_today_quota(self) -> dict[str, dict[str, int]]:
        day_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT provider, calls, est_tokens FROM quota_usage WHERE day_utc = ?",
                (day_utc,),
            ).fetchall()
        return {r["provider"]: {"calls": r["calls"], "est_tokens": r["est_tokens"]} for r in rows}

    def index_fts_chunk(
        self,
        source_id: str,
        doc_title: str,
        section_anchor: str,
        content: str,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO chunks_fts (source_id, doc_title, section_anchor, content) VALUES (?, ?, ?, ?)",
                (source_id, doc_title, section_anchor, content),
            )

    def clear_fts_for_source(self, source_id: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM chunks_fts WHERE source_id = ?", (source_id,))

    def search_fts(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        tokens = [t for t in "".join(ch if ch.isalnum() else " " for ch in query).split() if len(t) >= 2]
        if not tokens:
            return []
        fts_query = " OR ".join(tokens[:8])
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT source_id, doc_title, section_anchor, content, bm25(chunks_fts) AS rank
                FROM chunks_fts
                WHERE chunks_fts MATCH ?
                ORDER BY rank
                LIMIT ?
                """,
                (fts_query, limit),
            ).fetchall()
        return [dict(r) for r in rows]
