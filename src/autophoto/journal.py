"""SQLite processing journal.

The journal is a cache plus job state. The authoritative record of "processed"
is the set of files in the output directories (identified by embedded metadata),
so the journal can be deleted and rebuilt at any time with `rebuild-index`.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS source_files (
    path TEXT PRIMARY KEY,
    size INTEGER NOT NULL,
    mtime_ns INTEGER NOT NULL,
    kind TEXT NOT NULL,
    key TEXT,
    datetime_original TEXT,
    sha256 TEXT
);
CREATE TABLE IF NOT EXISTS output_files (
    path TEXT PRIMARY KEY,
    size INTEGER NOT NULL,
    mtime_ns INTEGER NOT NULL,
    key TEXT
);
CREATE INDEX IF NOT EXISTS output_files_key ON output_files(key);
CREATE TABLE IF NOT EXISTS jobs (
    key TEXT PRIMARY KEY,
    source_path TEXT NOT NULL,
    source_fp TEXT NOT NULL,
    status TEXT NOT NULL,             -- pending | processing | done | failed
    attempts INTEGER NOT NULL DEFAULT 0,
    next_attempt_at REAL NOT NULL DEFAULT 0,
    last_error TEXT,
    output_path TEXT,
    force INTEGER NOT NULL DEFAULT 0,
    duration_s REAL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS jobs_status ON jobs(status);
CREATE TABLE IF NOT EXISTS assessments (
    key TEXT PRIMARY KEY,
    source_fp TEXT NOT NULL,
    version INTEGER NOT NULL,
    capture_ts REAL,                  -- for burst / near-duplicate windows
    sha256 TEXT,                      -- exact-duplicate lookup
    data TEXT NOT NULL,               -- Assessment JSON (measurements)
    decision TEXT,                    -- Decision JSON (latest policy outcome)
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS assessments_ts ON assessments(capture_ts);
CREATE TABLE IF NOT EXISTS enhancements (
    key TEXT PRIMARY KEY,
    pipeline TEXT NOT NULL,         -- e.g. rawtherapee+lut3d_fivek_srgb@1:natural, or rawtherapee
    fallback TEXT,                  -- why the learned enhancement was not used, if it was tried
    data TEXT,                      -- JSON: profile, LUT weights, stats, semantic context, timings
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS assessments_sha ON assessments(sha256);
"""


@dataclass
class Job:
    key: str
    source_path: Path
    source_fp: str
    status: str
    attempts: int
    next_attempt_at: float
    last_error: str | None
    output_path: Path | None
    force: bool
    duration_s: float | None

    @classmethod
    def from_row(cls, r: sqlite3.Row) -> Job:
        return cls(r["key"], Path(r["source_path"]), r["source_fp"], r["status"],
                   r["attempts"], r["next_attempt_at"], r["last_error"],
                   Path(r["output_path"]) if r["output_path"] else None,
                   bool(r["force"]), r["duration_s"])


class Journal:
    def __init__(self, db_path: Path):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._db = sqlite3.connect(db_path, check_same_thread=False, timeout=30,
                                   isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        self._db.executescript(SCHEMA)
        cols = {r["name"] for r in self._db.execute("PRAGMA table_info(jobs)")}
        if "outcome" not in cols:  # Phase 1 journals: add the culling outcome column
            self._db.execute("ALTER TABLE jobs ADD COLUMN outcome TEXT")
        if "pipeline" not in cols:  # Phase 1/2 journals: which development pipeline made the output
            self._db.execute("ALTER TABLE jobs ADD COLUMN pipeline TEXT")

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def _x(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        with self._lock:
            return self._db.execute(sql, params)

    def _many(self, sql: str, rows: list[tuple]) -> None:
        with self._lock:
            self._db.execute("BEGIN")
            try:
                self._db.executemany(sql, rows)
                self._db.execute("COMMIT")
            except BaseException:
                self._db.execute("ROLLBACK")
                raise

    # -- source file cache (persistent path -> key/hash mapping) -------------
    def cached_sources(self) -> dict[str, sqlite3.Row]:
        return {r["path"]: r for r in self._x("SELECT * FROM source_files")}

    def put_sources(self, rows: list[tuple]) -> None:
        """rows: (path, size, mtime_ns, kind, key, datetime_original, sha256)"""
        self._many("INSERT OR REPLACE INTO source_files VALUES (?,?,?,?,?,?,?)", rows)

    def forget_sources(self, paths: list[str]) -> None:
        self._many("DELETE FROM source_files WHERE path=?", [(p,) for p in paths])

    # -- output index cache --------------------------------------------------
    def cached_outputs(self) -> dict[str, sqlite3.Row]:
        return {r["path"]: r for r in self._x("SELECT * FROM output_files")}

    def put_outputs(self, rows: list[tuple]) -> None:
        """rows: (path, size, mtime_ns, key)"""
        self._many("INSERT OR REPLACE INTO output_files VALUES (?,?,?,?)", rows)

    def forget_outputs(self, paths: list[str]) -> None:
        self._many("DELETE FROM output_files WHERE path=?", [(p,) for p in paths])

    # -- jobs ----------------------------------------------------------------
    def get_job(self, key: str) -> Job | None:
        r = self._x("SELECT * FROM jobs WHERE key=?", (key,)).fetchone()
        return Job.from_row(r) if r else None

    def jobs(self, status: str | None = None) -> list[Job]:
        if status:
            rows = self._x("SELECT * FROM jobs WHERE status=? ORDER BY updated_at", (status,))
        else:
            rows = self._x("SELECT * FROM jobs ORDER BY updated_at")
        return [Job.from_row(r) for r in rows]

    def enqueue(self, key: str, source_path: Path, source_fp: str, force: bool = False) -> bool:
        """Create or refresh a pending job. Returns True if the job is runnable.

        A failed job is retried from scratch when its source file changed (e.g. a
        broken transfer was redone), otherwise it stays failed.
        """
        now = time.time()
        with self._lock:
            job = self.get_job(key)
            if job is None:
                self._x("INSERT INTO jobs (key, source_path, source_fp, status, force, updated_at)"
                        " VALUES (?,?,?,?,?,?)",
                        (key, str(source_path), source_fp, "pending", int(force), now))
                return True
            if job.status == "processing":
                return False
            if force or job.source_fp != source_fp or job.status == "done":
                self._x("UPDATE jobs SET source_path=?, source_fp=?, status='pending', attempts=0,"
                        " next_attempt_at=0, last_error=NULL, force=?, updated_at=? WHERE key=?",
                        (str(source_path), source_fp, int(force), now, key))
                return True
            if job.status == "failed":
                return False
            self._x("UPDATE jobs SET source_path=?, updated_at=? WHERE key=?",
                    (str(source_path), now, key))
            return True

    def claim(self, key: str) -> Job | None:
        """Atomically move a due pending job to processing."""
        with self._lock:
            cur = self._x("UPDATE jobs SET status='processing', attempts=attempts+1, updated_at=?"
                          " WHERE key=? AND status='pending' AND next_attempt_at<=?",
                          (time.time(), key, time.time()))
            return self.get_job(key) if cur.rowcount else None

    def due_pending(self) -> list[Job]:
        rows = self._x("SELECT * FROM jobs WHERE status='pending' AND next_attempt_at<=?"
                       " ORDER BY updated_at", (time.time(),))
        return [Job.from_row(r) for r in rows]

    def next_due_time(self) -> float | None:
        r = self._x("SELECT MIN(next_attempt_at) AS t FROM jobs WHERE status='pending'").fetchone()
        return r["t"]

    def mark_done(self, key: str, output_path: Path, duration_s: float,
                  outcome: str = "edited", pipeline: str | None = None) -> None:
        self._x("UPDATE jobs SET status='done', output_path=?, last_error=NULL, force=0,"
                " duration_s=?, outcome=?, pipeline=COALESCE(?, pipeline), updated_at=? WHERE key=?",
                (str(output_path), duration_s, outcome, pipeline, time.time(), key))

    def put_enhancement(self, key: str, pipeline: str, fallback: str | None, data: dict) -> None:
        self._x("INSERT OR REPLACE INTO enhancements (key, pipeline, fallback, data, updated_at)"
                " VALUES (?,?,?,?,?)", (key, pipeline, fallback, json.dumps(data, default=str), time.time()))

    def pipeline_counts(self) -> dict[str, int]:
        return {r["pipeline"] or "unrecorded": r["n"] for r in self._x(
            "SELECT pipeline, COUNT(*) AS n FROM jobs WHERE status='done' AND COALESCE(outcome,'edited')='edited'"
            " GROUP BY pipeline")}

    def fallback_reasons(self, limit: int = 10) -> list[tuple[str, int]]:
        return [(r["fallback"], r["n"]) for r in self._x(
            "SELECT fallback, COUNT(*) AS n FROM enhancements WHERE fallback IS NOT NULL"
            " GROUP BY fallback ORDER BY n DESC LIMIT ?", (limit,))]

    def done_edited(self) -> list[tuple[str, Path | None, str | None]]:
        """(key, output_path, pipeline) of every developed (not rejected) photograph."""
        return [(r["key"], Path(r["output_path"]) if r["output_path"] else None, r["pipeline"]) for r in self._x(
            "SELECT key, output_path, pipeline FROM jobs WHERE status='done' AND COALESCE(outcome,'edited')='edited'")]

    def outcome_counts(self) -> dict[str, int]:
        return {r["outcome"] or "edited": r["n"] for r in self._x(
            "SELECT outcome, COUNT(*) AS n FROM jobs WHERE status='done' GROUP BY outcome")}

    # -- assessments -----------------------------------------------------------
    def get_assessment(self, key: str) -> sqlite3.Row | None:
        return self._x("SELECT * FROM assessments WHERE key=?", (key,)).fetchone()

    def put_assessment(self, key: str, source_fp: str, version: int, capture_ts: float | None,
                       sha256: str | None, data: str) -> None:
        self._x("INSERT OR REPLACE INTO assessments (key, source_fp, version, capture_ts, sha256,"
                " data, decision, updated_at) VALUES (?,?,?,?,?,?,NULL,?)",
                (key, source_fp, version, capture_ts, sha256, data, time.time()))

    def put_decision(self, key: str, decision: str) -> None:
        self._x("UPDATE assessments SET decision=?, updated_at=? WHERE key=?",
                (decision, time.time(), key))

    def assessments_between(self, t0: float, t1: float) -> list[sqlite3.Row]:
        return list(self._x("SELECT * FROM assessments WHERE capture_ts BETWEEN ? AND ?", (t0, t1)))

    def assessments_with_sha(self, sha: str) -> list[sqlite3.Row]:
        return list(self._x("SELECT * FROM assessments WHERE sha256=?", (sha,)))

    def all_decisions(self) -> list[sqlite3.Row]:
        return list(self._x("SELECT key, decision FROM assessments WHERE decision IS NOT NULL"))

    def invalidate_assessment(self, key: str) -> None:
        self._x("DELETE FROM assessments WHERE key=?", (key,))

    def mark_failed_attempt(self, key: str, error: str, max_attempts: int, backoff_s: float) -> str:
        with self._lock:
            job = self.get_job(key)
            if job is None:
                return "missing"
            status = "failed" if job.attempts >= max_attempts else "pending"
            delay = backoff_s * (2 ** (job.attempts - 1))
            self._x("UPDATE jobs SET status=?, last_error=?, next_attempt_at=?, updated_at=? WHERE key=?",
                    (status, error[:2000], time.time() + delay, time.time(), key))
            return status

    def mark_pending_again(self, key: str, error: str, delay_s: float) -> None:
        """Defer without consuming an attempt (e.g. source still being written)."""
        self._x("UPDATE jobs SET status='pending', attempts=MAX(attempts-1,0), last_error=?,"
                " next_attempt_at=?, updated_at=? WHERE key=?",
                (error, time.time() + delay_s, time.time(), key))

    def recover_interrupted(self) -> int:
        """Crash recovery: jobs left 'processing' by a dead process become pending."""
        cur = self._x("UPDATE jobs SET status='pending', next_attempt_at=0, updated_at=?"
                      " WHERE status='processing'", (time.time(),))
        return cur.rowcount

    def reset_failed(self) -> int:
        cur = self._x("UPDATE jobs SET status='pending', attempts=0, next_attempt_at=0,"
                      " updated_at=? WHERE status='failed'", (time.time(),))
        return cur.rowcount

    def delete_job(self, key: str) -> None:
        self._x("DELETE FROM jobs WHERE key=?", (key,))

    def counts(self) -> dict[str, int]:
        return {r["status"]: r["n"] for r in
                self._x("SELECT status, COUNT(*) AS n FROM jobs GROUP BY status")}

    def average_duration(self) -> float | None:
        r = self._x("SELECT AVG(duration_s) AS a FROM jobs WHERE status='done'"
                    " AND duration_s IS NOT NULL").fetchone()
        return r["a"]

    def wipe_index(self) -> None:
        """Drop all derived state (used by rebuild-index). Failed-job history goes too."""
        with self._lock:
            # Assessments are kept: they are measurements of unchanged source files
            # (keyed by fingerprint) and are expensive to recompute.
            self._db.executescript("DELETE FROM output_files; DELETE FROM source_files;"
                                   " DELETE FROM jobs;")
