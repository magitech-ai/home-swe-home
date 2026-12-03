"""SQLite WAL operational state store for leases, tasks, pauses, and cooldowns."""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

TaskState = Literal[
    "queued",
    "implementing",
    "awaiting_ci",
    "verifying",
    "fixing",
    "ready_to_merge",
    "merged",
    "escalated",
    "failed",
]

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS tasks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    repo TEXT NOT NULL,
    issue_number INTEGER NOT NULL,
    pr_number INTEGER,
    state TEXT NOT NULL,
    attempt INTEGER NOT NULL DEFAULT 0,
    review_cycle INTEGER NOT NULL DEFAULT 0,
    branch_name TEXT,
    worker_model TEXT,
    last_error TEXT,
    updated_at REAL NOT NULL,
    UNIQUE(repo, issue_number)
);

CREATE TABLE IF NOT EXISTS repo_leases (
    repo TEXT PRIMARY KEY,
    owner_id TEXT NOT NULL,
    expires_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS paused_repos (
    repo TEXT PRIMARY KEY,
    reason TEXT NOT NULL,
    paused_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS rate_limits (
    provider TEXT PRIMARY KEY,
    cooldown_until REAL NOT NULL,
    reason TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS scout_runs (
    repo TEXT PRIMARY KEY,
    last_run_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS feedback_posted (
    repo TEXT NOT NULL,
    pr_number INTEGER NOT NULL,
    head_sha TEXT NOT NULL,
    posted_at REAL NOT NULL,
    PRIMARY KEY (repo, pr_number, head_sha)
);

CREATE TABLE IF NOT EXISTS verdict_comments (
    repo TEXT NOT NULL,
    pr_number INTEGER NOT NULL,
    head_sha TEXT NOT NULL,
    verdict TEXT NOT NULL,
    reviewer_model TEXT NOT NULL,
    posted_at REAL NOT NULL,
    PRIMARY KEY (repo, pr_number, head_sha, verdict, reviewer_model)
);
"""


@dataclass(frozen=True)
class TaskRecord:
    """Persisted operational record for one repository issue."""

    id: int
    repo: str
    issue_number: int
    pr_number: int | None
    state: str
    attempt: int
    review_cycle: int
    branch_name: str | None
    worker_model: str | None
    last_error: str | None
    updated_at: float


class StateStore:
    """SQLite WAL store enforcing per-repo worker leases and durable task FSM."""

    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path))
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._rebuild_legacy_verdict_comments()
        self._conn.executescript(SCHEMA_SQL)
        self._conn.commit()

    def _rebuild_legacy_verdict_comments(self) -> None:
        """Drops a pre-``reviewer_model`` verdict_comments cache table.

        The table is a dedup cache only: rebuilding it costs at most one
        re-posted verdict comment per outstanding PR, never gate evidence
        (statuses and the audit log carry those). Without the rebuild, a
        database created by the four-column schema would reject the
        five-column inserts.
        """
        columns = {
            str(row["name"])
            for row in self._conn.execute("PRAGMA table_info(verdict_comments)")
        }
        if columns and "reviewer_model" not in columns:
            self._conn.execute("DROP TABLE verdict_comments")
            self._conn.commit()

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._conn.close()

    def upsert_task(
        self,
        *,
        repo: str,
        issue_number: int,
        state: TaskState,
        pr_number: int | None = None,
        attempt: int = 0,
        review_cycle: int = 0,
        branch_name: str | None = None,
        worker_model: str | None = None,
        last_error: str | None = None,
        now: float | None = None,
    ) -> TaskRecord:
        """Insert or update a task row and return the persisted record."""
        ts = time.time() if now is None else now
        self._conn.execute(
            """
            INSERT INTO tasks (
                repo, issue_number, pr_number, state, attempt, review_cycle,
                branch_name, worker_model, last_error, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(repo, issue_number) DO UPDATE SET
                pr_number = excluded.pr_number,
                state = excluded.state,
                attempt = excluded.attempt,
                review_cycle = excluded.review_cycle,
                branch_name = excluded.branch_name,
                worker_model = excluded.worker_model,
                last_error = excluded.last_error,
                updated_at = excluded.updated_at
            """,
            (
                repo,
                issue_number,
                pr_number,
                state,
                attempt,
                review_cycle,
                branch_name,
                worker_model,
                last_error,
                ts,
            ),
        )
        self._conn.commit()
        record = self.get_task(repo, issue_number)
        assert record is not None  # pragma: no cover - guaranteed by upsert
        return record

    def get_task(self, repo: str, issue_number: int) -> TaskRecord | None:
        """Fetch a single task by ``(repo, issue_number)``."""
        row = self._conn.execute(
            "SELECT * FROM tasks WHERE repo = ? AND issue_number = ?",
            (repo, issue_number),
        ).fetchone()
        return self._row_to_task(row) if row is not None else None

    def list_tasks(self, *, repo: str | None = None) -> list[TaskRecord]:
        """List tasks ordered by most recently updated."""
        if repo is None:
            rows = self._conn.execute(
                "SELECT * FROM tasks ORDER BY updated_at DESC, id DESC"
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM tasks WHERE repo = ? ORDER BY updated_at DESC, id DESC",
                (repo,),
            ).fetchall()
        return [self._row_to_task(row) for row in rows]

    def acquire_lease(
        self,
        repo: str,
        owner_id: str,
        *,
        ttl_seconds: float = 600.0,
        now: float | None = None,
    ) -> bool:
        """Acquire or renew the exclusive worker lease for ``repo``."""
        ts = time.time() if now is None else now
        row = self._conn.execute(
            "SELECT owner_id, expires_at FROM repo_leases WHERE repo = ?",
            (repo,),
        ).fetchone()
        if (
            row is not None
            and row["owner_id"] != owner_id
            and float(row["expires_at"]) > ts
        ):
            return False
        self._conn.execute(
            """
            INSERT INTO repo_leases (repo, owner_id, expires_at)
            VALUES (?, ?, ?)
            ON CONFLICT(repo) DO UPDATE SET
                owner_id = excluded.owner_id,
                expires_at = excluded.expires_at
            """,
            (repo, owner_id, ts + ttl_seconds),
        )
        self._conn.commit()
        return True

    def release_lease(self, repo: str, owner_id: str) -> None:
        """Release the lease if held by ``owner_id``."""
        self._conn.execute(
            "DELETE FROM repo_leases WHERE repo = ? AND owner_id = ?",
            (repo, owner_id),
        )
        self._conn.commit()

    def pause_repo(
        self, repo: str, *, reason: str = "manual", now: float | None = None
    ) -> None:
        """Mark ``repo`` paused until explicitly resumed."""
        ts = time.time() if now is None else now
        self._conn.execute(
            """
            INSERT INTO paused_repos (repo, reason, paused_at)
            VALUES (?, ?, ?)
            ON CONFLICT(repo) DO UPDATE SET
                reason = excluded.reason,
                paused_at = excluded.paused_at
            """,
            (repo, reason, ts),
        )
        self._conn.commit()

    def resume_repo(self, repo: str) -> None:
        """Remove any runtime pause on ``repo``."""
        self._conn.execute("DELETE FROM paused_repos WHERE repo = ?", (repo,))
        self._conn.commit()

    def is_repo_paused(self, repo: str) -> bool:
        """Return True if ``repo`` is currently paused."""
        row = self._conn.execute(
            "SELECT 1 FROM paused_repos WHERE repo = ?", (repo,)
        ).fetchone()
        return row is not None

    def list_paused_repos(self) -> dict[str, str]:
        """Return a mapping of paused repo slugs to their pause reason."""
        rows = self._conn.execute(
            "SELECT repo, reason FROM paused_repos ORDER BY repo"
        ).fetchall()
        return {str(row["repo"]): str(row["reason"]) for row in rows}

    def set_provider_cooldown(
        self,
        provider: str,
        *,
        cooldown_seconds: float,
        reason: str,
        now: float | None = None,
    ) -> None:
        """Record a temporary rate-limit cooldown for ``provider``."""
        ts = time.time() if now is None else now
        self._conn.execute(
            """
            INSERT INTO rate_limits (provider, cooldown_until, reason)
            VALUES (?, ?, ?)
            ON CONFLICT(provider) DO UPDATE SET
                cooldown_until = excluded.cooldown_until,
                reason = excluded.reason
            """,
            (provider, ts + cooldown_seconds, reason),
        )
        self._conn.commit()

    def is_provider_in_cooldown(
        self, provider: str, *, now: float | None = None
    ) -> bool:
        """Return True if ``provider`` is still within its cooldown window."""
        ts = time.time() if now is None else now
        row = self._conn.execute(
            "SELECT cooldown_until FROM rate_limits WHERE provider = ?",
            (provider,),
        ).fetchone()
        return row is not None and float(row["cooldown_until"]) > ts

    def should_run_scout(
        self, repo: str, *, cooldown_seconds: int, now: float | None = None
    ) -> bool:
        """Return True if ``repo`` has not been scouted within ``cooldown_seconds``."""
        ts = time.time() if now is None else now
        row = self._conn.execute(
            "SELECT last_run_at FROM scout_runs WHERE repo = ?", (repo,)
        ).fetchone()
        return row is None or (ts - float(row["last_run_at"])) >= cooldown_seconds

    def record_scout_run(self, repo: str, *, now: float | None = None) -> None:
        """Record the timestamp of the latest completed scout pass."""
        ts = time.time() if now is None else now
        self._conn.execute(
            """
            INSERT INTO scout_runs (repo, last_run_at)
            VALUES (?, ?)
            ON CONFLICT(repo) DO UPDATE SET last_run_at = excluded.last_run_at
            """,
            (repo, ts),
        )
        self._conn.commit()

    def feedback_already_posted(self, repo: str, pr_number: int, head_sha: str) -> bool:
        """Return True if contributor feedback was posted for this PR head."""
        row = self._conn.execute(
            "SELECT 1 FROM feedback_posted WHERE repo = ? AND pr_number = ? "
            "AND head_sha = ?",
            (repo, pr_number, head_sha),
        ).fetchone()
        return row is not None

    def record_feedback_posted(
        self, repo: str, pr_number: int, head_sha: str, *, now: float | None = None
    ) -> None:
        """Record that contributor feedback was posted for this PR head."""
        ts = time.time() if now is None else now
        self._conn.execute(
            "INSERT OR IGNORE INTO feedback_posted "
            "(repo, pr_number, head_sha, posted_at) VALUES (?, ?, ?, ?)",
            (repo, pr_number, head_sha, ts),
        )
        self._conn.commit()

    def verdict_comment_already_posted(
        self,
        repo: str,
        pr_number: int,
        head_sha: str,
        verdict: str,
        reviewer_model: str,
    ) -> bool:
        """Return True if the D-032 review verdict comment was posted for this
        ``(repo, pr, head_sha, verdict, reviewer_model)`` combination."""
        row = self._conn.execute(
            "SELECT 1 FROM verdict_comments WHERE repo = ? AND pr_number = ? "
            "AND head_sha = ? AND verdict = ? AND reviewer_model = ?",
            (repo, pr_number, head_sha, verdict, reviewer_model),
        ).fetchone()
        return row is not None

    def record_verdict_comment_posted(
        self,
        repo: str,
        pr_number: int,
        head_sha: str,
        verdict: str,
        reviewer_model: str,
        *,
        now: float | None = None,
    ) -> None:
        """Record that the D-032 review verdict comment was posted."""
        ts = time.time() if now is None else now
        self._conn.execute(
            "INSERT OR IGNORE INTO verdict_comments "
            "(repo, pr_number, head_sha, verdict, reviewer_model, posted_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (repo, pr_number, head_sha, verdict, reviewer_model, ts),
        )
        self._conn.commit()

    @staticmethod
    def _row_to_task(row: sqlite3.Row) -> TaskRecord:
        return TaskRecord(
            id=int(row["id"]),
            repo=str(row["repo"]),
            issue_number=int(row["issue_number"]),
            pr_number=None if row["pr_number"] is None else int(row["pr_number"]),
            state=str(row["state"]),
            attempt=int(row["attempt"]),
            review_cycle=int(row["review_cycle"]),
            branch_name=(
                None if row["branch_name"] is None else str(row["branch_name"])
            ),
            worker_model=(
                None if row["worker_model"] is None else str(row["worker_model"])
            ),
            last_error=None if row["last_error"] is None else str(row["last_error"]),
            updated_at=float(row["updated_at"]),
        )
