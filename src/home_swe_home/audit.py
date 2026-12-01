"""Append-only JSONL audit log for dark software factory decisions."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class AuditEvent:
    """A single immutable audit record."""

    timestamp: str
    event: str
    repo: str
    payload: dict[str, Any]

    def to_json_line(self) -> str:
        """Serialize as a compact single-line JSON string."""
        return json.dumps(
            {
                "timestamp": self.timestamp,
                "event": self.event,
                "repo": self.repo,
                "payload": self.payload,
            },
            sort_keys=True,
        )


class AuditLog:
    """Append-only JSONL audit trail on the host filesystem."""

    def __init__(self, path: Path) -> None:
        self._path = path

    @property
    def path(self) -> Path:
        return self._path

    def append(
        self,
        *,
        event: str,
        repo: str,
        payload: dict[str, Any] | None = None,
        timestamp: str | None = None,
    ) -> AuditEvent:
        """Append one audit event atomically as a newline-delimited JSON record."""
        record = AuditEvent(
            timestamp=timestamp or datetime.now(UTC).isoformat(),
            event=event,
            repo=repo,
            payload=dict(payload or {}),
        )
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("a", encoding="utf-8") as handle:
            handle.write(record.to_json_line() + "\n")
        return record

    def read_recent(self, *, limit: int = 50) -> list[AuditEvent]:
        """Read up to the most recent ``limit`` audit events."""
        if not self._path.is_file():
            return []
        lines = [
            line
            for line in self._path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        selected = lines[-limit:] if limit > 0 else []
        events: list[AuditEvent] = []
        for line in selected:
            raw = json.loads(line)
            events.append(
                AuditEvent(
                    timestamp=str(raw["timestamp"]),
                    event=str(raw["event"]),
                    repo=str(raw["repo"]),
                    payload=dict(raw.get("payload", {})),
                )
            )
        return events
