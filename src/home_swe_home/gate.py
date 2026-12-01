"""Fail-closed global and per-repo kill switch for the dark software factory."""

from __future__ import annotations

import os
from typing import Protocol

KILL_SWITCH_ENV = "HSH_FACTORY_ENABLED"


class FactoryPausedError(RuntimeError):
    """Raised when a factory action is blocked by the kill switch."""


class PauseStore(Protocol):
    """Minimal storage contract for per-repo runtime pauses."""

    def is_repo_paused(self, repo: str) -> bool: ...


class KillSwitch:
    """Fail-closed guard evaluated before every worker launch, push, or merge."""

    def __init__(self, *, config_enabled: bool, store: PauseStore) -> None:
        self._config_enabled = config_enabled
        self._store = store

    def global_reason(self) -> str | None:
        """Return a blocking reason if the global factory switch is off."""
        if not self._config_enabled:
            return "factory disabled in factory.toml"
        env_raw = os.environ.get(KILL_SWITCH_ENV)
        if env_raw is not None and env_raw.strip().lower() != "true":
            return f"{KILL_SWITCH_ENV}={env_raw!r} (must be 'true' or unset)"
        return None

    def check_repo(self, repo: str) -> str | None:
        """Return a blocking reason for ``repo``, or ``None`` if allowed."""
        global_block = self.global_reason()
        if global_block is not None:
            return global_block
        if self._store.is_repo_paused(repo):
            return f"repo '{repo}' is paused"
        return None

    def assert_allowed(self, repo: str) -> None:
        """Raise ``FactoryPausedError`` if ``repo`` is blocked."""
        reason = self.check_repo(repo)
        if reason is not None:
            raise FactoryPausedError(reason)
