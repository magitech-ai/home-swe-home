"""Configuration models and protected-path inspection for home-swe-home."""

from __future__ import annotations

import fnmatch
import os
import re
import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

DEFAULT_PROTECTED_PATHS: tuple[str, ...] = (
    ".github/workflows/**",
    "pyproject.toml#version",
)

VERSION_LINE_RE = re.compile(r'^[+-]\s*version\s*=\s*["\']')
COVERAGE_GATE_RE = re.compile(r"^[+-]\s*(?:fail_under|cov-fail-under)\s*[= ]")


class StrictConfig(BaseModel):
    """Base config model rejecting unknown keys."""

    model_config = ConfigDict(extra="forbid")


class ModelEndpoint(StrictConfig):
    """A single provider + model candidate in a role's fallback chain."""

    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)
    api_key_env: str | None = None
    base_url: str | None = None

    @property
    def family(self) -> str:
        """Normalize the model family to enforce distinct-model review."""
        tail = self.model.rsplit("/", 1)[-1].lower()
        tail = tail.split(":", 1)[0]
        base = re.split(r"[-_.]", tail, maxsplit=1)[0]
        return re.sub(r"\d+$", "", base) or base


def _default_scout_chain() -> list[ModelEndpoint]:
    return [
        ModelEndpoint(provider="kilo", model="kilo-auto/free"),
        ModelEndpoint(
            provider="openrouter",
            model="meta-llama/llama-3.3-70b-instruct:free",
            api_key_env="OPENROUTER_API_KEY",
        ),
    ]


def _default_implementer_chain() -> list[ModelEndpoint]:
    return [
        ModelEndpoint(provider="kilo", model="kilo-auto/free"),
        ModelEndpoint(
            provider="openrouter",
            model="qwen/qwen3-coder:free",
            api_key_env="OPENROUTER_API_KEY",
        ),
        ModelEndpoint(
            provider="nvidia",
            model="deepseek-ai/deepseek-r1",
            api_key_env="NVIDIA_API_KEY",
        ),
    ]


def _default_reviewer_chain() -> list[ModelEndpoint]:
    return [
        ModelEndpoint(
            provider="openrouter",
            model="google/gemma-4-31b-it:free",
            api_key_env="OPENROUTER_API_KEY",
        ),
        ModelEndpoint(
            provider="nvidia",
            model="meta/llama-3.3-70b-instruct",
            api_key_env="NVIDIA_API_KEY",
        ),
    ]


class RoleModelChains(StrictConfig):
    """Ordered free-first model fallback chains per factory worker role."""

    scout: list[ModelEndpoint] = Field(default_factory=_default_scout_chain)
    spec_author: list[ModelEndpoint] = Field(default_factory=_default_scout_chain)
    implementer: list[ModelEndpoint] = Field(default_factory=_default_implementer_chain)
    reviewer: list[ModelEndpoint] = Field(default_factory=_default_reviewer_chain)


class RepoConfig(StrictConfig):
    """Per-repository enrollment and guardrail configuration."""

    slug: str = Field(pattern=r"^[^/\s]+/[^/\s]+$")
    local_path: Path | None = None
    enabled: bool = True
    shadow_mode: bool = True
    auto_merge_enabled: bool = False
    max_open_proposals: int = Field(default=3, ge=0, le=20)
    max_goal_rounds: int = Field(default=15, ge=1, le=256)
    max_review_cycles: int = Field(default=3, ge=1, le=10)
    scout_cooldown_seconds: int = Field(default=3600, ge=60)
    protected_paths: list[str] = Field(
        default_factory=lambda: list(DEFAULT_PROTECTED_PATHS)
    )
    ci_required_checks: list[str] = Field(default_factory=lambda: ["Test & Lint"])
    holdout_command: list[str] = Field(default_factory=lambda: ["uv", "run", "pytest"])


class FactoryConfig(StrictConfig):
    """Top-level host daemon configuration loaded from ``factory.toml``."""

    enabled: bool = True
    poll_interval_seconds: int = Field(default=60, ge=5)
    max_concurrent_workers: int = Field(default=2, ge=1, le=16)
    container_runtime: Literal["docker", "podman"] = "docker"
    container_image: str = "python:3.12-slim"
    worker_image: str = "home-swe-home-worker:latest"
    worker_patch_path: str = "/opt/home-swe-home/worker-patch.yaml"
    github_app_id: int | None = None
    github_app_installation_id: int | None = None
    github_app_private_key_path: Path | None = None
    state_db_path: Path = Field(
        default_factory=lambda: Path.home() / ".agents" / "home-swe-home" / "state.db"
    )
    audit_log_path: Path = Field(
        default_factory=lambda: (
            Path.home() / ".agents" / "home-swe-home" / "audit.jsonl"
        )
    )
    holdouts_dir: Path = Field(
        default_factory=lambda: Path.home() / ".agents" / "home-swe-home" / "holdouts"
    )
    worktree_root: Path = Field(
        default_factory=lambda: Path.home() / ".agents" / "home-swe-home" / "worktrees"
    )
    discord_webhook_env: str = "HSH_DISCORD_WEBHOOK_URL"
    models: RoleModelChains = Field(default_factory=RoleModelChains)
    repos: list[RepoConfig] = Field(default_factory=list)

    def resolve_discord_webhook(self) -> str | None:
        """Return the configured Discord webhook URL from the environment, if set."""
        value = os.environ.get(self.discord_webhook_env, "").strip()
        return value or None


def load_factory_config(path: Path) -> FactoryConfig:
    """Load and validate a ``factory.toml`` file."""
    with path.open("rb") as handle:
        raw = tomllib.load(handle)
    return FactoryConfig.model_validate(raw)


def load_repo_config(path: Path) -> RepoConfig:
    """Load and validate a repository's ``.github/factory.toml`` file."""
    with path.open("rb") as handle:
        raw = tomllib.load(handle)
    return RepoConfig.model_validate(raw)


def _extract_file_diff(diff: str, target_path: str) -> str:
    """Return the unified diff section for a single file path."""
    sections: list[str] = []
    collecting = False
    for line in diff.splitlines():
        if line.startswith("diff --git "):
            collecting = line.endswith(f" b/{target_path}")
            continue
        if collecting:
            sections.append(line)
    return "\n".join(sections)


def find_protected_violations(
    *,
    changed_files: list[str],
    diff: str,
    protected_paths: list[str],
) -> list[str]:
    """Return human-readable reasons why a diff touches protected paths or gates.

    Supports glob patterns (e.g. ``.github/workflows/**``) and granular
    ``pyproject.toml#version`` rules. Coverage-floor weakening is always
    flagged regardless of ``protected_paths``.
    """
    violations: list[str] = []
    for file_path in changed_files:
        for rule in protected_paths:
            if rule == "pyproject.toml#version":
                if file_path == "pyproject.toml":
                    section = _extract_file_diff(diff, "pyproject.toml")
                    if any(
                        VERSION_LINE_RE.match(line) for line in section.splitlines()
                    ):
                        violations.append(
                            "pyproject.toml: package version bump requires human review"
                        )
            elif fnmatch.fnmatch(file_path, rule):
                violations.append(f"{file_path}: matches protected path '{rule}'")
        if file_path == "pyproject.toml":
            section = _extract_file_diff(diff, "pyproject.toml")
            if any(COVERAGE_GATE_RE.match(line) for line in section.splitlines()):
                violations.append(
                    "pyproject.toml: coverage gate modification requires human review"
                )
    return violations
