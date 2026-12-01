"""Containerized Docker/Podman sandbox runner with strict credential isolation."""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

FORBIDDEN_ENV_PREFIXES: tuple[str, ...] = (
    "HSH_GITHUB_",
    "GH_",
    "GITHUB_",
)
MAX_OUTPUT_CHARS = 16_384


class SandboxError(RuntimeError):
    """Raised when the container sandbox cannot be initialized or enforced."""


@dataclass(frozen=True)
class SandboxConfig:
    """Resource and isolation limits for one worker container."""

    runtime: Literal["docker", "podman"] = "docker"
    image: str = "python:3.12-slim"
    network: str = "none"
    memory: str = "2g"
    cpus: str = "2"
    pids_limit: int = 256
    timeout_seconds: int = 300


@dataclass(frozen=True)
class SandboxResult:
    """Bounded result of a containerized command execution."""

    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False


def sanitize_container_env(env: dict[str, str] | None) -> dict[str, str]:
    """Strip GitHub credentials so worker containers never hold merge authority."""
    if not env:
        return {}
    return {
        key: value
        for key, value in env.items()
        if not any(key.upper().startswith(prefix) for prefix in FORBIDDEN_ENV_PREFIXES)
    }


def _truncate(text: str) -> str:
    if len(text) <= MAX_OUTPUT_CHARS:
        return text
    return text[:MAX_OUTPUT_CHARS] + "\n...[truncated]"


def build_container_args(
    *,
    command: list[str],
    worktree: Path,
    config: SandboxConfig,
    env: dict[str, str] | None = None,
    holdouts_dir: Path | None = None,
) -> list[str]:
    """Build the hardened ``docker``/``podman`` CLI argument list.

    Fails closed if ``worktree`` does not exist or overlaps ``holdouts_dir``.
    """
    resolved_worktree = worktree.resolve()
    if not resolved_worktree.is_dir():
        raise SandboxError(f"worktree does not exist: {resolved_worktree}")
    if holdouts_dir is not None:
        resolved_holdouts = holdouts_dir.resolve()
        if (
            resolved_worktree == resolved_holdouts
            or resolved_holdouts in resolved_worktree.parents
            or resolved_worktree in resolved_holdouts.parents
        ):
            raise SandboxError("worktree overlaps host holdouts_dir; refusing to mount")

    args = [
        config.runtime,
        "run",
        "--rm",
        "--read-only",
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,size=256m",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--network",
        config.network,
        "--memory",
        config.memory,
        "--cpus",
        config.cpus,
        "--pids-limit",
        str(config.pids_limit),
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "--volume",
        f"{resolved_worktree}:/workspace:rw",
        "--workdir",
        "/workspace",
    ]
    for key, value in sorted(sanitize_container_env(env).items()):
        args.extend(["-e", f"{key}={value}"])
    args.append(config.image)
    args.extend(command)
    return args


def run_in_sandbox(
    command: list[str],
    *,
    worktree: Path,
    config: SandboxConfig | None = None,
    env: dict[str, str] | None = None,
    holdouts_dir: Path | None = None,
) -> SandboxResult:
    """Execute ``command`` inside an isolated container bound only to ``worktree``."""
    cfg = config or SandboxConfig()
    if shutil.which(cfg.runtime) is None:
        raise SandboxError(
            f"container runtime '{cfg.runtime}' not found on PATH (fail-closed)"
        )
    args = build_container_args(
        command=command,
        worktree=worktree,
        config=cfg,
        env=env,
        holdouts_dir=holdouts_dir,
    )
    try:
        completed = subprocess.run(
            args,
            capture_output=True,
            text=True,
            timeout=cfg.timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout if isinstance(exc.stdout, str) else ""
        stderr = exc.stderr if isinstance(exc.stderr, str) else ""
        return SandboxResult(
            exit_code=124,
            stdout=_truncate(stdout),
            stderr=_truncate(stderr or f"timed out after {cfg.timeout_seconds}s"),
            timed_out=True,
        )
    return SandboxResult(
        exit_code=completed.returncode,
        stdout=_truncate(completed.stdout),
        stderr=_truncate(completed.stderr),
        timed_out=False,
    )
