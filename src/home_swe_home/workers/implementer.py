"""Isolated worktree + containerized Implementer worker orchestration."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

from home_swe_home.config import (
    FactoryConfig,
    ModelEndpoint,
    RepoConfig,
    find_protected_violations,
)
from home_swe_home.sandbox import SandboxConfig, SandboxResult, run_in_sandbox


class WorktreeError(RuntimeError):
    """Raised when git worktree setup or diff inspection fails."""


@dataclass(frozen=True)
class ImplementationOutcome:
    """Result of one containerized Implementer attempt."""

    branch_name: str
    worktree: Path
    succeeded: bool
    sandbox_result: SandboxResult
    changed_files: list[str]
    diff: str
    protected_violations: list[str]


def _run_git(repo_path: Path, args: list[str]) -> str:
    completed = subprocess.run(
        ["git", "-C", str(repo_path), *args],
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        raise WorktreeError(
            f"git {' '.join(args)} failed ({completed.returncode}): "
            f"{completed.stderr.strip()}"
        )
    return completed.stdout


def prepare_worktree(
    *,
    repo_path: Path,
    worktree_root: Path,
    repo_slug: str,
    branch_name: str,
    base_ref: str = "origin/main",
) -> Path:
    """Create or reuse an isolated git worktree for ``branch_name``."""
    repo_name = repo_slug.rsplit("/", 1)[-1]
    safe_branch = branch_name.replace("/", "-")
    worktree_path = worktree_root / repo_name / safe_branch
    worktree_path.parent.mkdir(parents=True, exist_ok=True)
    if worktree_path.is_dir():
        return worktree_path
    _run_git(
        repo_path,
        ["worktree", "add", "-B", branch_name, str(worktree_path), base_ref],
    )
    return worktree_path


def cleanup_worktree(*, repo_path: Path, worktree_path: Path) -> None:
    """Remove an isolated git worktree cleanly."""
    if not worktree_path.exists():
        return
    _run_git(repo_path, ["worktree", "remove", "--force", str(worktree_path)])


def collect_worktree_diff(
    worktree: Path, *, base_ref: str = "origin/main"
) -> tuple[list[str], str]:
    """Return ``(changed_files, unified_diff)`` against ``base_ref``."""
    names_raw = _run_git(worktree, ["diff", "--name-only", f"{base_ref}...HEAD"])
    changed_files = [line.strip() for line in names_raw.splitlines() if line.strip()]
    diff = _run_git(worktree, ["diff", f"{base_ref}...HEAD"])
    return changed_files, diff


def run_implementer_in_sandbox(
    *,
    factory_cfg: FactoryConfig,
    repo_cfg: RepoConfig,
    worktree: Path,
    branch_name: str,
    endpoint: ModelEndpoint,
    task_prompt: str,
    env: dict[str, str] | None = None,
) -> ImplementationOutcome:
    """Run ``magitech-harness headless`` inside a hardened container on ``worktree``."""
    sandbox_cfg = SandboxConfig(
        runtime=factory_cfg.container_runtime,
        image=factory_cfg.worker_image,
        network="bridge",
    )
    command = [
        "mth",
        "--storage",
        "/tmp/.mth/sessions",
        "--patch",
        factory_cfg.worker_patch_path,
        "--model",
        f"{endpoint.provider}/{endpoint.model}",
        "headless",
        "--json",
        task_prompt,
    ]
    result = run_in_sandbox(
        command,
        worktree=worktree,
        config=sandbox_cfg,
        env=env,
        holdouts_dir=factory_cfg.holdouts_dir,
    )
    changed_files, diff = collect_worktree_diff(worktree)
    violations = find_protected_violations(
        changed_files=changed_files,
        diff=diff,
        protected_paths=repo_cfg.protected_paths,
    )
    return ImplementationOutcome(
        branch_name=branch_name,
        worktree=worktree,
        succeeded=result.exit_code == 0 and not result.timed_out,
        sandbox_result=result,
        changed_files=changed_files,
        diff=diff,
        protected_violations=violations,
    )
