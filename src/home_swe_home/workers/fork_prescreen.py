"""Safe automatic pre-screening for first-time contributor fork pull requests.

Before approving GitHub Actions workflow runs for an untrusted fork PR:
1. Static diff gate rejects workflows, build hooks, protected paths, and binaries.
2. Air-gapped container sandbox (``--network none --read-only``) compiles the
   fetched fork commit with zero credentials and zero host visibility.
3. Only if both gates pass does ``hsh-factory[bot]`` approve pending GHA runs.
"""

from __future__ import annotations

import fnmatch
import subprocess
from dataclasses import dataclass
from pathlib import Path

from home_swe_home.audit import AuditLog
from home_swe_home.config import (
    FactoryConfig,
    RepoConfig,
    find_protected_violations,
)
from home_swe_home.daemon import ReconcileAction
from home_swe_home.github import GitHubClient, PullRequestInfo
from home_swe_home.notify import DiscordNotifier
from home_swe_home.sandbox import SandboxConfig, run_in_sandbox

FORBIDDEN_FORK_PATHS: tuple[str, ...] = (
    ".github/**",
    "pyproject.toml",
    "setup.py",
    "setup.cfg",
    "Makefile",
    "Dockerfile",
    ".pre-commit-config.yaml",
)

BINARY_DIFF_MARKERS: tuple[str, ...] = (
    "Binary files ",
    "GIT binary patch",
)


@dataclass(frozen=True)
class ForkScreenResult:
    """Outcome of the static diff gate on an untrusted fork PR."""

    safe: bool
    reasons: list[str]


def static_screen_fork_diff(
    *,
    changed_files: list[str],
    diff: str,
    protected_paths: list[str],
) -> ForkScreenResult:
    """Reject fork diffs touching workflows, build hooks, or binaries."""
    reasons: list[str] = []
    for file_path in changed_files:
        for pattern in FORBIDDEN_FORK_PATHS:
            if fnmatch.fnmatch(file_path, pattern):
                reasons.append(f"{file_path}: forbidden fork path '{pattern}'")
                break
    for violation in find_protected_violations(
        changed_files=changed_files,
        diff=diff,
        protected_paths=protected_paths,
    ):
        if violation not in reasons:
            reasons.append(violation)
    if any(marker in diff for marker in BINARY_DIFF_MARKERS):
        reasons.append("diff contains binary patch")
    return ForkScreenResult(safe=not reasons, reasons=reasons)


def _prepare_fork_checkout(
    *,
    repo_path: Path,
    worktree_root: Path,
    repo_slug: str,
    pr_number: int,
) -> Path:
    """Fetch ``refs/pull/<N>/head`` into a throwaway detached worktree."""
    repo_name = repo_slug.rsplit("/", 1)[-1]
    wt_path = worktree_root / repo_name / f"fork-pr-{pr_number}"
    wt_path.parent.mkdir(parents=True, exist_ok=True)
    fetch = subprocess.run(
        [
            "git",
            "-C",
            str(repo_path),
            "fetch",
            "origin",
            f"pull/{pr_number}/head",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if fetch.returncode != 0:
        raise RuntimeError(f"failed to fetch PR #{pr_number}: {fetch.stderr.strip()}")
    if wt_path.exists():
        subprocess.run(
            [
                "git",
                "-C",
                str(repo_path),
                "worktree",
                "remove",
                "--force",
                str(wt_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
    add = subprocess.run(
        [
            "git",
            "-C",
            str(repo_path),
            "worktree",
            "add",
            "--detach",
            str(wt_path),
            "FETCH_HEAD",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if add.returncode != 0:
        raise RuntimeError(f"failed to checkout PR #{pr_number}: {add.stderr.strip()}")
    return wt_path


def _cleanup_fork_checkout(*, repo_path: Path, wt_path: Path) -> None:
    if wt_path.exists():
        subprocess.run(
            [
                "git",
                "-C",
                str(repo_path),
                "worktree",
                "remove",
                "--force",
                str(wt_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )


async def prescreen_and_approve_fork_pr(
    *,
    factory_cfg: FactoryConfig,
    repo_cfg: RepoConfig,
    pr: PullRequestInfo,
    changed_files: list[str],
    diff: str,
    pending_run_ids: list[int],
    github: GitHubClient,
    audit: AuditLog,
    notifier: DiscordNotifier,
) -> ReconcileAction:
    """Run static + air-gapped sandbox pre-screen and approve pending GHA runs."""
    screen = static_screen_fork_diff(
        changed_files=changed_files,
        diff=diff,
        protected_paths=repo_cfg.protected_paths,
    )
    if not screen.safe:
        summary = "; ".join(screen.reasons)
        await github.set_issue_labels(
            repo_cfg.slug, pr.number, labels=["ready-for-human"]
        )
        await github.post_comment(
            repo_cfg.slug,
            pr.number,
            body=f"Fork pre-screen escalated to `ready-for-human`: {summary}",
        )
        audit.append(
            event="fork.prescreen_rejected",
            repo=repo_cfg.slug,
            payload={"pr": pr.number, "reasons": screen.reasons},
        )
        await notifier.send(
            title=f"Fork PR #{pr.number} escalated",
            repo=repo_cfg.slug,
            message=summary,
        )
        return ReconcileAction(
            repo=repo_cfg.slug,
            pr_number=pr.number,
            action="fork_escalated",
            details=summary,
        )

    if repo_cfg.local_path is None:
        return ReconcileAction(
            repo=repo_cfg.slug,
            pr_number=pr.number,
            action="fork_escalated",
            details="local_path not configured for air-gapped fork sandbox",
        )

    wt_path = _prepare_fork_checkout(
        repo_path=repo_cfg.local_path,
        worktree_root=factory_cfg.worktree_root,
        repo_slug=repo_cfg.slug,
        pr_number=pr.number,
    )
    try:
        sandbox_cfg = SandboxConfig(
            runtime=factory_cfg.container_runtime,
            image=factory_cfg.container_image,
            network="none",
        )
        result = run_in_sandbox(
            ["python", "-m", "compileall", "-q", "."],
            worktree=wt_path,
            config=sandbox_cfg,
            holdouts_dir=factory_cfg.holdouts_dir,
        )
    finally:
        _cleanup_fork_checkout(repo_path=repo_cfg.local_path, wt_path=wt_path)

    if result.exit_code != 0 or result.timed_out:
        detail = result.stderr.strip() or f"sandbox exit {result.exit_code}"
        audit.append(
            event="fork.sandbox_failed",
            repo=repo_cfg.slug,
            payload={"pr": pr.number, "detail": detail},
        )
        return ReconcileAction(
            repo=repo_cfg.slug,
            pr_number=pr.number,
            action="fork_sandbox_failed",
            details=detail,
        )

    for run_id in pending_run_ids:
        await github.approve_workflow_run(repo_cfg.slug, run_id)

    audit.append(
        event="fork.workflow_approved",
        repo=repo_cfg.slug,
        payload={"pr": pr.number, "run_ids": pending_run_ids},
    )
    return ReconcileAction(
        repo=repo_cfg.slug,
        pr_number=pr.number,
        action="fork_workflows_approved",
        details=f"approved {len(pending_run_ids)} pending workflow run(s)",
    )
