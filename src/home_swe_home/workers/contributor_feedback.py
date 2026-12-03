"""Actionable CI feedback for fork pull requests that fail the CI gate.

Instead of stopping silently, the factory tells an external contributor exactly
which required checks failed, which are missing (usually a stale branch), and
labels the PR ``needs-info``. Feedback is posted at most once per head SHA so a
60-second poll loop never spams the thread.
"""

from __future__ import annotations

from dataclasses import dataclass

from home_swe_home.audit import AuditLog
from home_swe_home.github import CheckSummary, GitHubClient, PullRequestInfo
from home_swe_home.state import StateStore

FAILED_STATES = frozenset({"failure", "error", "timed_out", "cancelled"})


@dataclass(frozen=True)
class CiDiagnosis:
    """Required checks that failed, are missing, or are still pending."""

    failed: list[str]
    missing: list[str]
    pending: list[str]

    @property
    def actionable(self) -> bool:
        """True when the contributor must act (not merely wait)."""
        return bool(self.failed or self.missing)


def diagnose_ci(checks: CheckSummary, required_checks: list[str]) -> CiDiagnosis:
    """Classify each required check as failed, missing, or pending."""
    failed: list[str] = []
    missing: list[str] = []
    pending: list[str] = []
    for name in required_checks:
        state = checks.check_runs.get(name) or checks.statuses.get(name)
        if state is None:
            missing.append(name)
        elif state in FAILED_STATES:
            failed.append(name)
        elif state != "success":
            pending.append(name)
    return CiDiagnosis(failed=failed, missing=missing, pending=pending)


def render_feedback(pr: PullRequestInfo, diagnosis: CiDiagnosis) -> str:
    """Render a contributor-facing comment with concrete next steps."""
    lines = [
        f"Thanks for the contribution! The factory checked `{pr.head_sha[:8]}` "
        "and found a few things to fix before it can be reviewed:",
        "",
    ]
    if diagnosis.failed:
        lines.append("**Failing required checks**")
        lines.extend(f"- `{name}`" for name in diagnosis.failed)
        lines.append("")
        lines.append(
            "Run the repo's local checks (see `AGENTS.md` / `CONTRIBUTING.md`), "
            "for example `uv run ruff format .`, `uv run ruff check .`, "
            "`uv run mypy src`, and `uv run pytest`, then push the fixes."
        )
        lines.append("")
    if diagnosis.missing:
        lines.append("**Required checks that never ran on this branch**")
        lines.extend(f"- `{name}`" for name in diagnosis.missing)
        lines.append("")
        lines.append(
            f"Your branch predates the current CI setup. Please rebase onto "
            f"`{pr.base_ref}` (`git fetch upstream && git rebase "
            f"upstream/{pr.base_ref}`) and force-push."
        )
        lines.append("")
    lines.append(
        "Once you push, the factory will re-check this PR on its next "
        "verification pass. This PR is labeled `needs-info` until then."
    )
    return "\n".join(lines)


async def post_contributor_feedback(
    *,
    repo: str,
    pr: PullRequestInfo,
    checks: CheckSummary,
    required_checks: list[str],
    github: GitHubClient,
    state: StateStore,
    audit: AuditLog,
) -> bool:
    """Post one actionable CI comment per head SHA; return True if posted."""
    diagnosis = diagnose_ci(checks, required_checks)
    if not diagnosis.actionable:
        return False
    if state.feedback_already_posted(repo, pr.number, pr.head_sha):
        return False
    await github.post_comment(repo, pr.number, body=render_feedback(pr, diagnosis))
    labels = sorted({*pr.labels, "needs-info"})
    await github.set_issue_labels(repo, pr.number, labels=labels)
    state.record_feedback_posted(repo, pr.number, pr.head_sha)
    audit.append(
        event="fork.feedback_posted",
        repo=repo,
        payload={
            "pr": pr.number,
            "sha": pr.head_sha,
            "failed": diagnosis.failed,
            "missing": diagnosis.missing,
        },
    )
    return True
