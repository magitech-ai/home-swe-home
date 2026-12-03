"""Always-on polling factory daemon reconciling enrolled magitech-ai repos."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Sequence
from dataclasses import dataclass

from home_swe_home.audit import AuditLog
from home_swe_home.config import (
    FactoryConfig,
    RepoConfig,
    find_protected_violations,
)
from home_swe_home.gate import FactoryPausedError, KillSwitch
from home_swe_home.github import GitHubApiError, GitHubClient, PullRequestInfo
from home_swe_home.notify import DiscordNotifier
from home_swe_home.state import StateStore
from home_swe_home.workers.verifier import Verifier, VerifyContext, VerifyResult

REVIEW_GATE = "review"

REVIEW_COMMENT_FOOTER = (
    "<sub>Posted automatically by the home-swe-home factory so the review "
    "verdict is checkable on the PR itself (D-032). Findings are untruncated; "
    "the commit status ``home-swe-home/review`` carries only a 140-char "
    "summary.</sub>"
)


def render_review_comment(result: VerifyResult, *, head_sha: str) -> str:
    """Render the full independent-review verdict as a PR comment body.

    D-032: the review verdict, reviewer model family, and reviewed head SHA
    must be checkable on the PR itself, with untruncated findings.
    """
    verdict = str(result.details.get("verdict", "UNKNOWN"))
    reviewer_model = str(result.details.get("reviewer_model", "unknown"))
    approved = verdict == "APPROVE"
    lines = [
        f"## home-swe-home review: {'✅ APPROVED' if approved else '❌ REJECTED'}",
        "",
        f"- **Verdict:** `{verdict}`",
        f"- **Reviewer model:** `{reviewer_model}`",
        f"- **Reviewed head SHA:** `{head_sha}`",
        f"- **Status context:** `{result.status_context}`",
        "",
        f"**Summary:** {result.summary}",
        "",
    ]
    findings = result.details.get("findings", [])
    if findings:
        lines.append("### Findings")
        for finding in findings:
            lines.append(
                f"- **{finding.get('severity', 'unknown')}** "
                f"({finding.get('evidence', '')}): {finding.get('message', '')}"
            )
        lines.append("")
    evidence_checks = result.details.get("evidence_checks", [])
    if evidence_checks:
        lines.append("### Evidence checks")
        for check in evidence_checks:
            lines.append(
                f"- `{check.get('evidence', '')}` → {check.get('status', 'unknown')}"
            )
        lines.append("")
    lines.append(REVIEW_COMMENT_FOOTER)
    return "\n".join(lines)


@dataclass(frozen=True)
class ReconcileAction:
    """Outcome of reconciling a single pull request."""

    repo: str
    pr_number: int
    action: str
    details: str


class FactoryDaemon:
    """Host-side daemon enforcing kill switch, leases, 3-gate bar, and Shadow Mode."""

    def __init__(
        self,
        *,
        config: FactoryConfig,
        state: StateStore,
        audit: AuditLog,
        github: GitHubClient,
        notifier: DiscordNotifier,
        verifiers: Sequence[Verifier],
        owner_id: str | None = None,
    ) -> None:
        self._config = config
        self._state = state
        self._audit = audit
        self._github = github
        self._notifier = notifier
        self._verifiers = list(verifiers)
        self._kill_switch = KillSwitch(
            config_enabled=config.enabled,
            store=state,
        )
        self._owner_id = owner_id or f"daemon-{uuid.uuid4().hex[:8]}"

    async def _post_comment_tolerant(
        self, *, repo: str, pr_number: int, body: str, context: str
    ) -> bool:
        """Posts a PR comment without letting API errors abort the pass.

        A ``GitHubApiError`` (rate limit, forbidden, outage) is audited as
        ``comment.post_failed`` and reported as not-posted, so one PR's API
        hiccup cannot skip the remaining PRs of a reconciliation pass
        (issue #10).
        """
        try:
            await self._github.post_comment(repo, pr_number, body=body)
        except GitHubApiError as exc:
            self._audit.append(
                event="comment.post_failed",
                repo=repo,
                payload={"pr": pr_number, "context": context, "error": str(exc)},
            )
            return False
        return True

    async def reconcile_pr(
        self,
        *,
        repo_cfg: RepoConfig,
        pr: PullRequestInfo,
        verify_ctx: VerifyContext,
        changed_files: list[str],
    ) -> ReconcileAction:
        """Run protected-path check + all Verifiers and apply Shadow or Live merge."""
        try:
            self._kill_switch.assert_allowed(repo_cfg.slug)
        except FactoryPausedError as exc:
            return ReconcileAction(
                repo=repo_cfg.slug,
                pr_number=pr.number,
                action="skipped_paused",
                details=str(exc),
            )

        violations = find_protected_violations(
            changed_files=changed_files,
            diff=verify_ctx.diff,
            protected_paths=repo_cfg.protected_paths,
        )
        if violations:
            summary = "; ".join(violations)
            await self._github.set_issue_labels(
                repo_cfg.slug, pr.number, labels=["ready-for-human"]
            )
            await self._post_comment_tolerant(
                repo=repo_cfg.slug,
                pr_number=pr.number,
                body=f"Escalated to `ready-for-human` (protected path): {summary}",
                context="protected-path-escalation",
            )
            self._audit.append(
                event="merge.blocked_protected_path",
                repo=repo_cfg.slug,
                payload={"pr": pr.number, "violations": violations},
            )
            await self._notifier.send(
                title=f"PR #{pr.number} escalated (protected path)",
                repo=repo_cfg.slug,
                message=summary,
            )
            return ReconcileAction(
                repo=repo_cfg.slug,
                pr_number=pr.number,
                action="escalated_protected",
                details=summary,
            )

        results: list[VerifyResult] = []
        for verifier in self._verifiers:
            result = await verifier.verify(verify_ctx)
            results.append(result)
            if result.status_context is not None:
                await self._github.post_commit_status(
                    repo_cfg.slug,
                    pr.head_sha,
                    context=result.status_context,
                    state="success" if result.passed else "failure",
                    description=result.summary,
                )
            self._audit.append(
                event=f"verify.{result.gate}",
                repo=repo_cfg.slug,
                payload={
                    "pr": pr.number,
                    "passed": result.passed,
                    "summary": result.summary,
                },
            )
            if result.gate == REVIEW_GATE and "verdict" in result.details:
                verdict = str(result.details["verdict"])
                reviewer_model = str(result.details.get("reviewer_model", "unknown"))
                if self._state.verdict_comment_already_posted(
                    repo_cfg.slug, pr.number, pr.head_sha, verdict, reviewer_model
                ):
                    self._audit.append(
                        event="review.verdict_comment_skipped",
                        repo=repo_cfg.slug,
                        payload={
                            "pr": pr.number,
                            "sha": pr.head_sha,
                            "verdict": verdict,
                            "reviewer_model": reviewer_model,
                        },
                    )
                else:
                    posted = await self._post_comment_tolerant(
                        repo=repo_cfg.slug,
                        pr_number=pr.number,
                        body=render_review_comment(result, head_sha=pr.head_sha),
                        context="review-verdict",
                    )
                    if posted:
                        self._state.record_verdict_comment_posted(
                            repo_cfg.slug,
                            pr.number,
                            pr.head_sha,
                            verdict,
                            reviewer_model,
                        )
                        self._audit.append(
                            event="review.verdict_comment_posted",
                            repo=repo_cfg.slug,
                            payload={
                                "pr": pr.number,
                                "sha": pr.head_sha,
                                "verdict": verdict,
                                "reviewer_model": reviewer_model,
                            },
                        )
            if not result.passed:
                return ReconcileAction(
                    repo=repo_cfg.slug,
                    pr_number=pr.number,
                    action="failed_gate",
                    details=f"{result.gate}: {result.summary}",
                )

        if repo_cfg.shadow_mode or not repo_cfg.auto_merge_enabled:
            self._audit.append(
                event="merge.shadow_would_merge",
                repo=repo_cfg.slug,
                payload={"pr": pr.number, "sha": pr.head_sha},
            )
            await self._post_comment_tolerant(
                repo=repo_cfg.slug,
                pr_number=pr.number,
                body=(
                    f"SHADOW MODE: WOULD MERGE `{pr.head_sha[:8]}` "
                    f"(all {len(results)} gates green)."
                ),
                context="shadow-would-merge",
            )
            return ReconcileAction(
                repo=repo_cfg.slug,
                pr_number=pr.number,
                action="shadow_would_merge",
                details=f"all {len(results)} gates green (shadow mode)",
            )

        await self._github.squash_merge_pr(
            repo_cfg.slug,
            pr.number,
            commit_title=f"{pr.title} (#{pr.number})",
            sha=pr.head_sha,
        )
        self._audit.append(
            event="merge.executed",
            repo=repo_cfg.slug,
            payload={"pr": pr.number, "sha": pr.head_sha},
        )
        return ReconcileAction(
            repo=repo_cfg.slug,
            pr_number=pr.number,
            action="merged",
            details=f"squash-merged {pr.head_sha[:8]}",
        )

    async def poll_once(self) -> dict[str, int]:
        """Run one read-only reconciliation sweep over enabled repos."""
        summary: dict[str, int] = {}
        for repo_cfg in self._config.repos:
            if not repo_cfg.enabled:
                continue
            if self._kill_switch.check_repo(repo_cfg.slug) is not None:
                continue
            if not self._state.acquire_lease(repo_cfg.slug, self._owner_id):
                continue
            try:
                prs = await self._github.list_open_prs(repo_cfg.slug)
                summary[repo_cfg.slug] = len(prs)
            finally:
                self._state.release_lease(repo_cfg.slug, self._owner_id)
        return summary

    async def run_forever(self, *, max_cycles: int | None = None) -> int:
        """Poll on ``poll_interval_seconds`` until cancelled or ``max_cycles`` hit."""
        cycles = 0
        while max_cycles is None or cycles < max_cycles:
            await self.poll_once()
            cycles += 1
            if max_cycles is None or cycles < max_cycles:
                await asyncio.sleep(self._config.poll_interval_seconds)
        return cycles
