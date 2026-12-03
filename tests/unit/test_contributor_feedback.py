"""Unit tests for contributor CI feedback and worker-image implementer command."""

from __future__ import annotations

from pathlib import Path

import httpx

from home_swe_home.audit import AuditLog
from home_swe_home.github import CheckSummary, GitHubClient, PullRequestInfo
from home_swe_home.state import StateStore
from home_swe_home.workers.contributor_feedback import (
    diagnose_ci,
    post_contributor_feedback,
    render_feedback,
)


class _StubAuth:
    async def get_installation_token(self, *, client: httpx.AsyncClient) -> str:
        return "ghs_stub"


def _make_pr() -> PullRequestInfo:
    return PullRequestInfo(
        number=65,
        title="feat: add provider",
        body="desc",
        head_ref="fix/provider",
        head_sha="abc12345def",
        base_ref="main",
        labels=("enhancement",),
        draft=False,
        is_cross_repository=True,
    )


def test_diagnose_and_render_feedback() -> None:
    checks = CheckSummary(
        check_runs={
            "Test & Lint": "failure",
            "Build": "in_progress",
            "Docs": "success",
        },
        statuses={},
    )
    diag = diagnose_ci(checks, ["Test & Lint", "Missing Check", "Build", "Docs"])
    assert diag.failed == ["Test & Lint"]
    assert diag.missing == ["Missing Check"]
    assert diag.pending == ["Build"]
    assert diag.actionable is True

    body = render_feedback(_make_pr(), diag)
    assert "Failing required checks" in body
    assert "Test & Lint" in body
    assert "Required checks that never ran" in body
    assert "Missing Check" in body
    assert "`needs-info`" in body
    # The promise must stay honest: verification runs on the factory's next
    # pass, not automatically on push (there is no push trigger).
    assert "next verification pass" in body
    assert "re-checks automatically" not in body

    only_pending = diagnose_ci(checks, ["Build", "Docs"])
    assert only_pending.actionable is False

    only_failed = diagnose_ci(checks, ["Test & Lint"])
    body_fail = render_feedback(_make_pr(), only_failed)
    assert "Failing required checks" in body_fail
    assert "never ran" not in body_fail

    only_missing = diagnose_ci(checks, ["Missing Check"])
    body_miss = render_feedback(_make_pr(), only_missing)
    assert "never ran" in body_miss
    assert "Failing required checks" not in body_miss


async def test_post_contributor_feedback_idempotent(tmp_path: Path) -> None:
    posted_comments: list[str] = []
    set_labels: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path.endswith("/comments"):
            posted_comments.append(request.content.decode())
            return httpx.Response(201, json={"id": 1})
        if request.method == "PUT" and request.url.path.endswith("/labels"):
            import json

            set_labels.append(json.loads(request.content.decode())["labels"])
            return httpx.Response(200, json=[])
        return httpx.Response(404)

    state = StateStore(tmp_path / "state.db")
    audit = AuditLog(tmp_path / "audit.jsonl")
    pr = _make_pr()
    try:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            gh = GitHubClient(auth=_StubAuth(), client=client)

            # Not actionable (all green) -> False
            ok = await post_contributor_feedback(
                repo="magitech-ai/goapauto",
                pr=pr,
                checks=CheckSummary({"Test & Lint": "success"}, {}),
                required_checks=["Test & Lint"],
                github=gh,
                state=state,
                audit=audit,
            )
            assert ok is False
            assert posted_comments == []

            # Actionable -> posts once, labels needs-info, records in state
            first = await post_contributor_feedback(
                repo="magitech-ai/goapauto",
                pr=pr,
                checks=CheckSummary({"Test & Lint": "failure"}, {}),
                required_checks=["Test & Lint"],
                github=gh,
                state=state,
                audit=audit,
            )
            assert first is True
            assert len(posted_comments) == 1
            assert set_labels == [["enhancement", "needs-info"]]
            assert state.feedback_already_posted(
                "magitech-ai/goapauto", pr.number, pr.head_sha
            )

            # Second call for same head SHA -> idempotent no-op
            second = await post_contributor_feedback(
                repo="magitech-ai/goapauto",
                pr=pr,
                checks=CheckSummary({"Test & Lint": "failure"}, {}),
                required_checks=["Test & Lint"],
                github=gh,
                state=state,
                audit=audit,
            )
            assert second is False
            assert len(posted_comments) == 1
    finally:
        state.close()
