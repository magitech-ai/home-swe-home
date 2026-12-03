"""Unit tests for FactoryDaemon reconciliation loop and hsh CLI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from home_swe_home.audit import AuditLog
from home_swe_home.cli import main as cli_main
from home_swe_home.config import FactoryConfig, ModelEndpoint, RepoConfig
from home_swe_home.daemon import FactoryDaemon, render_review_comment
from home_swe_home.github import CheckSummary, GitHubClient, PullRequestInfo
from home_swe_home.notify import DiscordNotifier
from home_swe_home.state import StateStore
from home_swe_home.workers.verifier import VerifyContext, VerifyResult


class _StubAuth:
    async def get_installation_token(self, *, client: httpx.AsyncClient) -> str:
        return "ghs_stub"


class _StubVerifier:
    def __init__(self, result: VerifyResult) -> None:
        self._result = result

    async def verify(self, ctx: VerifyContext) -> VerifyResult:
        return self._result


def _make_pr() -> PullRequestInfo:
    return PullRequestInfo(
        number=9,
        title="Fix edge case",
        body="desc",
        head_ref="hsh/issue-9",
        head_sha="deadbeef1234",
        base_ref="main",
        labels=("ready-for-agent",),
        draft=False,
    )


def _make_verify_ctx(
    tmp_path: Path, diff: str = "diff --git a/x.py b/x.py\n+1\n"
) -> VerifyContext:
    return VerifyContext(
        repo="magitech-ai/goapauto",
        pr_number=9,
        head_sha="deadbeef1234",
        worktree=tmp_path,
        spec="spec",
        diff=diff,
        checks=CheckSummary({"Test & Lint": "success"}, {}),
        required_checks=["Test & Lint"],
        author_endpoint=ModelEndpoint(provider="kilo", model="kilo-auto/free"),
    )


async def test_daemon_reconcile_paths_and_polling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events_hit: list[str] = []

    def gh_handler(request: httpx.Request) -> httpx.Response:
        events_hit.append(f"{request.method} {request.url.path}")
        if request.method == "PUT" and request.url.path.endswith("/labels"):
            return httpx.Response(200, json=[])
        if request.method == "POST" and request.url.path.endswith("/comments"):
            return httpx.Response(201, json={"id": 1})
        if request.method == "POST" and "/statuses/" in request.url.path:
            return httpx.Response(201, json={"state": "success"})
        if request.method == "PUT" and request.url.path.endswith("/merge"):
            return httpx.Response(200, json={"merged": True})
        if request.method == "GET" and request.url.path.endswith("/pulls"):
            return httpx.Response(200, json=[])
        return httpx.Response(404)

    state = StateStore(tmp_path / "state.db")
    audit = AuditLog(tmp_path / "audit.jsonl")
    repo_shadow = RepoConfig(
        slug="magitech-ai/goapauto", shadow_mode=True, auto_merge_enabled=False
    )
    repo_live = RepoConfig(
        slug="magitech-ai/goapauto", shadow_mode=False, auto_merge_enabled=True
    )
    repo_disabled = RepoConfig(slug="magitech-ai/voice_io", enabled=False)
    cfg = FactoryConfig(
        poll_interval_seconds=5,
        state_db_path=tmp_path / "state.db",
        audit_log_path=tmp_path / "audit.jsonl",
        repos=[repo_shadow, repo_disabled],
    )
    pr = _make_pr()

    try:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(gh_handler)
        ) as client:
            gh = GitHubClient(auth=_StubAuth(), client=client)
            notifier = DiscordNotifier(webhook_url=None)
            pass_ci = _StubVerifier(VerifyResult("ci", None, True, "ci ok"))
            pass_rev = _StubVerifier(
                VerifyResult("review", "home-swe-home/review", True, "approved")
            )
            fail_rev = _StubVerifier(
                VerifyResult("review", "home-swe-home/review", False, "bug found")
            )

            daemon = FactoryDaemon(
                config=cfg,
                state=state,
                audit=audit,
                github=gh,
                notifier=notifier,
                verifiers=[pass_ci, pass_rev],
            )

            # 1. Paused repo skips
            state.pause_repo("magitech-ai/goapauto")
            res_paused = await daemon.reconcile_pr(
                repo_cfg=repo_shadow,
                pr=pr,
                verify_ctx=_make_verify_ctx(tmp_path),
                changed_files=["src/a.py"],
            )
            assert res_paused.action == "skipped_paused"
            state.resume_repo("magitech-ai/goapauto")

            # 2. Protected path escalates
            res_prot = await daemon.reconcile_pr(
                repo_cfg=repo_shadow,
                pr=pr,
                verify_ctx=_make_verify_ctx(tmp_path),
                changed_files=[".github/workflows/ci.yml"],
            )
            assert res_prot.action == "escalated_protected"

            # 3. Failed gate stops before merge
            daemon_fail = FactoryDaemon(
                config=cfg,
                state=state,
                audit=audit,
                github=gh,
                notifier=notifier,
                verifiers=[pass_ci, fail_rev],
            )
            res_fail = await daemon_fail.reconcile_pr(
                repo_cfg=repo_live,
                pr=pr,
                verify_ctx=_make_verify_ctx(tmp_path),
                changed_files=["src/a.py"],
            )
            assert res_fail.action == "failed_gate"

            # 4. Shadow Mode logs WOULD MERGE
            res_shadow = await daemon.reconcile_pr(
                repo_cfg=repo_shadow,
                pr=pr,
                verify_ctx=_make_verify_ctx(tmp_path),
                changed_files=["src/a.py"],
            )
            assert res_shadow.action == "shadow_would_merge"

            # 5. Live Mode executes squash merge
            res_live = await daemon.reconcile_pr(
                repo_cfg=repo_live,
                pr=pr,
                verify_ctx=_make_verify_ctx(tmp_path),
                changed_files=["src/a.py"],
            )
            assert res_live.action == "merged"

            # 6. Polling sweep respects disabled, paused, and leased repos
            assert await daemon.poll_once() == {"magitech-ai/goapauto": 0}
            state.pause_repo("magitech-ai/goapauto")
            assert await daemon.poll_once() == {}
            state.resume_repo("magitech-ai/goapauto")
            assert state.acquire_lease("magitech-ai/goapauto", "other-owner")
            assert await daemon.poll_once() == {}
            state.release_lease("magitech-ai/goapauto", "other-owner")

            # 7. run_forever bounded by max_cycles
            async def no_sleep(_: Any) -> None:
                return None

            monkeypatch.setattr("asyncio.sleep", no_sleep)
            assert await daemon.run_forever(max_cycles=2) == 2
    finally:
        state.close()


async def test_daemon_posts_review_verdict_comment(tmp_path: Path) -> None:
    """D-032: the review verdict lands on the PR itself, untruncated."""
    comment_bodies: list[str] = []

    def gh_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path.endswith("/comments"):
            comment_bodies.append(str(json.loads(request.content)["body"]))
            return httpx.Response(201, json={"id": 1})
        if request.method == "POST" and "/statuses/" in request.url.path:
            return httpx.Response(201, json={"state": "failure"})
        return httpx.Response(404)

    state = StateStore(tmp_path / "state.db")
    audit = AuditLog(tmp_path / "audit.jsonl")
    repo_live = RepoConfig(
        slug="magitech-ai/goapauto", shadow_mode=False, auto_merge_enabled=True
    )
    cfg = FactoryConfig(
        poll_interval_seconds=5,
        state_db_path=tmp_path / "state.db",
        audit_log_path=tmp_path / "audit.jsonl",
        repos=[repo_live],
    )
    rejected_review = VerifyResult(
        gate="review",
        status_context="home-swe-home/review",
        passed=False,
        summary="found a blocking bug",
        details={
            "verdict": "REQUEST_CHANGES",
            "reviewer_model": "openrouter/google/gemma-4-31b-it:free",
            "findings": [
                {
                    "severity": "blocker",
                    "evidence": "src/a.py:3",
                    "message": "off-by-one in loop bound",
                }
            ],
            "evidence_checks": [{"evidence": "src/a.py:3", "status": "diff"}],
            "okf_checks": [],
        },
    )
    empty_review = VerifyResult(
        gate="review",
        status_context="home-swe-home/review",
        passed=False,
        summary="diff exceeds review budget; split PR",
    )

    try:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(gh_handler)
        ) as client:
            gh = GitHubClient(auth=_StubAuth(), client=client)
            daemon = FactoryDaemon(
                config=cfg,
                state=state,
                audit=audit,
                github=gh,
                notifier=DiscordNotifier(webhook_url=None),
                verifiers=[_StubVerifier(rejected_review)],
            )
            res = await daemon.reconcile_pr(
                repo_cfg=repo_live,
                pr=_make_pr(),
                verify_ctx=_make_verify_ctx(tmp_path),
                changed_files=["src/a.py"],
            )
            assert res.action == "failed_gate"

            daemon_empty = FactoryDaemon(
                config=cfg,
                state=state,
                audit=audit,
                github=gh,
                notifier=DiscordNotifier(webhook_url=None),
                verifiers=[_StubVerifier(empty_review)],
            )
            res_empty = await daemon_empty.reconcile_pr(
                repo_cfg=repo_live,
                pr=_make_pr(),
                verify_ctx=_make_verify_ctx(tmp_path),
                changed_files=["src/a.py"],
            )
            assert res_empty.action == "failed_gate"
    finally:
        state.close()

    # Exactly one comment: the rejected review. The early-fail review without
    # a parsed verdict must not post one.
    assert len(comment_bodies) == 1
    body = comment_bodies[0]
    assert "❌ REJECTED" in body
    assert "`REQUEST_CHANGES`" in body
    assert "`openrouter/google/gemma-4-31b-it:free`" in body
    assert f"`{_make_pr().head_sha}`" in body
    assert "found a blocking bug" in body
    assert "off-by-one in loop bound" in body
    assert "`src/a.py:3`" in body and "diff" in body
    assert "D-032" in body
    events = [e.event for e in audit.read_recent(limit=10)]
    assert "verify.review" in events
    assert "review.verdict_comment_posted" in events


def test_render_review_comment_approved() -> None:
    """Approved verdicts render without findings or evidence-check sections."""
    result = VerifyResult(
        gate="review",
        status_context="home-swe-home/review",
        passed=True,
        summary="clean change",
        details={
            "verdict": "APPROVE",
            "reviewer_model": "nvidia/meta/llama-3.3-70b-instruct",
            "findings": [],
            "evidence_checks": [],
        },
    )
    body = render_review_comment(result, head_sha="abc123def")
    assert "✅ APPROVED" in body
    assert "`APPROVE`" in body
    assert "`nvidia/meta/llama-3.3-70b-instruct`" in body
    assert "`abc123def`" in body
    assert "**Summary:** clean change" in body
    assert "### Findings" not in body
    assert "### Evidence checks" not in body
    assert "D-032" in body


async def test_daemon_dedups_verdict_comment_per_sha_and_verdict(
    tmp_path: Path,
) -> None:
    """Issue #10: repeated passes do not re-post the same verdict comment."""
    comment_bodies: list[str] = []

    def gh_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path.endswith("/comments"):
            comment_bodies.append(str(json.loads(request.content)["body"]))
            return httpx.Response(201, json={"id": 1})
        if request.method == "POST" and "/statuses/" in request.url.path:
            return httpx.Response(201, json={"state": "failure"})
        return httpx.Response(404)

    state = StateStore(tmp_path / "state.db")
    audit = AuditLog(tmp_path / "audit.jsonl")
    repo_live = RepoConfig(
        slug="magitech-ai/goapauto", shadow_mode=False, auto_merge_enabled=True
    )
    repo_shadow = RepoConfig(
        slug="magitech-ai/goapauto", shadow_mode=True, auto_merge_enabled=False
    )
    cfg = FactoryConfig(
        poll_interval_seconds=5,
        state_db_path=tmp_path / "state.db",
        audit_log_path=tmp_path / "audit.jsonl",
        repos=[repo_live],
    )
    rejected = VerifyResult(
        gate="review",
        status_context="home-swe-home/review",
        passed=False,
        summary="found a blocking bug",
        details={"verdict": "REQUEST_CHANGES", "reviewer_model": "r/m"},
    )
    approved = VerifyResult(
        gate="review",
        status_context="home-swe-home/review",
        passed=True,
        summary="clean change",
        details={"verdict": "APPROVE", "reviewer_model": "r/m"},
    )

    def build(result: VerifyResult, repo_cfg: RepoConfig) -> FactoryDaemon:
        return FactoryDaemon(
            config=cfg,
            state=state,
            audit=audit,
            github=GitHubClient(auth=_StubAuth(), client=client),
            notifier=DiscordNotifier(webhook_url=None),
            verifiers=[_StubVerifier(result)],
        )

    try:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(gh_handler)
        ) as client:
            for _ in range(2):
                res = await build(rejected, repo_live).reconcile_pr(
                    repo_cfg=repo_live,
                    pr=_make_pr(),
                    verify_ctx=_make_verify_ctx(tmp_path),
                    changed_files=["src/a.py"],
                )
                assert res.action == "failed_gate"
            # A changed verdict on the same head SHA posts again.
            res = await build(approved, repo_shadow).reconcile_pr(
                repo_cfg=repo_shadow,
                pr=_make_pr(),
                verify_ctx=_make_verify_ctx(tmp_path),
                changed_files=["src/a.py"],
            )
            assert res.action == "shadow_would_merge"
    finally:
        state.close()

    verdict_bodies = [b for b in comment_bodies if "home-swe-home review:" in b]
    assert len(verdict_bodies) == 2
    assert verdict_bodies[0].startswith("## home-swe-home review: ❌ REJECTED")
    assert verdict_bodies[1].startswith("## home-swe-home review: ✅ APPROVED")
    events = [e.event for e in audit.read_recent(limit=30)]
    assert events.count("review.verdict_comment_posted") == 2
    assert "review.verdict_comment_skipped" in events


async def test_daemon_survives_comment_post_failure(tmp_path: Path) -> None:
    """Issue #10: a comment API failure is audited and never aborts the pass."""
    fail_comments = True
    comment_bodies: list[str] = []

    def gh_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path.endswith("/comments"):
            if fail_comments:
                return httpx.Response(500, json={"message": "boom"})
            comment_bodies.append(str(json.loads(request.content)["body"]))
            return httpx.Response(201, json={"id": 1})
        if request.method == "POST" and "/statuses/" in request.url.path:
            return httpx.Response(201, json={"state": "failure"})
        return httpx.Response(404)

    state = StateStore(tmp_path / "state.db")
    audit = AuditLog(tmp_path / "audit.jsonl")
    repo_live = RepoConfig(
        slug="magitech-ai/goapauto", shadow_mode=False, auto_merge_enabled=True
    )
    cfg = FactoryConfig(
        poll_interval_seconds=5,
        state_db_path=tmp_path / "state.db",
        audit_log_path=tmp_path / "audit.jsonl",
        repos=[repo_live],
    )
    rejected = VerifyResult(
        gate="review",
        status_context="home-swe-home/review",
        passed=False,
        summary="found a blocking bug",
        details={"verdict": "REQUEST_CHANGES", "reviewer_model": "r/m"},
    )
    pr = _make_pr()

    try:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(gh_handler)
        ) as client:
            daemon = FactoryDaemon(
                config=cfg,
                state=state,
                audit=audit,
                github=GitHubClient(auth=_StubAuth(), client=client),
                notifier=DiscordNotifier(webhook_url=None),
                verifiers=[_StubVerifier(rejected)],
            )
            res = await daemon.reconcile_pr(
                repo_cfg=repo_live,
                pr=pr,
                verify_ctx=_make_verify_ctx(tmp_path),
                changed_files=["src/a.py"],
            )
            assert res.action == "failed_gate"
            assert not state.verdict_comment_already_posted(
                repo_live.slug, pr.number, pr.head_sha, "REQUEST_CHANGES", "r/m"
            )

            fail_comments = False
            res = await daemon.reconcile_pr(
                repo_cfg=repo_live,
                pr=pr,
                verify_ctx=_make_verify_ctx(tmp_path),
                changed_files=["src/a.py"],
            )
            assert res.action == "failed_gate"
            assert state.verdict_comment_already_posted(
                repo_live.slug, pr.number, pr.head_sha, "REQUEST_CHANGES", "r/m"
            )
    finally:
        state.close()

    # Only the retry posted; the failed attempt left no comment behind.
    verdict_bodies = [b for b in comment_bodies if "home-swe-home review:" in b]
    assert len(verdict_bodies) == 1
    events = [e.event for e in audit.read_recent(limit=30)]
    assert "comment.post_failed" in events
    assert events.count("review.verdict_comment_posted") == 1


async def test_daemon_comment_failure_keeps_escalation_and_shadow(
    tmp_path: Path,
) -> None:
    """Issue #12: comment failures don't block escalation or shadow actions."""
    label_paths: list[str] = []

    def gh_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path.endswith("/comments"):
            return httpx.Response(500, json={"message": "boom"})
        if request.method == "PUT" and request.url.path.endswith("/labels"):
            label_paths.append(request.url.path)
            return httpx.Response(200, json=[])
        if request.method == "POST" and "/statuses/" in request.url.path:
            return httpx.Response(201, json={"state": "success"})
        return httpx.Response(404)

    state = StateStore(tmp_path / "state.db")
    audit = AuditLog(tmp_path / "audit.jsonl")
    repo_shadow = RepoConfig(
        slug="magitech-ai/goapauto", shadow_mode=True, auto_merge_enabled=False
    )
    cfg = FactoryConfig(
        poll_interval_seconds=5,
        state_db_path=tmp_path / "state.db",
        audit_log_path=tmp_path / "audit.jsonl",
        repos=[repo_shadow],
    )
    approved = VerifyResult(
        gate="review",
        status_context="home-swe-home/review",
        passed=True,
        summary="clean change",
        details={"verdict": "APPROVE", "reviewer_model": "r/m"},
    )
    pr = _make_pr()

    try:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(gh_handler)
        ) as client:
            daemon = FactoryDaemon(
                config=cfg,
                state=state,
                audit=audit,
                github=GitHubClient(auth=_StubAuth(), client=client),
                notifier=DiscordNotifier(webhook_url=None),
                verifiers=[_StubVerifier(approved)],
            )
            # 1. Protected-path escalation still labels and returns its action.
            res_prot = await daemon.reconcile_pr(
                repo_cfg=repo_shadow,
                pr=pr,
                verify_ctx=_make_verify_ctx(tmp_path),
                changed_files=[".github/workflows/ci.yml"],
            )
            assert res_prot.action == "escalated_protected"
            assert len(label_paths) == 1
            assert label_paths[0].endswith("/issues/9/labels")

            # 2. A shadow pass still returns shadow_would_merge despite the
            #    verdict and shadow comments both failing to post.
            res_shadow = await daemon.reconcile_pr(
                repo_cfg=repo_shadow,
                pr=pr,
                verify_ctx=_make_verify_ctx(tmp_path),
                changed_files=["src/a.py"],
            )
            assert res_shadow.action == "shadow_would_merge"
            assert not state.verdict_comment_already_posted(
                repo_shadow.slug, pr.number, pr.head_sha, "APPROVE", "r/m"
            )
    finally:
        state.close()

    events = [
        e for e in audit.read_recent(limit=30) if e.event == "comment.post_failed"
    ]
    assert {e.payload["context"] for e in events} == {
        "protected-path-escalation",
        "review-verdict",
        "shadow-would-merge",
    }
    assert not [
        e
        for e in audit.read_recent(limit=30)
        if e.event == "review.verdict_comment_posted"
    ]


def test_cli_commands(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg_path = tmp_path / "factory.toml"
    # Default config path when file missing
    assert cli_main(["--config", str(cfg_path), "status"]) == 0
    out_default = json.loads(capsys.readouterr().out)
    assert out_default["global_enabled"] is True

    db_path = tmp_path / "s.db"
    audit_path = tmp_path / "a.jsonl"
    cfg_path.write_text(
        f"""
enabled = true
state_db_path = "{db_path}"
audit_log_path = "{audit_path}"
[[repos]]
slug = "magitech-ai/goapauto"
""".strip(),
        encoding="utf-8",
    )

    assert (
        cli_main(
            [
                "--config",
                str(cfg_path),
                "pause",
                "magitech-ai/goapauto",
                "--reason",
                "test",
            ]
        )
        == 0
    )
    assert "Paused magitech-ai/goapauto" in capsys.readouterr().out

    assert cli_main(["--config", str(cfg_path), "status"]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["paused_repos"] == {"magitech-ai/goapauto": "test"}
    assert status["enrolled_repos"][0]["slug"] == "magitech-ai/goapauto"

    assert cli_main(["--config", str(cfg_path), "resume", "magitech-ai/goapauto"]) == 0
    assert "Resumed magitech-ai/goapauto" in capsys.readouterr().out

    assert cli_main(["--config", str(cfg_path), "audit", "--limit", "10"]) == 0
    audit_lines = capsys.readouterr().out.strip().splitlines()
    assert len(audit_lines) == 2
