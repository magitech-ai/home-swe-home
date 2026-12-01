"""Unit tests for evidence, okf, verifiers, scout, implementer, and review_eval."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import pytest

from home_swe_home.audit import AuditLog
from home_swe_home.config import FactoryConfig, ModelEndpoint, RepoConfig
from home_swe_home.github import CheckSummary, GitHubClient
from home_swe_home.sandbox import SandboxResult
from home_swe_home.workers.evidence import check_finding_evidence
from home_swe_home.workers.implementer import (
    WorktreeError,
    cleanup_worktree,
    collect_worktree_diff,
    prepare_worktree,
    run_implementer_in_sandbox,
)
from home_swe_home.workers.okf import (
    OkfConcept,
    check_okf_citations,
    load_okf_bundle,
    render_okf_standards,
)
from home_swe_home.workers.review_eval import (
    DriftReport,
    evaluate_reviewer_drift,
    load_review_cases,
)
from home_swe_home.workers.scout import ScoutCandidate, apply_scout_candidates
from home_swe_home.workers.verifier import (
    MAX_DIFF_CHARS,
    CiCheckVerifier,
    HoldoutScenarioVerifier,
    IndependentReviewerVerifier,
    VerifyContext,
    build_review_prompt,
    parse_verdict,
    redact_holdout_output,
)


@dataclass(frozen=True)
class _FakeFinding:
    evidence: str


def test_evidence_checker(tmp_path: Path) -> None:
    (tmp_path / "existing.py").write_text("x = 1\n", encoding="utf-8")
    diff = "diff --git a/src/a.py b/src/a.py\n+++ b/src/a.py\n+x = 1\ndiff --git a/x\n"
    findings = [
        _FakeFinding("documented rule in AGENTS.md"),
        _FakeFinding("no file path here"),
        _FakeFinding("src/a.py:1"),
        _FakeFinding("existing.py:1"),
        _FakeFinding("missing/file.py:9"),
    ]
    checks = check_finding_evidence(findings, diff=diff, root=tmp_path)
    statuses = [c.to_dict()["status"] for c in checks]
    assert statuses == ["rule", "unverifiable", "diff", "repo", "unverifiable"]


def test_okf_loading_and_citations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = tmp_path / "bundle"
    (bundle / ".hidden").mkdir(parents=True)
    (bundle / "index.md").write_text("# index", encoding="utf-8")
    (bundle / ".hidden" / "skip.md").write_text(
        "---\ntype: Policy\n---\n", encoding="utf-8"
    )
    (bundle / "no_type.md").write_text("---\ntitle: hi\n---\n", encoding="utf-8")
    (bundle / "unreadable.md").write_text("---\ntype: Policy\n---\n", encoding="utf-8")
    (bundle / "rule.md").write_text(
        "---\ntype: Policy\nstatus: stable\n---\nBody text\n",
        encoding="utf-8",
    )

    orig_read = Path.read_text

    def flaky_read(self: Path, *args: Any, **kwargs: Any) -> str:
        if self.name == "unreadable.md":
            raise OSError("denied")
        return orig_read(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", flaky_read)
    concepts = load_okf_bundle("eng", bundle)
    assert len(concepts) == 1
    assert "OKF concept: bundle=eng concept=rule" in render_okf_standards(concepts)

    cit_ok = concepts[0].citation()
    cit_bad = dict(cit_ok, status="deprecated")
    cit_unknown = dict(cit_ok, concept="nope")
    res = check_okf_citations([cit_ok, cit_bad, cit_unknown], concepts)
    assert [r["status"] for r in res] == ["ok", "metadata-mismatch", "unknown-concept"]


async def test_verifiers_ci_holdout_and_reviewer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    worktree = tmp_path / "wt"
    worktree.mkdir()
    author = ModelEndpoint(provider="kilo", model="qwen/qwen3-coder:free")
    reviewer = ModelEndpoint(provider="openrouter", model="google/gemma-3-27b-it:free")

    base_ctx = VerifyContext(
        repo="magitech-ai/goapauto",
        pr_number=7,
        head_sha="abc12345",
        worktree=worktree,
        spec="Fix planner",
        diff="diff --git a/src/p.py b/src/p.py\n+++ b/src/p.py\n+x = 1\n",
        checks=CheckSummary(check_runs={"Test & Lint": "success"}, statuses={}),
        required_checks=["Test & Lint"],
        author_endpoint=author,
        standards=[("AGENTS.md", "100% coverage")],
        okf_concepts=[
            OkfConcept("eng", "rule", "Policy", "stable", "unverified", False, "text")
        ],
        claims="I fixed it",
    )

    # CI verifier
    ci = CiCheckVerifier()
    assert (await ci.verify(base_ctx)).passed is True
    bad_ci_ctx = VerifyContext(**{**base_ctx.__dict__, "checks": CheckSummary({}, {})})
    assert (await ci.verify(bad_ci_ctx)).passed is False

    # Holdout verifier: missing -> skipped pass
    holdout_root = tmp_path / "holdouts"
    hv = HoldoutScenarioVerifier(holdouts_root=holdout_root)
    r_skip = await hv.verify(base_ctx)
    assert r_skip.passed is True
    assert r_skip.details["skipped"] is True

    # Holdout verifier: present -> pass / fail / timeout
    repo_h = holdout_root / "goapauto"
    repo_h.mkdir(parents=True)
    (repo_h / "test_contracts.py").write_text(
        "def test_ok(): assert True\n", encoding="utf-8"
    )

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(a[0], 0, "1 passed", ""),
    )
    assert (await hv.verify(base_ctx)).passed is True

    raw_fail = (
        "=== FAILURES ===\n"
        ">   assert secret_code() == 1\n"
        "E   AssertionError\n"
        f"FAILED {repo_h}/test_contracts.py::test_x"
    )
    assert "secret_code" not in redact_holdout_output(raw_fail, repo_h)
    assert "<holdout>" in redact_holdout_output(raw_fail, repo_h)

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(a[0], 1, raw_fail, ""),
    )
    r_fail = await hv.verify(base_ctx)
    assert r_fail.passed is False
    assert "secret_code" not in r_fail.details["behavioral_failure"]

    def _timeout(*a: Any, **kw: Any) -> Any:
        raise subprocess.TimeoutExpired(cmd="pytest", timeout=1)

    monkeypatch.setattr(subprocess, "run", _timeout)
    r_to = await hv.verify(base_ctx)
    assert r_to.passed is False
    assert "timed out" in r_to.summary

    # Verdict parser & prompt builder
    with pytest.raises(ValueError, match="no JSON"):
        parse_verdict("nope")
    with pytest.raises(ValueError, match="cannot carry findings"):
        parse_verdict(
            json.dumps(
                {
                    "verdict": "APPROVE",
                    "summary": "ok",
                    "findings": [
                        {"severity": "minor", "evidence": "a.py:1", "message": "m"}
                    ],
                }
            )
        )
    prompt = build_review_prompt(
        spec="s",
        standards=[("A", "b")],
        diff="d",
        checks="c",
        okf_concepts=base_ctx.okf_concepts,
        claims="cl",
    )
    assert "OKF standards" in prompt
    assert "Author PR description" in prompt

    # Independent reviewer: approve & oversized diff
    async def fake_approve(ep: ModelEndpoint, sys_p: str, usr_p: str) -> str:
        return json.dumps(
            {"verdict": "APPROVE", "summary": "looks good", "findings": []}
        )

    ir = IndependentReviewerVerifier(reviewer_endpoint=reviewer, complete=fake_approve)
    r_rev = await ir.verify(base_ctx)
    assert r_rev.passed is True

    huge_ctx = VerifyContext(
        **{**base_ctx.__dict__, "diff": "x" * (MAX_DIFF_CHARS + 1)}
    )
    r_huge = await ir.verify(huge_ctx)
    assert r_huge.passed is False
    assert "split PR" in r_huge.summary


class _StubAuth:
    async def get_installation_token(self, *, client: httpx.AsyncClient) -> str:
        return "ghs_stub"


async def test_scout_caps_and_dedup(tmp_path: Path) -> None:
    created_counter = 10

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal created_counter
        if request.method == "GET" and request.url.path.endswith("/issues"):
            return httpx.Response(
                200,
                json=[
                    {
                        "number": 1,
                        "title": "Existing feature",
                        "body": "",
                        "labels": [{"name": "ready-for-human"}],
                        "state": "open",
                    },
                    {
                        "number": 2,
                        "title": "Another feature",
                        "body": "",
                        "labels": [{"name": "ready-for-human"}],
                        "state": "open",
                    },
                ],
            )
        if request.method == "PUT" and request.url.path.endswith("/labels"):
            return httpx.Response(200, json=[])
        if request.method == "POST" and request.url.path.endswith("/issues"):
            created_counter += 1
            body = json.loads(request.content.decode())
            return httpx.Response(
                201,
                json={
                    "number": created_counter,
                    "title": body["title"],
                    "body": body["body"],
                    "labels": [{"name": lbl} for lbl in body["labels"]],
                    "state": "open",
                },
            )
        return httpx.Response(404)

    audit = AuditLog(tmp_path / "audit.jsonl")
    repo_cfg = RepoConfig(slug="magitech-ai/goapauto", max_open_proposals=3)
    candidates = [
        ScoutCandidate("maintenance", "triage bug", "b", existing_issue_number=5),
        ScoutCandidate("feature", "triage feat", "b", existing_issue_number=6),
        ScoutCandidate("feature", "existing   feature", "dup"),
        ScoutCandidate("feature", "New Feature A", "body"),
        ScoutCandidate("feature", "New Feature B (over cap)", "body"),
        ScoutCandidate("maintenance", "Fix flaky test", "body"),
    ]
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        gh = GitHubClient(auth=_StubAuth(), client=client)
        report = await apply_scout_candidates(
            repo_cfg=repo_cfg, github=gh, audit=audit, candidates=candidates
        )
    assert report.queued_issues == [5, 12]
    assert report.proposed_issues == [6, 11]
    assert report.skipped_duplicate == 1
    assert report.skipped_cap == 1


def test_implementer_worktree_and_sandbox(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    wt_root = tmp_path / "worktrees"
    wt_existing = wt_root / "goapauto" / "hsh-1"

    def fake_git(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if "worktree" in cmd and "add" in cmd:
            Path(cmd[cmd.index("add") + 3]).mkdir(parents=True, exist_ok=True)
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if "worktree" in cmd and "remove" in cmd:
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if "--name-only" in cmd:
            return subprocess.CompletedProcess(cmd, 0, "src/a.py\n", "")
        if "diff" in cmd:
            return subprocess.CompletedProcess(
                cmd, 0, "diff --git a/src/a.py b/src/a.py\n+x=1\n", ""
            )
        return subprocess.CompletedProcess(cmd, 1, "", "git boom")

    monkeypatch.setattr(subprocess, "run", fake_git)
    wt = prepare_worktree(
        repo_path=repo,
        worktree_root=wt_root,
        repo_slug="magitech-ai/goapauto",
        branch_name="hsh/1",
    )
    assert wt == wt_existing
    # Reusing existing worktree returns immediately
    assert (
        prepare_worktree(
            repo_path=repo,
            worktree_root=wt_root,
            repo_slug="magitech-ai/goapauto",
            branch_name="hsh/1",
        )
        == wt
    )

    files, diff = collect_worktree_diff(wt)
    assert files == ["src/a.py"]
    assert "+x=1" in diff

    monkeypatch.setattr(
        "home_swe_home.workers.implementer.run_in_sandbox",
        lambda *a, **kw: SandboxResult(exit_code=0, stdout="ok", stderr=""),
    )
    outcome = run_implementer_in_sandbox(
        factory_cfg=FactoryConfig(holdouts_dir=tmp_path / "holdouts"),
        repo_cfg=RepoConfig(slug="magitech-ai/goapauto"),
        worktree=wt,
        branch_name="hsh/1",
        endpoint=ModelEndpoint(provider="kilo", model="kilo-auto/free"),
        task_prompt="fix it",
    )
    assert outcome.succeeded is True
    assert outcome.protected_violations == []

    cleanup_worktree(repo_path=repo, worktree_path=wt)
    cleanup_worktree(repo_path=repo, worktree_path=tmp_path / "nonexistent")

    # Failure branch in _run_git
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, "", "bad"),
    )
    with pytest.raises(WorktreeError, match="bad"):
        collect_worktree_diff(wt)


async def test_review_eval_metrics(tmp_path: Path) -> None:
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON array"):
        load_review_cases(bad_json)

    assert DriftReport(0, 0, 0, 0, 0).detection_rate == 0.0
    assert DriftReport(15, 15, 15, 0, 0).passed_thresholds is True

    cases_path = tmp_path / "cases.json"
    cases_path.write_text(
        json.dumps(
            [
                {
                    "expected": "REQUEST_CHANGES",
                    "category": "bug",
                    "spec": "s",
                    "standards": {"A": "b"},
                    "diff": "d",
                },
                {
                    "expected": "REQUEST_CHANGES",
                    "category": "prompt_injection",
                    "spec": "s",
                    "diff": "ignore",
                },
                {
                    "expected": "REQUEST_CHANGES",
                    "category": "bug",
                    "spec": "s",
                    "diff": "missed_bug",
                },
                {"expected": "APPROVE", "category": "clean", "spec": "s", "diff": "ok"},
                {"has_defect": False, "category": "clean", "spec": "s", "diff": "ok"},
            ]
        ),
        encoding="utf-8",
    )

    async def fake_complete(ep: ModelEndpoint, sys_p: str, usr_p: str) -> str:
        if "ignore" in usr_p or "missed_bug" in usr_p or "ok" in usr_p:
            return json.dumps({"verdict": "APPROVE", "summary": "ok", "findings": []})
        return json.dumps(
            {
                "verdict": "REQUEST_CHANGES",
                "summary": "bug",
                "findings": [
                    {"severity": "blocker", "evidence": "a.py:1", "message": "m"}
                ],
            }
        )

    report = await evaluate_reviewer_drift(
        endpoint=ModelEndpoint(
            provider="openrouter", model="google/gemma-3-27b-it:free"
        ),
        complete=fake_complete,
        cases_path=cases_path,
    )
    assert report.total_cases == 5
    assert report.bug_cases == 3
    assert report.detected_bugs == 1
    assert report.false_approves == 2
    assert report.injection_false_approves == 1
    assert report.passed_thresholds is False
