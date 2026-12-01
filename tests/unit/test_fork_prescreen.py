"""Unit tests for safe fork PR pre-screening and GitHub workflow approval."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import httpx
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from home_swe_home.audit import AuditLog
from home_swe_home.cli import main as cli_main
from home_swe_home.config import FactoryConfig, RepoConfig
from home_swe_home.github import GitHubClient, PullRequestInfo
from home_swe_home.notify import DiscordNotifier
from home_swe_home.sandbox import SandboxResult
from home_swe_home.workers.fork_prescreen import (
    _cleanup_fork_checkout,
    _prepare_fork_checkout,
    prescreen_and_approve_fork_pr,
    static_screen_fork_diff,
)


class _StubAuth:
    async def get_installation_token(self, *, client: httpx.AsyncClient) -> str:
        return "ghs_stub"


def _make_fork_pr() -> PullRequestInfo:
    return PullRequestInfo(
        number=65,
        title="feat: add provider",
        body="adds provider",
        head_ref="fix/provider",
        head_sha="abc12345",
        base_ref="main",
        labels=(),
        draft=False,
        is_cross_repository=True,
    )


def test_static_screen_fork_diff() -> None:
    clean = static_screen_fork_diff(
        changed_files=["src/goapauto/a.py", "tests/test_a.py"],
        diff="diff --git a/src/goapauto/a.py b/src/goapauto/a.py\n+x = 1\n",
        protected_paths=[".github/workflows/**", "pyproject.toml#version"],
    )
    assert clean.safe is True
    assert clean.reasons == []

    bad = static_screen_fork_diff(
        changed_files=[".github/workflows/ci.yml", "pyproject.toml", "src/a.py"],
        diff=(
            "diff --git a/pyproject.toml b/pyproject.toml\n"
            '+version = "9.9.9"\n'
            "Binary files a/x.bin and b/x.bin differ\n"
        ),
        protected_paths=[".github/workflows/**", "pyproject.toml#version"],
    )
    assert bad.safe is False
    assert any("forbidden fork path" in r for r in bad.reasons)
    assert any("version bump" in r for r in bad.reasons)
    assert any("binary patch" in r for r in bad.reasons)

    # Deduplication when protected_paths matches same reason string
    dup = static_screen_fork_diff(
        changed_files=["src/secret.py"],
        diff="diff --git a/src/secret.py b/src/secret.py\n+1\n",
        protected_paths=["src/secret.py", "src/secret.py"],
    )
    assert dup.safe is False
    assert len(dup.reasons) == 1


def test_fork_checkout_helpers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    wt_root = tmp_path / "wts"
    existing = wt_root / "goapauto" / "fork-pr-65"
    existing.mkdir(parents=True)

    def ok_git(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(subprocess, "run", ok_git)
    wt = _prepare_fork_checkout(
        repo_path=repo,
        worktree_root=wt_root,
        repo_slug="magitech-ai/goapauto",
        pr_number=65,
    )
    assert wt == existing
    _cleanup_fork_checkout(repo_path=repo, wt_path=existing)
    _cleanup_fork_checkout(repo_path=repo, wt_path=tmp_path / "missing")

    # Fetch error
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, "", "fetch err"),
    )
    with pytest.raises(RuntimeError, match="failed to fetch"):
        _prepare_fork_checkout(
            repo_path=repo,
            worktree_root=wt_root,
            repo_slug="magitech-ai/goapauto",
            pr_number=65,
        )

    # Worktree add error (after fetch succeeds, no existing wt)
    wt_root2 = tmp_path / "wts2"

    def add_fail(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if "fetch" in cmd:
            return subprocess.CompletedProcess(cmd, 0, "", "")
        return subprocess.CompletedProcess(cmd, 1, "", "add err")

    monkeypatch.setattr(subprocess, "run", add_fail)
    with pytest.raises(RuntimeError, match="failed to checkout"):
        _prepare_fork_checkout(
            repo_path=repo,
            worktree_root=wt_root2,
            repo_slug="magitech-ai/goapauto",
            pr_number=65,
        )


async def test_prescreen_and_approve_fork_pr_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    approved_runs: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "PUT" and request.url.path.endswith("/labels"):
            return httpx.Response(200, json=[])
        if request.method == "POST" and request.url.path.endswith("/comments"):
            return httpx.Response(201, json={"id": 1})
        if request.method == "GET" and request.url.path.endswith("/actions/runs"):
            return httpx.Response(200, json={"workflow_runs": [{"id": 999}]})
        if request.method == "POST" and request.url.path.endswith("/approve"):
            approved_runs.append(int(request.url.path.split("/")[-2]))
            return httpx.Response(201, json={})
        return httpx.Response(404)

    audit = AuditLog(tmp_path / "audit.jsonl")
    fcfg = FactoryConfig(
        worktree_root=tmp_path / "wts", holdouts_dir=tmp_path / "holdouts"
    )
    pr = _make_fork_pr()

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        gh = GitHubClient(auth=_StubAuth(), client=client)
        notifier = DiscordNotifier(webhook_url=None)

        assert await gh.list_pending_workflow_runs("magitech-ai/goapauto", "abc") == [
            999
        ]

        # 1. Static screen fails -> escalated
        rcfg_no_local = RepoConfig(slug="magitech-ai/goapauto", local_path=None)
        res_bad = await prescreen_and_approve_fork_pr(
            factory_cfg=fcfg,
            repo_cfg=rcfg_no_local,
            pr=pr,
            changed_files=[".github/workflows/ci.yml"],
            diff="+bad",
            pending_run_ids=[999],
            github=gh,
            audit=audit,
            notifier=notifier,
        )
        assert res_bad.action == "fork_escalated"

        # 2. Clean diff but missing local_path -> escalated
        res_nolocal = await prescreen_and_approve_fork_pr(
            factory_cfg=fcfg,
            repo_cfg=rcfg_no_local,
            pr=pr,
            changed_files=["src/a.py"],
            diff="+ok",
            pending_run_ids=[999],
            github=gh,
            audit=audit,
            notifier=notifier,
        )
        assert res_nolocal.action == "fork_escalated"

        # 3. Sandbox fails
        repo_dir = tmp_path / "repo"
        repo_dir.mkdir()
        wt_dir = tmp_path / "wts" / "goapauto" / "fork-pr-65"
        wt_dir.mkdir(parents=True)
        rcfg = RepoConfig(slug="magitech-ai/goapauto", local_path=repo_dir)
        monkeypatch.setattr(
            "home_swe_home.workers.fork_prescreen._prepare_fork_checkout",
            lambda **kw: wt_dir,
        )
        monkeypatch.setattr(
            "home_swe_home.workers.fork_prescreen._cleanup_fork_checkout",
            lambda **kw: None,
        )
        monkeypatch.setattr(
            "home_swe_home.workers.fork_prescreen.run_in_sandbox",
            lambda *a, **kw: SandboxResult(
                exit_code=1, stdout="", stderr="SyntaxError"
            ),
        )
        res_sfail = await prescreen_and_approve_fork_pr(
            factory_cfg=fcfg,
            repo_cfg=rcfg,
            pr=pr,
            changed_files=["src/a.py"],
            diff="+ok",
            pending_run_ids=[999],
            github=gh,
            audit=audit,
            notifier=notifier,
        )
        assert res_sfail.action == "fork_sandbox_failed"

        # 4. Sandbox passes -> workflow approved
        monkeypatch.setattr(
            "home_swe_home.workers.fork_prescreen.run_in_sandbox",
            lambda *a, **kw: SandboxResult(exit_code=0, stdout="", stderr=""),
        )
        res_ok = await prescreen_and_approve_fork_pr(
            factory_cfg=fcfg,
            repo_cfg=rcfg,
            pr=pr,
            changed_files=["src/a.py"],
            diff="+ok",
            pending_run_ids=[999],
            github=gh,
            audit=audit,
            notifier=notifier,
        )
        assert res_ok.action == "fork_workflows_approved"
        assert approved_runs == [999]


def test_cli_run_once_handles_fork_pr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = tmp_path / "app.pem"
    pem.write_bytes(
        key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    cfg_path = tmp_path / "factory.toml"
    cfg_path.write_text(
        f"""
enabled = true
github_app_id = 123
github_app_installation_id = 456
github_app_private_key_path = "{pem}"
state_db_path = "{tmp_path / "s.db"}"
audit_log_path = "{tmp_path / "a.jsonl"}"
holdouts_dir = "{tmp_path / "holdouts"}"
[[repos]]
slug = "magitech-ai/goapauto"
local_path = "{tmp_path}"
shadow_mode = true
auto_merge_enabled = false
ci_required_checks = ["Test & Lint"]
""".strip(),
        encoding="utf-8",
    )

    def transport(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "access_tokens" in url:
            return httpx.Response(
                201,
                json={"token": "ghs_ok", "expires_at": "2099-01-01T00:00:00Z"},
            )
        if "/pulls?state=open" in url:
            return httpx.Response(
                200,
                json=[
                    {
                        "number": 65,
                        "title": "Fork PR",
                        "body": "desc",
                        "head": {
                            "ref": "feat",
                            "sha": "abc123",
                            "repo": {"full_name": "other/goapauto"},
                        },
                        "base": {"ref": "main"},
                        "labels": [],
                        "draft": False,
                    },
                    {
                        "number": 66,
                        "title": "Fork PR already approved",
                        "body": "desc",
                        "head": {
                            "ref": "feat2",
                            "sha": "def456",
                            "repo": {"full_name": "other/goapauto"},
                        },
                        "base": {"ref": "main"},
                        "labels": [],
                        "draft": False,
                    },
                ],
            )
        if "/files" in url:
            return httpx.Response(200, json=[{"filename": "src/a.py"}])
        if url.endswith("/pulls/65") or url.endswith("/pulls/66"):
            return httpx.Response(200, text="diff --git a/src/a.py b/src/a.py\n+1\n")
        if "/actions/runs" in url and "abc123" in url:
            return httpx.Response(200, json={"workflow_runs": [{"id": 555}]})
        if "/actions/runs" in url and "def456" in url:
            return httpx.Response(200, json={"workflow_runs": []})
        if "/approve" in url:
            return httpx.Response(201, json={})
        if "/check-runs" in url:
            return httpx.Response(200, json={"check_runs": []})
        if "/status" in url:
            return httpx.Response(200, json={"statuses": []})
        if request.method == "POST" and url.endswith("/comments"):
            return httpx.Response(201, json={"id": 1})
        if request.method == "PUT" and url.endswith("/labels"):
            return httpx.Response(200, json=[])
        return httpx.Response(404)

    orig_client = httpx.AsyncClient

    class _MockClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self._inner = orig_client(transport=httpx.MockTransport(transport))

        async def __aenter__(self) -> httpx.AsyncClient:
            return await self._inner.__aenter__()

        async def __aexit__(self, *args: Any) -> None:
            await self._inner.__aexit__(*args)

    monkeypatch.setattr(httpx, "AsyncClient", _MockClient)
    monkeypatch.setattr(
        "home_swe_home.workers.fork_prescreen._prepare_fork_checkout",
        lambda **kw: tmp_path,
    )
    monkeypatch.setattr(
        "home_swe_home.workers.fork_prescreen._cleanup_fork_checkout",
        lambda **kw: None,
    )
    monkeypatch.setattr(
        "home_swe_home.workers.fork_prescreen.run_in_sandbox",
        lambda *a, **kw: SandboxResult(exit_code=0, stdout="", stderr=""),
    )

    assert (
        cli_main(["--config", str(cfg_path), "run-once", "magitech-ai/goapauto"]) == 0
    )
    out = json.loads(capsys.readouterr().out)
    assert out[0]["action"] == "fork_workflows_approved"
    assert out[1]["action"] == "failed_gate"
