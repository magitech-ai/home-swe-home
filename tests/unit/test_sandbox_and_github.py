"""Unit tests for sandbox, GitHub App auth, GitHub client, and harness runtime."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import httpx
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from home_swe_home.config import ModelEndpoint
from home_swe_home.github import (
    CheckSummary,
    GitHubApiError,
    GitHubClient,
)
from home_swe_home.github_auth import GitHubAppAuth, GitHubAuthError
from home_swe_home.harness_runtime import (
    ModelRoutingError,
    assert_distinct_model_families,
    build_factory_context,
    select_endpoint,
)
from home_swe_home.sandbox import (
    MAX_OUTPUT_CHARS,
    SandboxConfig,
    SandboxError,
    build_container_args,
    run_in_sandbox,
    sanitize_container_env,
)


def _write_test_pem(path: Path) -> Path:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    path.write_bytes(pem)
    return path


def test_sandbox_isolation_and_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert sanitize_container_env(None) == {}
    cleaned = sanitize_container_env(
        {
            "HSH_GITHUB_TOKEN": "secret",
            "GH_TOKEN": "secret",
            "GITHUB_TOKEN": "secret",
            "OPENROUTER_API_KEY": "ok",
        }
    )
    assert cleaned == {"OPENROUTER_API_KEY": "ok"}

    worktree = tmp_path / "wt"
    worktree.mkdir()
    holdouts = tmp_path / "holdouts"
    holdouts.mkdir()

    args = build_container_args(
        command=["echo", "hi"],
        worktree=worktree,
        config=SandboxConfig(),
        env={"OPENROUTER_API_KEY": "ok", "GH_TOKEN": "nope"},
        holdouts_dir=holdouts,
    )
    assert "--read-only" in args
    assert "GH_TOKEN=nope" not in args
    assert "OPENROUTER_API_KEY=ok" in args

    with pytest.raises(SandboxError, match="does not exist"):
        build_container_args(
            command=["echo"],
            worktree=tmp_path / "missing",
            config=SandboxConfig(),
        )

    with pytest.raises(SandboxError, match="overlaps"):
        build_container_args(
            command=["echo"],
            worktree=holdouts,
            config=SandboxConfig(),
            holdouts_dir=holdouts,
        )

    monkeypatch.setattr("shutil.which", lambda _: None)
    with pytest.raises(SandboxError, match="not found"):
        run_in_sandbox(["echo"], worktree=worktree)

    monkeypatch.setattr("shutil.which", lambda _: "/usr/bin/docker")

    def fake_run(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args=args[0],
            returncode=0,
            stdout="x" * (MAX_OUTPUT_CHARS + 50),
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    res = run_in_sandbox(["echo"], worktree=worktree)
    assert res.exit_code == 0
    assert res.stdout.endswith("...[truncated]")

    def fake_timeout(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(cmd="docker", timeout=1, output="part")

    monkeypatch.setattr(subprocess, "run", fake_timeout)
    t_res = run_in_sandbox(["sleep", "99"], worktree=worktree)
    assert t_res.timed_out is True
    assert t_res.exit_code == 124
    assert t_res.stdout == "part"


async def test_github_app_auth(tmp_path: Path) -> None:
    missing_auth = GitHubAppAuth(
        app_id=1, installation_id=2, private_key_path=tmp_path / "nope.pem"
    )
    with pytest.raises(GitHubAuthError, match="not found"):
        missing_auth.create_jwt()

    pem = _write_test_pem(tmp_path / "app.pem")
    auth = GitHubAppAuth(app_id=123, installation_id=456, private_key_path=pem)
    calls = 0

    def ok_handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            201,
            json={"token": f"ghs_tok_{calls}", "expires_at": "2099-01-01T00:00:00Z"},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(ok_handler)) as client:
        tok1 = await auth.get_installation_token(client=client, now=1000.0)
        tok2 = await auth.get_installation_token(client=client, now=1010.0)
        assert tok1 == tok2 == "ghs_tok_1"
        assert calls == 1

    def fail_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"message": "bad jwt"})

    auth_bad = GitHubAppAuth(app_id=123, installation_id=456, private_key_path=pem)
    async with httpx.AsyncClient(transport=httpx.MockTransport(fail_handler)) as client:
        with pytest.raises(GitHubAuthError, match="HTTP 401"):
            await auth_bad.get_installation_token(client=client, now=1000.0)


class _StubAuth:
    async def get_installation_token(self, *, client: httpx.AsyncClient) -> str:
        return "ghs_stub"


async def test_github_client_and_check_summary() -> None:
    summary = CheckSummary(
        check_runs={"Test & Lint": "success", "Lint": "failure"},
        statuses={"home-swe-home/review": "success"},
    )
    assert summary.all_required_green(["Test & Lint", "home-swe-home/review"])
    assert not summary.all_required_green(["Test & Lint", "Missing"])
    assert summary.any_failed(["Lint"])
    assert not summary.any_failed(["Test & Lint"])

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "GET" and path.endswith("/issues"):
            return httpx.Response(
                200,
                json=[
                    {
                        "number": 1,
                        "title": "Fix bug",
                        "body": "desc",
                        "labels": [{"name": "ready-for-agent"}],
                        "state": "open",
                    },
                    {"number": 2, "title": "PR item", "pull_request": {}},
                ],
            )
        if request.method == "POST" and path.endswith("/issues"):
            return httpx.Response(
                201,
                json={
                    "number": 3,
                    "title": "New",
                    "body": "b",
                    "labels": [{"name": "ready-for-human"}],
                    "state": "open",
                },
            )
        if request.method == "PUT" and path.endswith("/labels"):
            return httpx.Response(200, json=[])
        if request.method == "POST" and path.endswith("/comments"):
            return httpx.Response(201, json={"id": 1})
        if request.method == "GET" and path.endswith("/pulls"):
            return httpx.Response(
                200,
                json=[
                    {
                        "number": 10,
                        "title": "PR 10",
                        "body": "b",
                        "head": {"ref": "feat", "sha": "abc12345"},
                        "base": {"ref": "main"},
                        "labels": [{"name": "ready-for-agent"}],
                        "draft": False,
                    }
                ],
            )
        if request.method == "POST" and path.endswith("/pulls"):
            return httpx.Response(
                201,
                json={
                    "number": 11,
                    "title": "PR 11",
                    "body": "b",
                    "head": {"ref": "feat", "sha": "def12345"},
                    "base": {"ref": "main"},
                    "labels": [],
                    "draft": False,
                },
            )
        if path.endswith("/check-runs"):
            return httpx.Response(
                200,
                json={"check_runs": [{"name": "Test & Lint", "conclusion": "success"}]},
            )
        if path.endswith("/status"):
            return httpx.Response(
                200,
                json={
                    "statuses": [
                        {"context": "home-swe-home/review", "state": "success"}
                    ]
                },
            )
        if "/statuses/" in path:
            return httpx.Response(201, json={"state": "success"})
        if path.endswith("/merge"):
            return httpx.Response(200, json={"merged": True})
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        gh = GitHubClient(auth=_StubAuth(), client=client)
        issues = await gh.list_issues("magitech-ai/goapauto", label="ready-for-agent")
        assert len(issues) == 1
        assert issues[0].number == 1

        all_issues = await gh.list_issues("magitech-ai/goapauto")
        assert len(all_issues) == 1

        created = await gh.create_issue(
            "magitech-ai/goapauto",
            title="New",
            body="b",
            labels=["ready-for-human"],
        )
        assert created.number == 3

        await gh.set_issue_labels("magitech-ai/goapauto", 3, labels=["ready-for-agent"])
        await gh.post_comment("magitech-ai/goapauto", 3, body="hello")

        prs = await gh.list_open_prs("magitech-ai/goapauto")
        assert len(prs) == 1
        pr = await gh.create_pull_request(
            "magitech-ai/goapauto", title="PR 11", body="b", head="feat"
        )
        assert pr.number == 11

        checks = await gh.get_check_summary("magitech-ai/goapauto", "abc12345")
        assert checks.all_required_green(["Test & Lint", "home-swe-home/review"])

        await gh.post_commit_status(
            "magitech-ai/goapauto",
            "abc12345",
            context="home-swe-home/review",
            state="success",
            description="ok",
        )
        await gh.squash_merge_pr(
            "magitech-ai/goapauto", 10, commit_title="t", sha="abc12345"
        )

        # Error + 204 empty response paths
        with pytest.raises(GitHubApiError, match="HTTP 404"):
            await gh._request("GET", "/repos/magitech-ai/goapauto/unknown")

    def empty_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(204)

    async with httpx.AsyncClient(transport=httpx.MockTransport(empty_handler)) as c2:
        gh2 = GitHubClient(auth=_StubAuth(), client=c2)
        assert await gh2._request("DELETE", "/x", expected=(204,)) is None


class _CooldownStub:
    def __init__(self, cooled: set[str]) -> None:
        self._cooled = cooled

    def is_provider_in_cooldown(self, provider: str) -> bool:
        return provider in self._cooled


async def test_harness_runtime_routing_and_bootstrap(tmp_path: Path) -> None:
    a = ModelEndpoint(provider="kilo", model="qwen/qwen3-coder:free")
    b = ModelEndpoint(provider="openrouter", model="google/gemma-3-27b-it:free")
    c = ModelEndpoint(provider="nvidia", model="qwen/qwen2.5-coder")

    picked = select_endpoint([a, b], store=_CooldownStub({"kilo"}))
    assert picked == b

    picked2 = select_endpoint([a, b], exclude_family="qwen")
    assert picked2 == b

    with pytest.raises(ModelRoutingError):
        select_endpoint([a], store=_CooldownStub({"kilo"}))

    assert_distinct_model_families(a, b)
    with pytest.raises(ModelRoutingError, match="must differ"):
        assert_distinct_model_families(a, c)

    ctx_impl = await build_factory_context(
        storage_dir=tmp_path / "s1", role="implementer", mount_optional_components=True
    )
    assert ctx_impl is not None

    ctx_scout = await build_factory_context(
        storage_dir=tmp_path / "s2", role="scout", mount_optional_components=False
    )
    assert ctx_scout is not None

    ctx_rev = await build_factory_context(
        storage_dir=tmp_path / "s3", role="reviewer", mount_optional_components=True
    )
    assert ctx_rev is not None
