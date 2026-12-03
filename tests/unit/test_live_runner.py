"""Unit tests for llm_client, PR diff/files helpers, and CLI run-once / review-eval."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from home_swe_home.cli import _build_github_auth
from home_swe_home.cli import main as cli_main
from home_swe_home.config import FactoryConfig, ModelEndpoint
from home_swe_home.github import GitHubApiError, GitHubClient
from home_swe_home.github_auth import GitHubAuthError
from home_swe_home.harness_runtime import ModelRoutingError
from home_swe_home.llm_client import (
    LlmCallError,
    complete_chat,
    complete_with_fallback,
    resolve_endpoint_headers,
    resolve_endpoint_url,
)
from home_swe_home.state import StateStore


def _write_pem(path: Path) -> Path:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    path.write_bytes(
        key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    return path


async def test_llm_client_and_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ep_unknown = ModelEndpoint(provider="mystery", model="m")
    with pytest.raises(LlmCallError, match="unknown provider"):
        resolve_endpoint_url(ep_unknown)

    ep_kilo = ModelEndpoint(provider="kilo", model="kilo-auto/free")
    assert resolve_endpoint_url(ep_kilo).endswith("/chat/completions")
    assert resolve_endpoint_headers(ep_kilo) == {"Content-Type": "application/json"}

    ep_or = ModelEndpoint(provider="openrouter", model="google/gemma-3-27b-it:free")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(LlmCallError, match="missing API key"):
        resolve_endpoint_headers(ep_or)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    assert resolve_endpoint_headers(ep_or)["Authorization"] == "Bearer sk-test"

    ep_nv = ModelEndpoint(provider="nvidia", model="meta/llama-3.3-70b-instruct")
    monkeypatch.setenv("NVIDIA_API_KEY", "nv-test")

    def handler(request: httpx.Request) -> httpx.Response:
        if "openrouter" in str(request.url):
            return httpx.Response(429, json={"error": "rate limited"})
        if "nvidia" in str(request.url):
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "ok-nv"}}]},
            )
        return httpx.Response(500)

    store = StateStore(tmp_path / "state.db")
    try:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            used, text = await complete_with_fallback(
                [ep_or, ep_nv], "sys", "usr", client=client, state=store
            )
            assert used == ep_nv
            assert text == "ok-nv"
            assert store.is_provider_in_cooldown("openrouter")

            # Skips openrouter in cooldown on second call
            used2, _ = await complete_with_fallback(
                [ep_or, ep_nv], "sys", "usr", client=client, state=store
            )
            assert used2 == ep_nv

            # All fail -> ModelRoutingError
            with pytest.raises(ModelRoutingError, match="all endpoints failed"):
                await complete_with_fallback([ep_kilo], "sys", "usr", client=client)

            with pytest.raises(LlmCallError, match="HTTP 500"):
                await complete_chat(ep_kilo, "sys", "usr", client=client)

        def timeout_handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("timed out")

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(timeout_handler)
        ) as tclient:
            with pytest.raises(LlmCallError, match="transport error"):
                await complete_chat(ep_kilo, "sys", "usr", client=tclient)
    finally:
        store.close()


class _StubAuth:
    async def get_installation_token(self, *, client: httpx.AsyncClient) -> str:
        return "ghs_stub"


async def test_github_pr_files_and_diff() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/files"):
            return httpx.Response(200, json=[{"filename": "src/a.py"}])
        if request.url.path.endswith("/pulls/5"):
            return httpx.Response(200, text="diff --git a/src/a.py b/src/a.py\n+1\n")
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        gh = GitHubClient(auth=_StubAuth(), client=client)
        assert await gh.get_pr_files("magitech-ai/goapauto", 5) == ["src/a.py"]
        assert "+1" in await gh.get_pr_diff("magitech-ai/goapauto", 5)
        with pytest.raises(GitHubApiError, match="HTTP 404"):
            await gh.get_pr_diff("magitech-ai/goapauto", 99)


def test_cli_run_once_and_review_eval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(GitHubAuthError, match="must be set"):
        _build_github_auth(FactoryConfig())

    pem = _write_pem(tmp_path / "app.pem")
    env_file = tmp_path / ".env"
    env_file.write_text("OPENROUTER_API_KEY=sk-test\n", encoding="utf-8")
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

    def transport_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "access_tokens" in url:
            return httpx.Response(
                201,
                json={"token": "ghs_ok", "expires_at": "2099-01-01T00:00:00Z"},
            )
        if url.endswith("/pulls?state=open&per_page=50"):
            return httpx.Response(
                200,
                json=[
                    {
                        "number": 7,
                        "title": "Fix",
                        "body": "Body",
                        "head": {
                            "ref": "b",
                            "sha": "abc12345",
                            "repo": {"full_name": "magitech-ai/goapauto"},
                        },
                        "base": {"ref": "main"},
                        "labels": [],
                        "draft": False,
                    }
                ],
            )
        if url.endswith("/check-runs"):
            return httpx.Response(
                200,
                json={"check_runs": [{"name": "Test & Lint", "conclusion": "success"}]},
            )
        if url.endswith("/status"):
            return httpx.Response(200, json={"statuses": []})
        if "/files" in url:
            return httpx.Response(200, json=[{"filename": "src/a.py"}])
        if url.endswith("/pulls/7"):
            return httpx.Response(200, text="diff --git a/src/a.py b/src/a.py\n+1\n")
        if "/statuses/" in url:
            return httpx.Response(201, json={"state": "success"})
        if url.endswith("/comments"):
            return httpx.Response(201, json={"id": 1})
        if "chat/completions" in url:
            verdict = json.dumps(
                {"verdict": "APPROVE", "summary": "clean", "findings": []}
            )
            return httpx.Response(
                200, json={"choices": [{"message": {"content": verdict}}]}
            )
        return httpx.Response(404)

    orig_async_client = httpx.AsyncClient

    class _MockAsyncClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self._inner = orig_async_client(
                transport=httpx.MockTransport(transport_handler)
            )

        async def __aenter__(self) -> httpx.AsyncClient:
            return await self._inner.__aenter__()

        async def __aexit__(self, *args: Any) -> None:
            await self._inner.__aexit__(*args)

    monkeypatch.setattr(httpx, "AsyncClient", _MockAsyncClient)

    assert (
        cli_main(["--config", str(cfg_path), "run-once", "magitech-ai/goapauto"]) == 0
    )
    out = json.loads(capsys.readouterr().out)
    assert out[0]["action"] == "shadow_would_merge"

    with pytest.raises(ValueError, match="not enrolled"):
        cli_main(["--config", str(cfg_path), "run-once", "magitech-ai/nope"])

    # review-eval (fails threshold when reviewer always approves bugs -> exit 1)
    assert cli_main(["--config", str(cfg_path), "review-eval", "--fail-on-drift"]) == 1
    eval_out = json.loads(capsys.readouterr().out)
    assert eval_out["passed_thresholds"] is False

    # review-eval without --fail-on-drift returns 0
    assert cli_main(["--config", str(cfg_path), "review-eval"]) == 0
    capsys.readouterr()


def test_cli_run_once_continues_past_api_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Issue #14: one PR's GitHub API failure must not abort the pass."""
    pem = _write_pem(tmp_path / "app.pem")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")

    cfg_path = tmp_path / "factory.toml"
    cfg_path.write_text(
        f"""
enabled = true
github_app_id = 123
github_app_installation_id = 456
github_app_private_key_path = "{pem}"
state_db_path = "{tmp_path / "s2.db"}"
audit_log_path = "{tmp_path / "a2.jsonl"}"
holdouts_dir = "{tmp_path / "holdouts2"}"
[[repos]]
slug = "magitech-ai/goapauto"
local_path = "{tmp_path}"
shadow_mode = true
auto_merge_enabled = false
ci_required_checks = ["Test & Lint"]
""".strip(),
        encoding="utf-8",
    )

    def transport_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "access_tokens" in url:
            return httpx.Response(
                201,
                json={"token": "ghs_ok", "expires_at": "2099-01-01T00:00:00Z"},
            )
        if url.endswith("/pulls?state=open&per_page=50"):
            return httpx.Response(
                200,
                json=[
                    {
                        "number": number,
                        "title": "Fix",
                        "body": "Body",
                        "head": {
                            "ref": "b",
                            "sha": f"sha{number}",
                            "repo": {"full_name": "magitech-ai/goapauto"},
                        },
                        "base": {"ref": "main"},
                        "labels": [],
                        "draft": False,
                    }
                    for number in (7, 8)
                ],
            )
        if "/files" in url:
            return httpx.Response(200, json=[{"filename": "src/a.py"}])
        if url.endswith("/pulls/7") or url.endswith("/pulls/8"):
            return httpx.Response(200, text="diff --git a/src/a.py b/src/a.py\n+1\n")
        if url.endswith("/check-runs"):
            return httpx.Response(
                200,
                json={"check_runs": [{"name": "Test & Lint", "conclusion": "success"}]},
            )
        if url.endswith("/status"):
            return httpx.Response(200, json={"statuses": []})
        if "/statuses/" in url:
            return httpx.Response(500, json={"message": "boom"})
        return httpx.Response(404)

    orig_async_client = httpx.AsyncClient

    class _MockAsyncClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self._inner = orig_async_client(
                transport=httpx.MockTransport(transport_handler)
            )

        async def __aenter__(self) -> httpx.AsyncClient:
            return await self._inner.__aenter__()

        async def __aexit__(self, *args: Any) -> None:
            await self._inner.__aexit__(*args)

    monkeypatch.setattr(httpx, "AsyncClient", _MockAsyncClient)

    assert (
        cli_main(["--config", str(cfg_path), "run-once", "magitech-ai/goapauto"]) == 0
    )
    out = json.loads(capsys.readouterr().out)
    assert [(a["pr"], a["action"]) for a in out] == [
        (7, "api_error"),
        (8, "api_error"),
    ]
    events = [
        json.loads(line)["event"]
        for line in (tmp_path / "a2.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert events.count("reconcile.pr_error") == 2


def test_cli_daemon_cycles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Daemon subcommand with disabled + paused + active repo across 2 cycles."""
    pem = _write_pem(tmp_path / "app.pem")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")

    cfg_daemon = tmp_path / "daemon.toml"
    cfg_daemon.write_text(
        f"""
enabled = true
poll_interval_seconds = 5
github_app_id = 123
github_app_installation_id = 456
github_app_private_key_path = "{pem}"
state_db_path = "{tmp_path / "sd.db"}"
audit_log_path = "{tmp_path / "ad.jsonl"}"
holdouts_dir = "{tmp_path / "holdouts"}"
[[repos]]
slug = "magitech-ai/disabled_repo"
enabled = false
[[repos]]
slug = "magitech-ai/paused_repo"
enabled = true
[[repos]]
slug = "magitech-ai/goapauto"
local_path = "{tmp_path}"
enabled = true
shadow_mode = true
auto_merge_enabled = false
ci_required_checks = ["Test & Lint"]
""".strip(),
        encoding="utf-8",
    )

    def daemon_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "access_tokens" in url:
            return httpx.Response(
                201,
                json={"token": "ghs_ok", "expires_at": "2099-01-01T00:00:00Z"},
            )
        if url.endswith("/pulls?state=open&per_page=50"):
            return httpx.Response(
                200,
                json=[
                    {
                        "number": 7,
                        "title": "Fix",
                        "body": "Body",
                        "head": {
                            "ref": "b",
                            "sha": "abc12345",
                            "repo": {"full_name": "magitech-ai/goapauto"},
                        },
                        "base": {"ref": "main"},
                        "labels": [],
                        "draft": False,
                    }
                ],
            )
        if url.endswith("/check-runs"):
            return httpx.Response(
                200,
                json={"check_runs": [{"name": "Test & Lint", "conclusion": "success"}]},
            )
        if url.endswith("/status"):
            return httpx.Response(200, json={"statuses": []})
        if "/files" in url:
            return httpx.Response(200, json=[{"filename": "src/a.py"}])
        if url.endswith("/pulls/7"):
            return httpx.Response(200, text="diff --git a/src/a.py b/src/a.py\n+1\n")
        if "/statuses/" in url:
            return httpx.Response(201, json={"state": "success"})
        if url.endswith("/comments"):
            return httpx.Response(201, json={"id": 1})
        if "chat/completions" in url:
            verdict = json.dumps(
                {"verdict": "APPROVE", "summary": "clean", "findings": []}
            )
            return httpx.Response(
                200, json={"choices": [{"message": {"content": verdict}}]}
            )
        return httpx.Response(404)

    orig_async_client = httpx.AsyncClient

    class _MockAsyncClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self._inner = orig_async_client(
                transport=httpx.MockTransport(daemon_handler)
            )

        async def __aenter__(self) -> httpx.AsyncClient:
            return await self._inner.__aenter__()

        async def __aexit__(self, *args: Any) -> None:
            await self._inner.__aexit__(*args)

    monkeypatch.setattr(httpx, "AsyncClient", _MockAsyncClient)

    assert (
        cli_main(["--config", str(cfg_daemon), "pause", "magitech-ai/paused_repo"]) == 0
    )
    capsys.readouterr()

    async def no_sleep(_: Any) -> None:
        return None

    monkeypatch.setattr("asyncio.sleep", no_sleep)
    assert cli_main(["--config", str(cfg_daemon), "daemon", "--max-cycles", "2"]) == 0
    daemon_out = json.loads(capsys.readouterr().out)
    assert daemon_out["cycles_completed"] == 2


def test_parse_verdict_prose_and_file_contexts(tmp_path: Path) -> None:
    from home_swe_home.workers.verifier import (
        build_review_prompt,
        load_changed_file_contexts,
        parse_verdict,
    )

    # Leading prose with braces + malformed brace + valid verdict JSON
    raw = (
        'Checked `{not json}` and `{"a": 1}`.\n'
        '{"verdict": "APPROVE", "summary": "good", "findings": []}'
    )
    verdict = parse_verdict(raw)
    assert verdict.approved is True

    # No verdict key in any JSON object -> ValueError
    with pytest.raises(ValueError, match="no JSON"):
        parse_verdict('{"other": 1}')

    # Malformed JSON object only -> ValueError
    with pytest.raises(ValueError, match="no JSON"):
        parse_verdict("{bad")

    # load_changed_file_contexts: valid, missing, traversal, binary, truncation
    (tmp_path / "a.py").write_text("print('hi')\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("x" * 50, encoding="utf-8")
    (tmp_path / "bin.dat").write_bytes(b"\xff\xfe\x00")
    ctxs = load_changed_file_contexts(
        tmp_path,
        ["../escape.py", "missing.py", "bin.dat", "a.py", "b.py", "a.py"],
        max_total_chars=25,
    )
    assert ctxs[0][0] == "a.py"
    assert ctxs[1][0] == "b.py"
    assert ctxs[1][1].endswith("...[truncated]")
    assert len(ctxs) == 2

    prompt = build_review_prompt(spec="s", standards=[], diff="d", file_contexts=ctxs)
    assert "Full modified file context" in prompt
    assert "### a.py" in prompt
