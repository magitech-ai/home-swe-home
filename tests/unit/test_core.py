"""Unit tests for config, kill switch gate, SQLite state store, audit log, notifier."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import httpx
import pytest

from home_swe_home.audit import AuditLog
from home_swe_home.config import (
    FactoryConfig,
    ModelEndpoint,
    RepoConfig,
    find_protected_violations,
    load_factory_config,
    load_repo_config,
)
from home_swe_home.gate import KILL_SWITCH_ENV, FactoryPausedError, KillSwitch
from home_swe_home.notify import DiscordNotifier
from home_swe_home.state import StateStore


def test_config_loaders_and_model_family(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    factory_toml = tmp_path / "factory.toml"
    factory_toml.write_text(
        """
enabled = true
poll_interval_seconds = 30
[[repos]]
slug = "magitech-ai/goapauto"
shadow_mode = true
auto_merge_enabled = false
""".strip(),
        encoding="utf-8",
    )
    cfg = load_factory_config(factory_toml)
    assert cfg.poll_interval_seconds == 30
    assert len(cfg.repos) == 1
    assert cfg.repos[0].slug == "magitech-ai/goapauto"

    repo_toml = tmp_path / "repo.toml"
    repo_toml.write_text('slug = "magitech-ai/voice_io"\n', encoding="utf-8")
    repo_cfg = load_repo_config(repo_toml)
    assert repo_cfg.slug == "magitech-ai/voice_io"
    assert repo_cfg.shadow_mode is True

    monkeypatch.delenv(cfg.discord_webhook_env, raising=False)
    assert cfg.resolve_discord_webhook() is None
    monkeypatch.setenv(cfg.discord_webhook_env, " https://discord.example/hook ")
    assert cfg.resolve_discord_webhook() == "https://discord.example/hook"

    ep = ModelEndpoint(provider="openrouter", model="google/gemma-3-27b-it:free")
    assert ep.family == "gemma"
    assert FactoryConfig().models.scout[0].provider == "kilo"


def test_find_protected_violations() -> None:
    diff = "\n".join(
        [
            "diff --git a/.github/workflows/ci.yml b/.github/workflows/ci.yml",
            "+name: hack",
            "diff --git a/pyproject.toml b/pyproject.toml",
            '-version = "0.1.0"',
            '+version = "0.2.0"',
            "-fail_under = 100",
            "+fail_under = 80",
            "diff --git a/src/app.py b/src/app.py",
            "+x = 1",
        ]
    )
    violations = find_protected_violations(
        changed_files=[".github/workflows/ci.yml", "pyproject.toml", "src/app.py"],
        diff=diff,
        protected_paths=[".github/workflows/**", "pyproject.toml#version"],
    )
    assert any("workflows" in v for v in violations)
    assert any("version bump" in v for v in violations)
    assert any("coverage gate" in v for v in violations)

    safe = find_protected_violations(
        changed_files=["pyproject.toml", "src/app.py"],
        diff="diff --git a/pyproject.toml b/pyproject.toml\n+# comment\n",
        protected_paths=[".github/workflows/**", "pyproject.toml#version"],
    )
    assert safe == []

    # Rule pyproject.toml#version does not trigger on other files
    other = find_protected_violations(
        changed_files=["src/app.py"],
        diff="diff --git a/src/app.py b/src/app.py\n+version = '1.0'\n",
        protected_paths=["pyproject.toml#version"],
    )
    assert other == []


def test_state_store_and_kill_switch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = StateStore(tmp_path / "state.db")
    try:
        assert store.get_task("magitech-ai/goapauto", 1) is None
        t1 = store.upsert_task(
            repo="magitech-ai/goapauto",
            issue_number=1,
            state="queued",
            now=100.0,
        )
        assert t1.pr_number is None
        assert t1.branch_name is None
        assert t1.worker_model is None
        assert t1.last_error is None

        t2 = store.upsert_task(
            repo="magitech-ai/goapauto",
            issue_number=1,
            state="implementing",
            pr_number=42,
            attempt=1,
            review_cycle=1,
            branch_name="hsh/issue-1",
            worker_model="kilo/kilo-auto/free",
            last_error="none",
            now=200.0,
        )
        assert t2.pr_number == 42
        assert t2.branch_name == "hsh/issue-1"
        assert t2.worker_model == "kilo/kilo-auto/free"
        assert t2.last_error == "none"

        assert len(store.list_tasks()) == 1
        assert len(store.list_tasks(repo="magitech-ai/goapauto")) == 1
        assert store.list_tasks(repo="magitech-ai/voice_io") == []

        # Leases
        assert store.acquire_lease("magitech-ai/goapauto", "w1", ttl_seconds=60, now=10)
        assert not store.acquire_lease(
            "magitech-ai/goapauto", "w2", ttl_seconds=60, now=20
        )
        assert store.acquire_lease("magitech-ai/goapauto", "w1", ttl_seconds=60, now=20)
        assert store.acquire_lease(
            "magitech-ai/goapauto", "w2", ttl_seconds=60, now=100
        )
        store.release_lease("magitech-ai/goapauto", "w2")

        # Cooldowns & scout runs
        assert not store.is_provider_in_cooldown("openrouter", now=10)
        store.set_provider_cooldown(
            "openrouter", cooldown_seconds=30, reason="429", now=10
        )
        assert store.is_provider_in_cooldown("openrouter", now=20)
        assert not store.is_provider_in_cooldown("openrouter", now=50)

        assert store.should_run_scout(
            "magitech-ai/goapauto", cooldown_seconds=60, now=10
        )
        store.record_scout_run("magitech-ai/goapauto", now=10)
        assert not store.should_run_scout(
            "magitech-ai/goapauto", cooldown_seconds=60, now=30
        )
        assert store.should_run_scout(
            "magitech-ai/goapauto", cooldown_seconds=60, now=70
        )

        # Kill switch
        monkeypatch.delenv(KILL_SWITCH_ENV, raising=False)
        ks_disabled = KillSwitch(config_enabled=False, store=store)
        with pytest.raises(FactoryPausedError, match="factory.toml"):
            ks_disabled.assert_allowed("magitech-ai/goapauto")

        ks = KillSwitch(config_enabled=True, store=store)
        ks.assert_allowed("magitech-ai/goapauto")

        monkeypatch.setenv(KILL_SWITCH_ENV, "false")
        with pytest.raises(FactoryPausedError, match=KILL_SWITCH_ENV):
            ks.assert_allowed("magitech-ai/goapauto")

        monkeypatch.setenv(KILL_SWITCH_ENV, "true")
        store.pause_repo("magitech-ai/goapauto", reason="maintenance", now=10)
        assert store.list_paused_repos() == {"magitech-ai/goapauto": "maintenance"}
        with pytest.raises(FactoryPausedError, match="paused"):
            ks.assert_allowed("magitech-ai/goapauto")

        store.resume_repo("magitech-ai/goapauto")
        ks.assert_allowed("magitech-ai/goapauto")
    finally:
        store.close()


def test_audit_log_append_and_read(tmp_path: Path) -> None:
    log_path = tmp_path / "logs" / "audit.jsonl"
    audit = AuditLog(log_path)
    assert audit.path == log_path
    assert audit.read_recent() == []

    audit.append(
        event="a", repo="magitech-ai/goapauto", payload={"k": 1}, timestamp="t1"
    )
    audit.append(event="b", repo="magitech-ai/voice_io", timestamp="t2")
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write("\n")

    recent = audit.read_recent(limit=1)
    assert len(recent) == 1
    assert recent[0].event == "b"
    assert audit.read_recent(limit=0) == []


async def test_discord_notifier() -> None:
    disabled = DiscordNotifier(webhook_url=None)
    assert not disabled.enabled
    assert await disabled.send(title="t", repo="r", message="m") is False

    def ok_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(204)

    async with httpx.AsyncClient(transport=httpx.MockTransport(ok_handler)) as client:
        notifier = DiscordNotifier(
            webhook_url="https://discord.example/hook", client=client
        )
        assert notifier.enabled
        assert await notifier.send(
            title="Alert", repo="magitech-ai/goapauto", message="hi"
        )

    def err_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("offline")

    async with httpx.AsyncClient(transport=httpx.MockTransport(err_handler)) as client:
        notifier_err = DiscordNotifier(
            webhook_url="https://discord.example/hook", client=client
        )
        assert (
            await notifier_err.send(
                title="Alert", repo="magitech-ai/goapauto", message="hi"
            )
            is False
        )

    # Also cover default AsyncClient branch cleanly via monkeypatch
    orig_client = httpx.AsyncClient

    class _FakeClient:
        def __init__(self, *args: object, **kwargs: object) -> None:
            self._inner = orig_client(transport=httpx.MockTransport(ok_handler))

        async def __aenter__(self) -> httpx.AsyncClient:
            return await self._inner.__aenter__()

        async def __aexit__(self, *args: object) -> None:
            await self._inner.__aexit__(*args)

    mp = pytest.MonkeyPatch()
    mp.setattr(httpx, "AsyncClient", _FakeClient)
    try:
        standalone = DiscordNotifier(webhook_url="https://discord.example/hook")
        assert await standalone.send(title="T", repo="R", message="M") is True
    finally:
        mp.undo()


def test_repo_config_validation() -> None:
    cfg = RepoConfig(slug="magitech-ai/goapauto")
    assert cfg.max_open_proposals == 3


def test_state_store_rebuilds_legacy_verdict_comments(tmp_path: Path) -> None:
    """A legacy four-column verdict_comments cache is rebuilt, not reused."""
    db_path = tmp_path / "state.db"
    legacy = sqlite3.connect(str(db_path))
    legacy.execute(
        "CREATE TABLE verdict_comments ("
        "repo TEXT NOT NULL, pr_number INTEGER NOT NULL, head_sha TEXT NOT NULL, "
        "verdict TEXT NOT NULL, posted_at REAL NOT NULL, "
        "PRIMARY KEY (repo, pr_number, head_sha, verdict))"
    )
    legacy.execute(
        "INSERT INTO verdict_comments VALUES ('r', 1, 'sha', 'APPROVE', 0.0)"
    )
    legacy.commit()
    legacy.close()

    store = StateStore(db_path)
    try:
        # The legacy row is gone (cache rebuild), and the new key applies.
        assert not store.verdict_comment_already_posted("r", 1, "sha", "APPROVE", "m1")
        store.record_verdict_comment_posted("r", 1, "sha", "APPROVE", "m1")
        assert store.verdict_comment_already_posted("r", 1, "sha", "APPROVE", "m1")
        # A different reviewer model on the same verdict is not deduped.
        assert not store.verdict_comment_already_posted("r", 1, "sha", "APPROVE", "m2")
        store.record_verdict_comment_posted("r", 1, "sha", "APPROVE", "m2")
        assert store.verdict_comment_already_posted("r", 1, "sha", "APPROVE", "m2")
    finally:
        store.close()
