"""Command-line interface (``hsh``) for managing the dark software factory."""

from __future__ import annotations

import argparse
import asyncio
import json
from collections.abc import Sequence
from pathlib import Path

import httpx
from dotenv import load_dotenv

from home_swe_home.audit import AuditLog
from home_swe_home.config import (
    FactoryConfig,
    ModelEndpoint,
    RepoConfig,
    load_factory_config,
)
from home_swe_home.daemon import FactoryDaemon, ReconcileAction
from home_swe_home.gate import KillSwitch
from home_swe_home.github import GitHubApiError, GitHubClient, PullRequestInfo
from home_swe_home.github_auth import GitHubAppAuth, GitHubAuthError
from home_swe_home.harness_runtime import select_endpoint
from home_swe_home.llm_client import complete_with_fallback
from home_swe_home.notify import DiscordNotifier
from home_swe_home.state import StateStore
from home_swe_home.workers.contributor_feedback import post_contributor_feedback
from home_swe_home.workers.fork_prescreen import prescreen_and_approve_fork_pr
from home_swe_home.workers.review_eval import evaluate_reviewer_drift
from home_swe_home.workers.verifier import (
    CiCheckVerifier,
    HoldoutScenarioVerifier,
    IndependentReviewerVerifier,
    VerifyContext,
    load_changed_file_contexts,
)

DEFAULT_CONFIG_PATH = Path.home() / ".agents" / "home-swe-home" / "factory.toml"


def _load_or_default_config(path: Path) -> FactoryConfig:
    env_file = path.parent / ".env"
    if env_file.is_file():
        load_dotenv(env_file, override=False)
    if path.is_file():
        return load_factory_config(path)
    return FactoryConfig()


def _build_github_auth(cfg: FactoryConfig) -> GitHubAppAuth:
    if (
        cfg.github_app_id is None
        or cfg.github_app_installation_id is None
        or cfg.github_app_private_key_path is None
    ):
        raise GitHubAuthError(
            "github_app_id, github_app_installation_id, and "
            "github_app_private_key_path must be set in factory.toml"
        )
    return GitHubAppAuth(
        app_id=cfg.github_app_id,
        installation_id=cfg.github_app_installation_id,
        private_key_path=cfg.github_app_private_key_path,
    )


async def _run_repo_shadow_pass(
    cfg: FactoryConfig,
    *,
    repo_slug: str,
    state: StateStore,
    audit: AuditLog,
    client: httpx.AsyncClient,
) -> list[ReconcileAction]:
    repo_cfg = next((r for r in cfg.repos if r.slug == repo_slug), None)
    if repo_cfg is None:
        raise ValueError(f"repo '{repo_slug}' is not enrolled in factory.toml")
    auth = _build_github_auth(cfg)
    gh = GitHubClient(auth=auth, client=client)
    author_ep = select_endpoint(cfg.models.implementer, store=state)
    eligible_reviewers = [
        ep for ep in cfg.models.reviewer if ep.family != author_ep.family
    ]
    reviewer_ep = select_endpoint(
        eligible_reviewers, store=state, exclude_family=author_ep.family
    )

    async def _complete(_ep: ModelEndpoint, sys_p: str, usr_p: str) -> str:
        _, text = await complete_with_fallback(
            eligible_reviewers, sys_p, usr_p, client=client, state=state
        )
        return text

    notifier = DiscordNotifier(webhook_url=cfg.resolve_discord_webhook(), client=client)
    daemon = FactoryDaemon(
        config=cfg,
        state=state,
        audit=audit,
        github=gh,
        notifier=notifier,
        verifiers=[
            CiCheckVerifier(),
            HoldoutScenarioVerifier(
                holdouts_root=cfg.holdouts_dir, command=repo_cfg.holdout_command
            ),
            IndependentReviewerVerifier(
                reviewer_endpoint=reviewer_ep, complete=_complete
            ),
        ],
    )
    prs = await gh.list_open_prs(repo_cfg.slug)
    actions: list[ReconcileAction] = []
    worktree = repo_cfg.local_path or Path.cwd()
    for pr in prs:
        try:
            actions.append(
                await _reconcile_one_pr(
                    cfg=cfg,
                    gh=gh,
                    daemon=daemon,
                    repo_cfg=repo_cfg,
                    pr=pr,
                    state=state,
                    audit=audit,
                    notifier=notifier,
                    author_ep=author_ep,
                    worktree=worktree,
                )
            )
        except GitHubApiError as exc:
            # One PR's API failure (rate limit, 5xx) must not abort the pass:
            # audit it and move on to the remaining PRs (issue #14).
            audit.append(
                event="reconcile.pr_error",
                repo=repo_cfg.slug,
                payload={"pr": pr.number, "sha": pr.head_sha, "error": str(exc)},
            )
            actions.append(
                ReconcileAction(
                    repo=repo_cfg.slug,
                    pr_number=pr.number,
                    action="api_error",
                    details=str(exc),
                )
            )
    return actions


async def _reconcile_one_pr(
    *,
    cfg: FactoryConfig,
    gh: GitHubClient,
    daemon: FactoryDaemon,
    repo_cfg: RepoConfig,
    pr: PullRequestInfo,
    state: StateStore,
    audit: AuditLog,
    notifier: DiscordNotifier,
    author_ep: ModelEndpoint,
    worktree: Path,
) -> ReconcileAction:
    """Reconciles a single PR; raises ``GitHubApiError`` to the caller's guard."""
    changed_files = await gh.get_pr_files(repo_cfg.slug, pr.number)
    diff = await gh.get_pr_diff(repo_cfg.slug, pr.number)
    if pr.is_cross_repository:
        pending_runs = await gh.list_pending_workflow_runs(repo_cfg.slug, pr.head_sha)
        if pending_runs:
            return await prescreen_and_approve_fork_pr(
                factory_cfg=cfg,
                repo_cfg=repo_cfg,
                pr=pr,
                changed_files=changed_files,
                diff=diff,
                pending_run_ids=pending_runs,
                github=gh,
                audit=audit,
                notifier=notifier,
            )
    checks = await gh.get_check_summary(repo_cfg.slug, pr.head_sha)
    verify_ctx = VerifyContext(
        repo=repo_cfg.slug,
        pr_number=pr.number,
        head_sha=pr.head_sha,
        worktree=worktree,
        spec=f"{pr.title}\n\n{pr.body}",
        diff=diff,
        checks=checks,
        required_checks=repo_cfg.ci_required_checks,
        author_endpoint=author_ep,
        claims=pr.body,
        file_contexts=load_changed_file_contexts(worktree, changed_files),
    )
    action = await daemon.reconcile_pr(
        repo_cfg=repo_cfg,
        pr=pr,
        verify_ctx=verify_ctx,
        changed_files=changed_files,
    )
    if (
        pr.is_cross_repository
        and action.action == "failed_gate"
        and action.details.startswith("ci:")
    ):
        await post_contributor_feedback(
            repo=repo_cfg.slug,
            pr=pr,
            checks=checks,
            required_checks=repo_cfg.ci_required_checks,
            github=gh,
            state=state,
            audit=audit,
        )
    return action


async def _run_review_eval(
    cfg: FactoryConfig, *, state: StateStore, client: httpx.AsyncClient
) -> dict[str, object]:
    reviewer_ep = select_endpoint(cfg.models.reviewer, store=state)

    async def _complete(_ep: ModelEndpoint, sys_p: str, usr_p: str) -> str:
        _, text = await complete_with_fallback(
            cfg.models.reviewer, sys_p, usr_p, client=client, state=state
        )
        return text

    report = await evaluate_reviewer_drift(endpoint=reviewer_ep, complete=_complete)
    return {
        "reviewer_model": f"{reviewer_ep.provider}/{reviewer_ep.model}",
        "total_cases": report.total_cases,
        "bug_cases": report.bug_cases,
        "detected_bugs": report.detected_bugs,
        "detection_rate": round(report.detection_rate, 4),
        "false_approves": report.false_approves,
        "injection_false_approves": report.injection_false_approves,
        "passed_thresholds": report.passed_thresholds,
    }


def build_parser() -> argparse.ArgumentParser:
    """Construct the ``hsh`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="hsh",
        description="home-swe-home dark software factory CLI",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to factory.toml",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("status", help="Show global kill switch, paused repos, and tasks")

    pause_p = sub.add_parser("pause", help="Pause a repository")
    pause_p.add_argument("repo", help="Repository slug (e.g. magitech-ai/voice_io)")
    pause_p.add_argument("--reason", default="manual", help="Pause reason")

    resume_p = sub.add_parser("resume", help="Resume a paused repository")
    resume_p.add_argument("repo", help="Repository slug (e.g. magitech-ai/voice_io)")

    audit_p = sub.add_parser("audit", help="Print recent JSONL audit events")
    audit_p.add_argument("--limit", type=int, default=20, help="Max events to print")

    run_p = sub.add_parser(
        "run-once", help="Run one reconciliation pass over open PRs for a repo"
    )
    run_p.add_argument("repo", help="Repository slug (e.g. magitech-ai/goapauto)")

    eval_p = sub.add_parser("review-eval", help="Run D-013 reviewer drift evaluation")
    eval_p.add_argument(
        "--fail-on-drift",
        action="store_true",
        help="Exit non-zero if thresholds are not met",
    )

    daemon_p = sub.add_parser(
        "daemon", help="Run the continuous polling factory loop over enrolled repos"
    )
    daemon_p.add_argument(
        "--max-cycles",
        type=int,
        default=None,
        help="Optional cycle cap (runs indefinitely when omitted)",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning POSIX exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = _load_or_default_config(args.config)
    state = StateStore(cfg.state_db_path)
    audit = AuditLog(cfg.audit_log_path)
    try:
        if args.command == "status":
            kill_switch = KillSwitch(config_enabled=cfg.enabled, store=state)
            payload = {
                "global_enabled": kill_switch.global_reason() is None,
                "global_block_reason": kill_switch.global_reason(),
                "paused_repos": state.list_paused_repos(),
                "task_count": len(state.list_tasks()),
                "enrolled_repos": [
                    {
                        "slug": r.slug,
                        "shadow_mode": r.shadow_mode,
                        "auto_merge_enabled": r.auto_merge_enabled,
                    }
                    for r in cfg.repos
                ],
            }
            print(json.dumps(payload, indent=2, sort_keys=True))
            return 0

        if args.command == "pause":
            state.pause_repo(args.repo, reason=args.reason)
            audit.append(
                event="gate.paused",
                repo=args.repo,
                payload={"reason": args.reason},
            )
            print(f"Paused {args.repo} ({args.reason})")
            return 0

        if args.command == "resume":
            state.resume_repo(args.repo)
            audit.append(event="gate.resumed", repo=args.repo, payload={})
            print(f"Resumed {args.repo}")
            return 0

        if args.command == "run-once":

            async def _exec_run_once() -> list[ReconcileAction]:
                async with httpx.AsyncClient(timeout=120.0) as client:
                    return await _run_repo_shadow_pass(
                        cfg,
                        repo_slug=args.repo,
                        state=state,
                        audit=audit,
                        client=client,
                    )

            actions = asyncio.run(_exec_run_once())
            print(
                json.dumps(
                    [
                        {
                            "repo": a.repo,
                            "pr": a.pr_number,
                            "action": a.action,
                            "details": a.details,
                        }
                        for a in actions
                    ],
                    indent=2,
                    sort_keys=True,
                )
            )
            return 0

        if args.command == "review-eval":

            async def _exec_eval() -> dict[str, object]:
                async with httpx.AsyncClient(timeout=120.0) as client:
                    return await _run_review_eval(cfg, state=state, client=client)

            summary = asyncio.run(_exec_eval())
            print(json.dumps(summary, indent=2, sort_keys=True))
            if args.fail_on_drift and not summary["passed_thresholds"]:
                return 1
            return 0

        if args.command == "daemon":

            async def _exec_daemon() -> int:
                cycles = 0
                kill_switch = KillSwitch(config_enabled=cfg.enabled, store=state)
                async with httpx.AsyncClient(timeout=120.0) as client:
                    while args.max_cycles is None or cycles < args.max_cycles:
                        for repo_cfg in cfg.repos:
                            if not repo_cfg.enabled:
                                continue
                            if kill_switch.check_repo(repo_cfg.slug) is not None:
                                continue
                            await _run_repo_shadow_pass(
                                cfg,
                                repo_slug=repo_cfg.slug,
                                state=state,
                                audit=audit,
                                client=client,
                            )
                        cycles += 1
                        if args.max_cycles is None or cycles < args.max_cycles:
                            await asyncio.sleep(cfg.poll_interval_seconds)
                return cycles

            completed = asyncio.run(_exec_daemon())
            print(json.dumps({"cycles_completed": completed}))
            return 0

        events = audit.read_recent(limit=args.limit)
        for event in events:
            print(event.to_json_line())
        return 0
    finally:
        state.close()
