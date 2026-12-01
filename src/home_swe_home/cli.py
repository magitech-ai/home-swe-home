"""Command-line interface (``hsh``) for managing the dark software factory."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from home_swe_home.audit import AuditLog
from home_swe_home.config import FactoryConfig, load_factory_config
from home_swe_home.gate import KillSwitch
from home_swe_home.state import StateStore

DEFAULT_CONFIG_PATH = Path.home() / ".agents" / "home-swe-home" / "factory.toml"


def _load_or_default_config(path: Path) -> FactoryConfig:
    if path.is_file():
        return load_factory_config(path)
    return FactoryConfig()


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

        events = audit.read_recent(limit=args.limit)
        for event in events:
            print(event.to_json_line())
        return 0
    finally:
        state.close()
