"""Autonomous Scout worker: triage, maintenance queuing, capped feature proposals."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from home_swe_home.audit import AuditLog
from home_swe_home.config import RepoConfig
from home_swe_home.github import GitHubClient, IssueInfo

ProposalKind = Literal["maintenance", "feature"]


@dataclass(frozen=True)
class ScoutCandidate:
    """A unit of work identified by the Scout worker."""

    kind: ProposalKind
    title: str
    body: str
    existing_issue_number: int | None = None


@dataclass(frozen=True)
class ScoutReport:
    """Summary of actions taken during one Scout pass."""

    queued_issues: list[int]
    proposed_issues: list[int]
    skipped_cap: int
    skipped_duplicate: int


def _normalize_title(title: str) -> str:
    return " ".join(title.lower().split())


async def apply_scout_candidates(
    *,
    repo_cfg: RepoConfig,
    github: GitHubClient,
    audit: AuditLog,
    candidates: list[ScoutCandidate],
) -> ScoutReport:
    """Apply Scout findings under canonical 5-label triage and proposal caps.

    - ``maintenance`` candidates (bugs, CI/dep/test/doc drift) are queued
      directly with ``ready-for-agent``.
    - ``feature`` candidates (net-new features/API additions) are filed with
      ``ready-for-human`` strictly capped at ``repo_cfg.max_open_proposals``.
    """
    existing = await github.list_issues(repo_cfg.slug)
    existing_titles = {_normalize_title(issue.title) for issue in existing}
    open_proposals = sum(1 for issue in existing if "ready-for-human" in issue.labels)

    queued: list[int] = []
    proposed: list[int] = []
    skipped_cap = 0
    skipped_dup = 0

    for candidate in candidates:
        if candidate.existing_issue_number is not None:
            target_label = (
                "ready-for-agent"
                if candidate.kind == "maintenance"
                else "ready-for-human"
            )
            await github.set_issue_labels(
                repo_cfg.slug,
                candidate.existing_issue_number,
                labels=[target_label],
            )
            if target_label == "ready-for-agent":
                queued.append(candidate.existing_issue_number)
                audit.append(
                    event="scout.issue_queued",
                    repo=repo_cfg.slug,
                    payload={"issue": candidate.existing_issue_number},
                )
            else:
                proposed.append(candidate.existing_issue_number)
                audit.append(
                    event="scout.issue_escalated",
                    repo=repo_cfg.slug,
                    payload={"issue": candidate.existing_issue_number},
                )
            continue

        norm = _normalize_title(candidate.title)
        if norm in existing_titles:
            skipped_dup += 1
            continue

        if candidate.kind == "feature":
            if open_proposals >= repo_cfg.max_open_proposals:
                skipped_cap += 1
                continue
            created: IssueInfo = await github.create_issue(
                repo_cfg.slug,
                title=candidate.title,
                body=candidate.body,
                labels=["ready-for-human"],
            )
            open_proposals += 1
            existing_titles.add(norm)
            proposed.append(created.number)
            audit.append(
                event="scout.proposal_created",
                repo=repo_cfg.slug,
                payload={"issue": created.number, "title": created.title},
            )
        else:
            created = await github.create_issue(
                repo_cfg.slug,
                title=candidate.title,
                body=candidate.body,
                labels=["ready-for-agent"],
            )
            existing_titles.add(norm)
            queued.append(created.number)
            audit.append(
                event="scout.issue_queued",
                repo=repo_cfg.slug,
                payload={"issue": created.number, "title": created.title},
            )

    return ScoutReport(
        queued_issues=queued,
        proposed_issues=proposed,
        skipped_cap=skipped_cap,
        skipped_duplicate=skipped_dup,
    )
