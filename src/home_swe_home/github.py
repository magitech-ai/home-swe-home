"""Host-only async GitHub REST client for the dark software factory daemon."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Protocol

import httpx

GITHUB_API_BASE = "https://api.github.com"

CommitStatusState = Literal["error", "failure", "pending", "success"]


class TokenProvider(Protocol):
    """Supplies a valid GitHub bearer token for host API requests."""

    async def get_installation_token(self, *, client: httpx.AsyncClient) -> str: ...


@dataclass(frozen=True)
class IssueInfo:
    """Minimal representation of a GitHub issue."""

    number: int
    title: str
    body: str
    labels: tuple[str, ...]
    state: str


@dataclass(frozen=True)
class PullRequestInfo:
    """Minimal representation of a GitHub pull request."""

    number: int
    title: str
    body: str
    head_ref: str
    head_sha: str
    base_ref: str
    labels: tuple[str, ...]
    draft: bool
    is_cross_repository: bool = False


@dataclass(frozen=True)
class CheckSummary:
    """Aggregated CI check-run and commit-status state for a commit SHA."""

    check_runs: dict[str, str]
    statuses: dict[str, str]

    def all_required_green(self, required_checks: list[str]) -> bool:
        """Return True iff every required check has succeeded."""
        for name in required_checks:
            state = self.check_runs.get(name) or self.statuses.get(name)
            if state != "success":
                return False
        return True

    def any_failed(self, required_checks: list[str]) -> bool:
        """Return True if any required check has failed or errored."""
        for name in required_checks:
            state = self.check_runs.get(name) or self.statuses.get(name)
            if state in {"failure", "error", "timed_out", "cancelled"}:
                return True
        return False


class GitHubApiError(RuntimeError):
    """Raised when a GitHub REST call returns an unexpected HTTP status."""


class GitHubClient:
    """Async GitHub REST client authenticating via a host-only GitHub App."""

    def __init__(
        self,
        *,
        auth: TokenProvider,
        client: httpx.AsyncClient,
        api_base: str = GITHUB_API_BASE,
    ) -> None:
        self._auth = auth
        self._client = client
        self._api_base = api_base.rstrip("/")

    async def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        expected: tuple[int, ...] = (200,),
    ) -> Any:
        token = await self._auth.get_installation_token(client=self._client)
        response = await self._client.request(
            method,
            f"{self._api_base}{path}",
            params=params,
            json=json_body,
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
        )
        if response.status_code not in expected:
            raise GitHubApiError(
                f"GitHub {method} {path} returned HTTP {response.status_code}"
            )
        if response.status_code == 204 or not response.content:
            return None
        return response.json()

    async def list_issues(
        self, repo: str, *, label: str | None = None
    ) -> list[IssueInfo]:
        """List open issues (excluding pull requests) for ``repo``."""
        params: dict[str, Any] = {"state": "open", "per_page": 100}
        if label is not None:
            params["labels"] = label
        rows = await self._request("GET", f"/repos/{repo}/issues", params=params)
        issues: list[IssueInfo] = []
        for row in rows:
            if "pull_request" in row:
                continue
            issues.append(
                IssueInfo(
                    number=int(row["number"]),
                    title=str(row["title"]),
                    body=str(row.get("body") or ""),
                    labels=tuple(str(item["name"]) for item in row.get("labels", [])),
                    state=str(row["state"]),
                )
            )
        return issues

    async def create_issue(
        self, repo: str, *, title: str, body: str, labels: list[str]
    ) -> IssueInfo:
        """Create a new issue on ``repo``."""
        row = await self._request(
            "POST",
            f"/repos/{repo}/issues",
            json_body={"title": title, "body": body, "labels": labels},
            expected=(201,),
        )
        return IssueInfo(
            number=int(row["number"]),
            title=str(row["title"]),
            body=str(row.get("body") or ""),
            labels=tuple(str(item["name"]) for item in row.get("labels", [])),
            state=str(row["state"]),
        )

    async def set_issue_labels(
        self, repo: str, issue_number: int, *, labels: list[str]
    ) -> None:
        """Replace labels on an issue or pull request."""
        await self._request(
            "PUT",
            f"/repos/{repo}/issues/{issue_number}/labels",
            json_body={"labels": labels},
            expected=(200,),
        )

    async def post_comment(self, repo: str, issue_number: int, *, body: str) -> None:
        """Post a comment on an issue or pull request."""
        await self._request(
            "POST",
            f"/repos/{repo}/issues/{issue_number}/comments",
            json_body={"body": body},
            expected=(201,),
        )

    @staticmethod
    def _parse_pr(row: dict[str, Any], *, repo: str) -> PullRequestInfo:
        head_repo = row.get("head", {}).get("repo")
        is_cross = head_repo is None or str(head_repo.get("full_name", "")) != repo
        return PullRequestInfo(
            number=int(row["number"]),
            title=str(row["title"]),
            body=str(row.get("body") or ""),
            head_ref=str(row["head"]["ref"]),
            head_sha=str(row["head"]["sha"]),
            base_ref=str(row["base"]["ref"]),
            labels=tuple(str(item["name"]) for item in row.get("labels", [])),
            draft=bool(row.get("draft", False)),
            is_cross_repository=is_cross,
        )

    async def list_open_prs(self, repo: str) -> list[PullRequestInfo]:
        """List open pull requests on ``repo``."""
        rows = await self._request(
            "GET",
            f"/repos/{repo}/pulls",
            params={"state": "open", "per_page": 50},
        )
        return [self._parse_pr(row, repo=repo) for row in rows]

    async def create_pull_request(
        self,
        repo: str,
        *,
        title: str,
        body: str,
        head: str,
        base: str = "main",
    ) -> PullRequestInfo:
        """Open a new pull request."""
        row = await self._request(
            "POST",
            f"/repos/{repo}/pulls",
            json_body={"title": title, "body": body, "head": head, "base": base},
            expected=(201,),
        )
        return self._parse_pr(row, repo=repo)

    async def get_check_summary(self, repo: str, sha: str) -> CheckSummary:
        """Fetch check runs and commit statuses for commit ``sha``."""
        runs_data = await self._request(
            "GET", f"/repos/{repo}/commits/{sha}/check-runs"
        )
        status_data = await self._request("GET", f"/repos/{repo}/commits/{sha}/status")
        check_runs = {
            str(run["name"]): str(run.get("conclusion") or run.get("status") or "")
            for run in runs_data.get("check_runs", [])
        }
        statuses = {
            str(item["context"]): str(item["state"])
            for item in status_data.get("statuses", [])
        }
        return CheckSummary(check_runs=check_runs, statuses=statuses)

    async def post_commit_status(
        self,
        repo: str,
        sha: str,
        *,
        context: str,
        state: CommitStatusState,
        description: str,
    ) -> None:
        """Post a GitHub Commit Status Check (e.g. ``home-swe-home/review``)."""
        await self._request(
            "POST",
            f"/repos/{repo}/statuses/{sha}",
            json_body={
                "context": context,
                "state": state,
                "description": description[:140],
            },
            expected=(201,),
        )

    async def squash_merge_pr(
        self, repo: str, pr_number: int, *, commit_title: str, sha: str
    ) -> None:
        """Squash-merge a pull request pinned to ``sha``."""
        await self._request(
            "PUT",
            f"/repos/{repo}/pulls/{pr_number}/merge",
            json_body={
                "merge_method": "squash",
                "commit_title": commit_title,
                "sha": sha,
            },
            expected=(200,),
        )

    async def get_pr_files(self, repo: str, pr_number: int) -> list[str]:
        """List file paths modified by pull request ``pr_number``."""
        rows = await self._request(
            "GET",
            f"/repos/{repo}/pulls/{pr_number}/files",
            params={"per_page": 100},
        )
        return [str(row["filename"]) for row in rows]

    async def get_pr_diff(self, repo: str, pr_number: int) -> str:
        """Fetch the unified diff text for pull request ``pr_number``."""
        token = await self._auth.get_installation_token(client=self._client)
        response = await self._client.get(
            f"{self._api_base}/repos/{repo}/pulls/{pr_number}",
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github.v3.diff",
                "X-GitHub-Api-Version": "2022-11-28",
            },
        )
        if response.status_code != 200:
            raise GitHubApiError(
                f"GitHub GET /repos/{repo}/pulls/{pr_number} diff returned "
                f"HTTP {response.status_code}"
            )
        return response.text

    async def list_pending_workflow_runs(self, repo: str, head_sha: str) -> list[int]:
        """Return workflow run IDs awaiting maintainer approval for ``head_sha``."""
        data = await self._request(
            "GET",
            f"/repos/{repo}/actions/runs",
            params={"head_sha": head_sha, "status": "action_required"},
        )
        return [int(run["id"]) for run in data.get("workflow_runs", [])]

    async def approve_workflow_run(self, repo: str, run_id: int) -> None:
        """Approve a pending fork PR GitHub Actions workflow run."""
        await self._request(
            "POST",
            f"/repos/{repo}/actions/runs/{run_id}/approve",
            expected=(201,),
        )
