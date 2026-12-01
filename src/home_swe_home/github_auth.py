"""GitHub App authentication: RS256 JWT minting and cached installation tokens."""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path

import httpx
import jwt

GITHUB_API_BASE = "https://api.github.com"
TOKEN_REFRESH_MARGIN_SECONDS = 300.0


class GitHubAuthError(RuntimeError):
    """Raised when GitHub App credentials are missing or token exchange fails."""


class GitHubAppAuth:
    """Mints short-lived 1-hour GitHub App installation tokens on the host daemon."""

    def __init__(
        self,
        *,
        app_id: int,
        installation_id: int,
        private_key_path: Path,
        api_base: str = GITHUB_API_BASE,
    ) -> None:
        self._app_id = app_id
        self._installation_id = installation_id
        self._private_key_path = private_key_path
        self._api_base = api_base.rstrip("/")
        self._cached_token: str | None = None
        self._cached_expires_at: float = 0.0

    def create_jwt(self, *, now: float | None = None) -> str:
        """Sign a short-lived RS256 JWT identifying the GitHub App."""
        if not self._private_key_path.is_file():
            raise GitHubAuthError(
                f"GitHub App private key not found: {self._private_key_path}"
            )
        private_key = self._private_key_path.read_text(encoding="utf-8")
        ts = int(time.time() if now is None else now)
        payload = {
            "iat": ts - 60,
            "exp": ts + 540,
            "iss": str(self._app_id),
        }
        return str(jwt.encode(payload, private_key, algorithm="RS256"))

    async def get_installation_token(
        self,
        *,
        client: httpx.AsyncClient,
        now: float | None = None,
    ) -> str:
        """Return a valid installation token, refreshing before expiry."""
        ts = time.time() if now is None else now
        if (
            self._cached_token is not None
            and (self._cached_expires_at - ts) > TOKEN_REFRESH_MARGIN_SECONDS
        ):
            return self._cached_token

        app_jwt = self.create_jwt(now=ts)
        url = (
            f"{self._api_base}/app/installations/{self._installation_id}/access_tokens"
        )
        response = await client.post(
            url,
            headers={
                "Authorization": f"Bearer {app_jwt}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
        )
        if response.status_code != 201:
            raise GitHubAuthError(
                f"installation token exchange failed: HTTP {response.status_code}"
            )
        data = response.json()
        token = str(data["token"])
        expires_at = datetime.fromisoformat(
            str(data["expires_at"]).replace("Z", "+00:00")
        ).timestamp()
        self._cached_token = token
        self._cached_expires_at = expires_at
        return token
