"""Optional Discord webhook notifier for factory escalations and alerts."""

from __future__ import annotations

import httpx

MAX_DISCORD_CONTENT = 1900


class DiscordNotifier:
    """Sends bounded alert messages to a Discord webhook when configured."""

    def __init__(
        self, *, webhook_url: str | None, client: httpx.AsyncClient | None = None
    ) -> None:
        self._webhook_url = webhook_url
        self._client = client

    @property
    def enabled(self) -> bool:
        return bool(self._webhook_url)

    async def send(self, *, title: str, repo: str, message: str) -> bool:
        """Post an alert message; returns True if delivered, False if skipped/failed."""
        if not self._webhook_url:
            return False
        content = f"**[{repo}] {title}**\n{message}"[:MAX_DISCORD_CONTENT]
        try:
            if self._client is not None:
                resp = await self._client.post(
                    self._webhook_url, json={"content": content}
                )
            else:
                async with httpx.AsyncClient(timeout=10.0) as client:
                    resp = await client.post(
                        self._webhook_url, json={"content": content}
                    )
            return 200 <= resp.status_code < 300
        except httpx.HTTPError:
            return False
