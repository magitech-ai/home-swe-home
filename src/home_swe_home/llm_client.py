"""Async OpenAI-compatible LLM completion client with free-tier fallback."""

from __future__ import annotations

import os
from collections.abc import Sequence

import httpx

from home_swe_home.config import ModelEndpoint
from home_swe_home.harness_runtime import ModelRoutingError
from home_swe_home.state import StateStore

PROVIDER_BASE_URLS: dict[str, str] = {
    "openrouter": "https://openrouter.ai/api/v1",
    "nvidia": "https://integrate.api.nvidia.com/v1",
    "mistral": "https://api.mistral.ai/v1",
    "kilo": "https://api.kilo.ai/api/gateway",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai",
}

DEFAULT_KEY_ENVS: dict[str, str] = {
    "openrouter": "OPENROUTER_API_KEY",
    "nvidia": "NVIDIA_API_KEY",
    "mistral": "MISTRAL_API_KEY",
    "gemini": "GEMINI_API_KEY",
}


class LlmCallError(RuntimeError):
    """Raised when an LLM completion HTTP call fails."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def resolve_endpoint_url(endpoint: ModelEndpoint) -> str:
    """Resolve the chat-completions URL for ``endpoint``."""
    base = endpoint.base_url or PROVIDER_BASE_URLS.get(endpoint.provider)
    if not base:
        raise LlmCallError(f"unknown provider base_url for '{endpoint.provider}'")
    return f"{base.rstrip('/')}/chat/completions"


def resolve_endpoint_headers(endpoint: ModelEndpoint) -> dict[str, str]:
    """Build authorization headers from the endpoint's configured env var."""
    headers = {"Content-Type": "application/json"}
    env_name = endpoint.api_key_env or DEFAULT_KEY_ENVS.get(endpoint.provider)
    if env_name:
        key = os.environ.get(env_name, "").strip()
        if not key:
            raise LlmCallError(f"missing API key env var '{env_name}'")
        headers["Authorization"] = f"Bearer {key}"
    return headers


async def complete_chat(
    endpoint: ModelEndpoint,
    system_prompt: str,
    user_prompt: str,
    *,
    client: httpx.AsyncClient,
) -> str:
    """Execute one OpenAI-compatible chat completion call."""
    url = resolve_endpoint_url(endpoint)
    headers = resolve_endpoint_headers(endpoint)
    try:
        resp = await client.post(
            url,
            headers=headers,
            json={
                "model": endpoint.model,
                "temperature": 0.0,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
        )
    except httpx.HTTPError as exc:
        raise LlmCallError(
            f"{endpoint.provider}/{endpoint.model} transport error: {exc}"
        ) from exc
    if resp.status_code != 200:
        raise LlmCallError(
            f"{endpoint.provider}/{endpoint.model} returned HTTP {resp.status_code}",
            status_code=resp.status_code,
        )
    data = resp.json()
    return str(data["choices"][0]["message"]["content"])


async def complete_with_fallback(
    chain: Sequence[ModelEndpoint],
    system_prompt: str,
    user_prompt: str,
    *,
    client: httpx.AsyncClient,
    state: StateStore | None = None,
    cooldown_seconds: float = 300.0,
) -> tuple[ModelEndpoint, str]:
    """Try endpoints in order, recording 429 cooldowns into ``state``."""
    last_error: str = "empty model chain"
    for endpoint in chain:
        if state is not None and state.is_provider_in_cooldown(endpoint.provider):
            continue
        try:
            text = await complete_chat(
                endpoint, system_prompt, user_prompt, client=client
            )
            return endpoint, text
        except LlmCallError as exc:
            last_error = str(exc)
            if exc.status_code == 429 and state is not None:
                state.set_provider_cooldown(
                    endpoint.provider,
                    cooldown_seconds=cooldown_seconds,
                    reason=last_error,
                )
    raise ModelRoutingError(f"all endpoints failed: {last_error}")
