"""Programmatic magitech-harness runtime bootstrap and free-first model routing."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Literal, Protocol

from animas import Context
from magitech_harness import create_harness

from home_swe_home.config import ModelEndpoint

WorkerRole = Literal["scout", "spec_author", "implementer", "reviewer"]


class CooldownStore(Protocol):
    """Minimal contract for checking provider 429 cooldowns."""

    def is_provider_in_cooldown(self, provider: str) -> bool: ...


class ModelRoutingError(RuntimeError):
    """Raised when no model endpoint is eligible or distinctness fails."""


def select_endpoint(
    chain: Sequence[ModelEndpoint],
    *,
    store: CooldownStore | None = None,
    exclude_family: str | None = None,
) -> ModelEndpoint:
    """Pick the first available endpoint from ``chain`` respecting cooldowns."""
    for endpoint in chain:
        if store is not None and store.is_provider_in_cooldown(endpoint.provider):
            continue
        if exclude_family is not None and endpoint.family == exclude_family:
            continue
        return endpoint
    raise ModelRoutingError(
        "no eligible model endpoint available (all in cooldown or excluded)"
    )


def assert_distinct_model_families(
    author: ModelEndpoint, reviewer: ModelEndpoint
) -> None:
    """Fail closed if reviewer and implementer share the same model family."""
    if author.family == reviewer.family:
        raise ModelRoutingError(
            f"reviewer model family '{reviewer.family}' must differ from "
            f"author model family '{author.family}'"
        )


async def build_factory_context(
    *,
    storage_dir: Path,
    role: WorkerRole,
    mount_optional_components: bool = True,
) -> Context:
    """Assemble a ``magitech-harness`` context for a factory worker role.

    Base tools (``bash``, ``fs``, ``fs_search``, ``todo``, ``goals``, ``sandbox``)
    come directly from ``magitech-harness``'s ``base.yaml`` (ADR 0022). Only
    optional ``mth-components`` guards/tools are mounted here.
    """
    ctx = create_harness(storage_dir=storage_dir)
    await ctx.flush()

    if mount_optional_components:
        from mth_components.guards.redaction.component import apply as redaction_guard
        from mth_components.guards.truncation.component import apply as truncation_guard

        redaction_guard(ctx)
        truncation_guard(ctx)
        if role == "implementer":
            from mth_components.tools.verify_repo.component import (
                apply as verify_repo_tool,
            )

            verify_repo_tool(ctx)

    return ctx
