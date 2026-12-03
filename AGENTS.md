# Agent Guidelines

## Repository Role & Invariants

- **Repository Role**: `home-swe-home` is the dark software factory daemon, worker orchestration, containerized sandbox runner, host-side holdout verifier, and independent reviewer for `magitech-ai`.
- **Harness Boundary (ADR 0022)**: `magitech-harness` owns the base bundle (`bash`, `fs`, `fs_search`, `todo`, `goals`, `subagents`, `jobs`, `sandbox`, `sessions`). `home-swe-home` MUST consume `magitech-harness` via `create_harness` and mount only optional `mth-components` extras; never duplicate base tools here.
- **Credential & Holdout Isolation**:
  - GitHub App private keys and installation tokens live strictly on the host daemon and MUST NEVER be passed into worker containers.
  - Host-side holdout test directories MUST NEVER be mounted into Implementer containers, and holdout test source code MUST NEVER be leaked into Implementer prompts.
- **Distinct-Model Review**: The Independent Reviewer MUST fail closed if its model family matches the Implementer's model family.
- **Protected Paths**: PRs modifying `.github/workflows/**`, coverage floors, or package version lines in `pyproject.toml` MUST escalate to `ready-for-human` and MUST NEVER auto-merge.
- **Quality Gate**: 100% statement + branch coverage, `mypy --strict`, and `ruff`. Never weaken the gate.

## Local Checks

```bash
uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy src
uv run pytest --cov=src/home_swe_home --cov-branch --cov-report=term-missing --cov-fail-under=100
```

## Agent skills

- **Issue tracker**: GitHub Issues via `gh` CLI. See `docs/agents/issue-tracker.md`.
- **Triage labels**: five canonical labels (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.
- **Domain docs**: `CONTEXT.md` at root, `GLOSSARY.md` (lazy), `docs/adr/` (lazy). See `docs/agents/domain.md`.
