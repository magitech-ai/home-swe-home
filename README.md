<p align="center">
  <picture>
    <source
      media="(prefers-color-scheme: dark)"
      srcset="https://raw.githubusercontent.com/magitech-ai/.github/main/brand/collateral/readme-banner-dark.svg"
    />
    <source
      media="(prefers-color-scheme: light)"
      srcset="https://raw.githubusercontent.com/magitech-ai/.github/main/brand/collateral/readme-banner-light.svg"
    />
    <img
      alt="Magitech"
      src="https://raw.githubusercontent.com/magitech-ai/.github/main/brand/collateral/readme-banner-light.svg"
      width="100%"
    />
  </picture>
</p>

# home-swe-home

Lights-out dark software factory daemon and worker runtime for `magitech-ai`, built on [`magitech-harness`](https://github.com/magitech-ai/magitech-harness) and [`mth-components`](https://github.com/magitech-ai/mth-components).

## Architecture

- **Polling-first host daemon (`hsh daemon`)**: Polls enrolled `magitech-ai` repositories every 60s using a dedicated private GitHub App (`magitech-factory[bot]`) with 1-hour installation tokens.
- **SQLite WAL state + append-only JSONL audit trail**: Enforces at most 1 active worker per repo, provider 429 cooldowns, pause/resume state, and immutable audit logs.
- **Containerized worker isolation**: Runs `magitech-harness` implementer turns inside isolated git worktrees + Docker/Podman containers with zero GitHub credentials and no visibility into host-side holdout tests.
- **3-Gate Automated Merge Bar**:
  1. Repo CI green (ruff, mypy strict, pytest, 100% branch coverage).
  2. Host-side Holdout / Acceptance Suite (`home-swe-home/holdout`), unseen by the implementer.
  3. Independent Adversarial Reviewer (`home-swe-home/review`) on a distinct model family with mechanical evidence & OKF citation verification.
- **Autonomous intake with human product direction**: Scout auto-queues bugs, test gaps, and maintenance (`ready-for-agent`), and files net-new features as `ready-for-human` (capped at 3 open proposals per repo).

## Quick Start

```bash
uv sync --extra dev
uv run hsh status
uv run hsh run-once magitech-ai/goapauto
uv run hsh daemon
```
