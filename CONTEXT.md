# Home SWE Home — Domain Context

## Language

- **Daemon**: The always-on host polling loop that reconciles enrolled repos, manages leases, and executes host-only GitHub mutations.
- **Scout**: Read-only worker that triages issues, detects repo drift, queues maintenance (`ready-for-agent`), and proposes net-new features (`ready-for-human`, capped per repo).
- **Implementer**: Sandboxed `magitech-harness` worker running inside an isolated git worktree and Docker/Podman container with zero GitHub credentials.
- **Holdout Suite**: Host-side golden contract and spec-derived acceptance tests unseen by the Implementer, posted as `home-swe-home/holdout`.
- **Independent Reviewer**: Information-light, read-only reviewer on a distinct model family, posted as `home-swe-home/review`.
- **Shadow Mode**: Full pipeline execution that logs `merge.shadow_would_merge` and posts a shadow comment instead of merging to `main`.
- **Kill Switch**: Fail-closed global (`HSH_FACTORY_ENABLED` / `factory.toml`) and per-repo (`hsh pause`) gate checked before every mutation.
