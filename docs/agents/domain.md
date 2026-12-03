# Domain Docs

How the engineering skills should consume this repo's domain documentation when exploring the codebase.

## Before exploring, read these

- **`CONTEXT.md`** at the repo root — the workspace vocabulary (Daemon, Scout, Implementer, Holdout Suite, Independent Reviewer, Shadow Mode, Kill Switch).
- **`GLOSSARY.md`** at the repo root — if it exists, the canonical vocabulary. (Not present yet; the `/domain-modeling` skill creates it lazily when terms or decisions actually get resolved.)
- **`docs/adr/`** — one file per decision, `00NN-<slug>.md`. Read ADRs that touch the area you're about to work in. (Not present yet; created on first decision record.)

If any of these files don't exist, **proceed silently**. Don't flag their absence; don't suggest creating them upfront. The `/domain-modeling` skill (reached via `/grill-with-docs` and `/improve-codebase-architecture`) creates them lazily when terms or decisions actually get resolved.

## File structure

Single-context repo (most repos):

```
/
├── CONTEXT.md              ← domain vocabulary (present)
├── GLOSSARY.md             ← canonical terms (created lazily)
├── docs/
│   ├── adr/                ← one file per decision (created on first ADR)
│   └── agents/             ← this directory: per-repo agent configuration
└── src/
```

## Use the glossary's vocabulary

When your output names a domain concept (in an issue title, a refactor proposal, a hypothesis, a test name), use the term as defined in `CONTEXT.md` / `GLOSSARY.md`. Don't drift to synonyms the glossary explicitly avoids.

If the concept you need isn't in the glossary yet, that's a signal: either you're inventing language the project doesn't use (reconsider) or there's a real gap (note it for `/domain-modeling`).

## Flag ADR conflicts

If your output contradicts an existing ADR, surface it explicitly rather than silently overriding:

> _Contradicts ADR-0007 (event-sourced orders), but worth reopening because…_

(Use the actual ADR numbering scheme this repo adopts when `docs/adr/` is created.)