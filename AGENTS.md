# AGENTS.md

仓库维护与 Codex 使用说明：见 [docs/Codex.md](../docs/Codex.md)

## Source of truth

When instructions conflict, follow this priority:

1. The user's latest explicit instruction
2. Current task document or GitHub issue
3. ADRs under `docs/adr/`
4. `CONTEXT.md`
5. This `AGENTS.md`
6. Older conversation history

Do not treat conversation history as the source of truth when repository documents give clearer instructions.

## Repository workflow

This repository uses a document-first workflow.

Before implementation:

- Read the current task document or GitHub issue if provided.
- Read `CONTEXT.md` for domain context.
- Read relevant ADRs under `docs/adr/`.
- Read `docs/agents/issue-tracker.md` for issue workflow.
- Read `docs/agents/triage-labels.md` for canonical labels.
- Read `docs/agents/domain.md` for domain-doc conventions.

If implementation reveals that the task, ADR, or domain docs are incomplete or wrong, do not redesign inside the execution thread. Produce a Design Change Request and stop broad implementation.

## Project rules

- Changes should make the project easier to understand and maintain.
- Prefer modifying the existing source of truth instead of creating duplicate or parallel implementations.
- New files are allowed when they are the right artifact: tests, docs, ADRs, DCRs, migrations, or genuinely new modules required by the task.
- Temporary scripts are allowed only under `tests/` and should be removed after use unless the user asks to keep them.
- The user may edit code concurrently. Before overwriting or reverting changes, inspect the diff and avoid discarding user changes.

## Environment

- Use `uv` as the package manager.
- Add Python dependencies through `pyproject.toml`.
- Run Python commands with `uv run`.
- Local development environment is macOS unless the user states otherwise.

## Issue tracker

Issues are tracked in GitHub Issues at `github.com:RosMarinas/NSP`.

See:

- `docs/agents/issue-tracker.md`
- `docs/agents/triage-labels.md`

Canonical labels:

- `needs-triage`
- `needs-info`
- `ready-for-agent`
- `ready-for-human`
- `wontfix`

## Domain docs

This repository uses a single-context documentation model:

- `CONTEXT.md` at the repo root
- ADRs under `docs/adr/`

See `docs/agents/domain.md`.