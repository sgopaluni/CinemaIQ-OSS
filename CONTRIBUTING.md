# Contributing to CinemaIQ

Thanks for your interest. CinemaIQ is a reference architecture, so most contributions land as patches to the example services or to the docs.

## Development setup

```bash
make install        # uv sync across the workspace
make docker-up      # bring up local stack (qdrant, langfuse, postgres, services)
make test           # run unit + integration tests
make lint           # ruff + mypy
```

## Workflow

1. Fork and create a feature branch off `main`.
2. Follow the [coding conventions](./CINEMAIQ_SPEC.md#6-coding-conventions): type hints, Pydantic v2, structlog, async everywhere, no hardcoded secrets.
3. Run `make lint test` before pushing.
4. Open a PR with a [Conventional Commit](https://www.conventionalcommits.org/) title (e.g. `feat(retrieval): add hybrid fusion`).
5. CI must pass (lint, type-check, tests) before review.

## Commit messages

We use Conventional Commits:

- `feat:` — user-visible feature
- `fix:` — bug fix
- `docs:` — docs-only change
- `refactor:` — code change that neither adds a feature nor fixes a bug
- `test:` — adding or fixing tests
- `chore:` — tooling, deps, infra

Scope is optional but encouraged: `feat(agents): ...`, `fix(retrieval): ...`.

## What we are looking for

- Bug fixes to the reference services.
- Additional eval datasets or judge prompts.
- Cloud-deployment recipes for non-AWS providers (Azure, GCP). PRs welcome under `docs/deployment/`.
- ADR proposals for architectural decisions; follow the [MADR template](./docs/decisions/README.md).

## What we will likely reject

- New dependencies not justified by an ADR or issue.
- Changes that break the `make docker-up` quickstart.
- PRs without tests for non-trivial logic.

## Reporting security issues

See [SECURITY.md](./SECURITY.md).
