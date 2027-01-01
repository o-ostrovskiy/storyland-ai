# Claude AI Assistant Guidelines for StoryLand AI

## Testing Requirements

**IMPORTANT: Always run tests when finishing a task.**

1. Run `make test` (unit tests) and `make test-integration` (integration tests)
2. Fix any failures before considering the task complete
3. Report test results (passed/failed counts) to the user
4. Never skip or ignore failing tests — fix syntax errors first (they block all tests)

Other commands: `make test-all` (both), `make test-cov` (with coverage).

CI runs `make test-ci` (unit tests + the coverage ratchet, `fail_under` in `pyproject.toml`). Use bare `--cov`, never `--cov=.`.

## Dependencies (hash-locked — read before bumping anything)

Dependencies are **reproducible and hash-pinned**. `pyproject.toml` `[project.dependencies]` holds the floors/caps (source of truth); the generated locks are `requirements.lock` (prod — the Docker image installs it with `--require-hashes`) and `requirements-dev.lock` (prod + dev, CI installs it).

- **To add/bump a dependency:** edit `pyproject.toml` → `make lock` (needs `pip install uv==0.11.29`) → commit `pyproject.toml` **and** both `*.lock` files in the **same PR**. CI's "Verify lockfiles are up to date" step fails if you skip the relock.
- **`google-adk` stays `<3`** (reproducible 2.x line, currently `google-adk[db]>=2.12.0,<2.13`); the CI guard asserts the locked resolution is 2.x. The `<2.13` hold exists because 2.13 drops the `call_llm` span Ops Watch's `langfuse_health.py` reads (storyland-ai-private#60) — lift it once that script reads the OTel GenAI v2 names. The `[db]` extra is required (sqlalchemy is not a core dep on 2.x) and `greenlet` is pinned explicitly for the async engine.
- **`make audit`** runs `pip-audit` against the prod lock (same gate CI runs). New HIGH/CRITICAL with a fix → bump-and-relock; unfixable/blocked → inline `--ignore-vuln <ID>` in `codex.yml` with a justification + ticket. (Currently accepted: a fixless diskcache advisory — see the ignore block in `codex.yml`. The five starlette ignores were removed with the ADK 2.x upgrade, which lifted starlette to >=1.3.)

## Documentation Requirements

**Before every commit, verify documentation is up to date.**

If your changes affect any of the following, update the relevant docs:
- **Project structure** (new files/directories) → update the tree in `README.md`
- **CLI flags or config variables** → update Quick Start / Configuration in `README.md`
- **Agent additions or changes** → update Architecture section in `README.md` and the entry in `docs/ARCHITECTURE.md` that describes them
- **A new architecture decision** → a new file `docs/decisions/YYYY-MM-DD-<slug>.md` (rules in `docs/decisions/README.md`); never a new numbered entry in `docs/ARCHITECTURE.md`
- **Evaluation or observability** → update `evaluation/README.md`
- **Test counts** → update the Testing section in `README.md`

Documentation files:
- `README.md` — main project docs (structure, config, architecture, testing)
- `docs/decisions/` — architecture decisions, one file each (since 2026-12-25)
- `docs/ARCHITECTURE.md` — architecture decisions 1 to 61, by number
- `evaluation/README.md` — evaluation pipeline and Langfuse token/cost tracking

## Project Context

- **Project**: StoryLand AI — Literary travel itinerary generator
- **Framework**: Google ADK (Agent Development Kit)
- **Language**: Python 3.12
- **Key Dependencies**: google-adk, google-genai, pydantic
- **Testing**: pytest with VCR for integration tests

## Code Quality

- Follow existing code style and patterns
- `make lint` (ruff, pyflakes rules) must pass: CI and pre-commit run it. No unused imports or variables
- Use structured logging via `common.logging.get_logger()`
- Validate input data using Pydantic models
- Handle errors gracefully with proper error messages

## Security: API Keys & VCR Cassettes

**CRITICAL: Never expose API keys or credentials in code or test cassettes.**

- All API keys MUST be stored in `.env` files, never hardcoded
- VCR cassettes in `tests/integration/conftest.py` must filter sensitive headers:
  ```python
  "filter_headers": ["authorization", "x-goog-api-key"]
  "filter_query_parameters": ["key"]
  ```
- **Before committing cassettes**, always verify no keys leaked:
  ```bash
  grep -r "AIza\|x-goog-api-key" tests/integration/cassettes/
  ```
  Expected: No matches (0 results).
- When adding new API integrations, add their auth headers/parameters to VCR filters and regenerate cassettes with `--vcr-record=all`

### Committing (MYS-629 — binds agent sessions too)

- **Stage explicit paths — never `git add -A` or `git add .`.** MYS-623 (keys
  pushed to this PUBLIC repo) was blanket staging of untracked files — on a
  public repo the exposure happens at push time, before any CI runs.
- One-time per clone: `pip install pre-commit && pre-commit install` — the
  hooks scan the staged diff for secrets (gitleaks) and block
  `.DS_Store` / `*.backup` / `.env*` before a commit exists.
- Server-side backstops: GitHub push protection (provider-pattern keys) and
  the full-history gitleaks CI scan (`.github/workflows/gitleaks.yml`).

## Pull request bodies (enforced by a required check)

Every PR body MUST contain the four sections `## Why`, `## What`, `## Docs`,
`## Verification` — the required status check "Require Why/What/Docs/
Verification" reds the PR otherwise (MYS-617). Templates do NOT apply to
agent-opened PRs (`gh pr create --body` and the API bypass them), so include
the headings explicitly. Revert-titled PRs and Dependabot are exempt.
§Docs means: what will a reader believe this change covers, and where is that
written down — a pointer to another repo's doc counts, and "no doc impact"
is valid if argued, not asserted.
