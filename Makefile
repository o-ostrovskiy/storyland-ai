# StoryLand AI - Makefile
# Common commands for development and demo

.PHONY: help install install-dev lock audit lint test test-ci test-cov test-agents test-models test-services test-api test-integration test-integration-live test-integration-vcr-record test-all eval-setup eval-setup-one eval-run eval-place-to-book eval-local-atmosphere eval-expansion eval-screen eval-place-recall eval-book-recommendation eval-journey-rewrite eval-summary eval-report eval-export prompts-sync prompts-sync-dry run-api db-reset db-show db-users clean check-env

# Default target
help:
	@echo "StoryLand AI - Available Commands"
	@echo "=================================="
	@echo ""
	@echo "Setup:"
	@echo "  make install       Install dependencies"
	@echo "  make install-dev   Install with dev dependencies"
	@echo ""
	@echo "Testing:"
	@echo "  make lint          Check for unused imports and undefined names (ruff)"
	@echo "  make test          Run all unit tests"
	@echo "  make test-cov      Run tests with coverage"
	@echo "  make test-agents   Run agent tests only"
	@echo "  make test-api        Run API unit tests"
	@echo "  make test-integration        Run integration tests (VCR)"
	@echo "  make test-integration-live   Run live integration tests (real API/network)"
	@echo "  make test-integration-vcr-record  Re-record VCR cassettes"
	@echo "  make test-all      Run all tests (unit + integration)"
	@echo ""
	@echo "Evaluation (Langfuse):"
	@echo "  make eval-setup              Create Langfuse datasets from all evalsets"
	@echo "  make eval-setup-one EVALSET_FILE=<path>  Register a single evalset file"
	@echo "  make eval-run      Run scheduled evaluations (itinerary, book->place; ARGS=--dry-run lists the calls)"
	@echo "  make eval-place-to-book      Run the place->book reverse-routing grounding eval"
	@echo "  make eval-local-atmosphere   Run the local-atmosphere (book near me) eval"
	@echo "  make eval-expansion          Run the expansion (suggestion-chip) eval"
	@echo "  make eval-screen OUTPUTS=<f> Score film/series discovery outputs against screen_v1"
	@echo "  make eval-place-recall      Place recall + filler rate vs gold lists (live, paid Gemini)"
	@echo "  make eval-book-recommendation  'Find books like this' eval: real books (Open Library) + judged reasons"
	@echo "  make eval-journey-rewrite OUTPUTS=<f>  Score journey text rewrites (or ARGS=--live: paid Gemini)"
	@echo "  make eval-report   Generate evaluation trend report"
	@echo "  make prompts-sync  Mirror current agent prompts to Langfuse (git stays source of truth)"
	@echo "  make prompts-sync-dry  Show which prompts a sync would create, without writing"
	@echo "  make eval-summary  Show evaluation summary"
	@echo ""
	@echo "Running:"
	@echo "  make run-api       Start FastAPI SSE server"
	@echo ""
	@echo "Database:"
	@echo "  make db-reset      Delete SQLite database"
	@echo "  make db-show       Show recent sessions"
	@echo ""
	@echo "Utilities:"
	@echo "  make clean         Clean cache files"
	@echo "  make check-env     Verify environment setup"

# =============================================================================
# Setup
# =============================================================================

install:
	pip install -e .

install-dev:
	pip install -e ".[dev]"

# Regenerate the hash-pinned lockfiles from pyproject.toml (needs `pip install uv`).
# requirements.lock = prod (the Docker image installs it with --require-hashes);
# requirements-dev.lock = prod + dev extras (CI installs it). Run after editing a
# dependency/cap in pyproject.toml, then commit pyproject.toml AND both locks in
# the same PR. Pinned uv version matches CI so hashes don't churn.
# --universal: a platform-independent lock (env markers for platform-divergent
# deps like greenlet) so a lock generated on macOS installs identically on the
# Linux CI/image and the staleness guard is deterministic across both.
lock:
	uv pip compile pyproject.toml --universal --generate-hashes --output-file requirements.lock
	uv pip compile pyproject.toml --universal --extra dev --generate-hashes --output-file requirements-dev.lock

# Audit the shipped (prod) lock for known vulnerabilities (same gate CI runs).
# CVE-2026-114603 (opentelemetry-api tracestate ReDoS, storyland-ai-private#59)
# and CVE-2026-126360 (opentelemetry-api traceparent ReDoS, storyland-ai-private#79):
# accepted risks, reasoning in .github/workflows/pip-audit.yml. Remove both when
# the lock moves past the google-adk <2.13 hold (2.14.1 admits otel 1.45.2).
audit:
	pip-audit --strict --require-hashes -r requirements.lock \
		--ignore-vuln PYSEC-2026-2447 \
		--ignore-vuln CVE-2026-114603 \
		--ignore-vuln CVE-2026-126360

# Unused imports and variables, undefined names (rules in pyproject.toml).
# CI installs this exact version; keep it equal to the pre-commit hook's rev.
RUFF_VERSION = 0.17.8
lint:
	@ruff --version | grep -q "$(RUFF_VERSION)" || pip install -q ruff==$(RUFF_VERSION)
	ruff check .

# =============================================================================
# Testing
# =============================================================================

test:
	.venv/bin/pytest tests/unit/ -v

# CI target: unit tests + the coverage ratchet. Bare --cov honors the
# [tool.coverage.run] source list in pyproject (NOT --cov=., which measures the
# whole tree and breaks the fail_under baseline). fail_under lives in pyproject.
test-ci:
	.venv/bin/pytest tests/unit/ --cov --cov-report=term-missing

test-cov:
	.venv/bin/pytest tests/unit/ --cov=. --cov-report=term-missing

test-agents:
	.venv/bin/pytest tests/unit/test_agents.py -v

test-models:
	.venv/bin/pytest tests/unit/test_models.py -v


test-services:
	.venv/bin/pytest tests/unit/test_services.py -v

test-api:
	.venv/bin/pytest tests/unit/test_api.py -v

test-integration:
	.venv/bin/pytest tests/integration/ -v -m "integration and not real_api"

test-integration-vcr-record:
	STORYLAND_TEST_LANGFUSE_EXPORT=1 .venv/bin/pytest tests/integration/ -v --vcr-record=all

test-integration-live:
	STORYLAND_TEST_LANGFUSE_EXPORT=1 .venv/bin/pytest tests/integration/ -v -m "integration and real_api"

test-all:
	.venv/bin/pytest tests/ -v

# =============================================================================
# Evaluation Pipeline
# =============================================================================

eval-setup:
	.venv/bin/python evaluation/tools/langfuse_eval.py --create-datasets --evalset-dir evaluation
	@echo "✅ Langfuse datasets created. View at your Langfuse dashboard."

eval-setup-one:
	.venv/bin/python evaluation/tools/langfuse_eval.py --create-datasets --evalset-file $(EVALSET_FILE)
	@echo "✅ Dataset registered. View at your Langfuse dashboard."

eval-run:
	PYTHONIOENCODING=utf-8 .venv/bin/python evaluation/tools/run_scheduled_eval.py --output-dir evaluation/results --max-cases 10 $(ARGS)

eval-place-to-book:
	PYTHONIOENCODING=utf-8 .venv/bin/python evaluation/tools/run_place_to_book_eval.py --output-dir evaluation/results

eval-local-atmosphere:
	PYTHONIOENCODING=utf-8 .venv/bin/python evaluation/tools/run_local_atmosphere_eval.py --output-dir evaluation/results

eval-expansion:
	PYTHONIOENCODING=utf-8 .venv/bin/python evaluation/tools/run_expansion_eval.py --output-dir evaluation/results

# Screen path (film & series), ai-private#68. Offline scorer: OUTPUTS is a JSON file
# {eval_id: discovery output} produced by ai-private#67's screen discovery.
eval-screen:
	PYTHONIOENCODING=utf-8 .venv/bin/python evaluation/tools/run_screen_eval.py --outputs $(OUTPUTS) --output-dir evaluation/results

eval-place-recall:
	PYTHONIOENCODING=utf-8 .venv/bin/python evaluation/tools/run_place_recall_eval.py --output-dir evaluation/results $(ARGS)

# "Find books like this": every book must exist (Open Library), reasons judged. ARGS e.g. '--no-judge --max-cases 3'.
eval-book-recommendation:
	PYTHONIOENCODING=utf-8 .venv/bin/python evaluation/tools/run_book_recommendation_eval.py --output-dir evaluation/results $(ARGS)

# Journey text rewrite (core/journey_rewrite.py): re-score saved answers with
# OUTPUTS=<file>, or ARGS=--live to run the rewrite first (paid Gemini, ~$0.03-0.08).
eval-journey-rewrite:
	PYTHONIOENCODING=utf-8 .venv/bin/python evaluation/tools/run_journey_rewrite_eval.py --output-dir evaluation/results $(if $(OUTPUTS),--outputs $(OUTPUTS),) $(ARGS)

eval-summary:
	.venv/bin/python evaluation/tools/eval_dashboard.py --action summary --days 7

eval-report:
	.venv/bin/python evaluation/tools/eval_dashboard.py --action report --days 30
	@echo "✅ Trend report generated at evaluation/trend_report.md"

eval-export:
	.venv/bin/python evaluation/tools/eval_dashboard.py --action export --days 30
	@echo "✅ Metrics exported to evaluation/metrics.json"

prompts-sync:
	.venv/bin/python -m evaluation.tools.sync_prompts_to_langfuse

prompts-sync-dry:
	.venv/bin/python -m evaluation.tools.sync_prompts_to_langfuse --dry-run

# =============================================================================
# Running
# =============================================================================

run-api:
	.venv/bin/uvicorn api.app:create_app --factory --host 0.0.0.0 --port 8080 --reload


# =============================================================================
# Database
# =============================================================================

db-reset:
	rm -f storyland_sessions.db
	@echo "Database deleted"

db-show:
	@sqlite3 -column -header storyland_sessions.db \
		"SELECT id, user_id, json_extract(state, '\$$.book_title') as book, create_time FROM sessions ORDER BY create_time DESC LIMIT 5;" \
		2>/dev/null || echo "No database found"

db-users:
	@sqlite3 storyland_sessions.db \
		"SELECT user_id, COUNT(*) as sessions FROM sessions GROUP BY user_id;" \
		2>/dev/null || echo "No database found"

# =============================================================================
# Utilities
# =============================================================================

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	rm -rf build/ storyland_ai.egg-info/ .coverage htmlcov/ 2>/dev/null || true
	@echo "Cache cleaned"

check-env:
	@echo "Checking environment..."
	@.venv/bin/python -c "import os; from dotenv import load_dotenv; load_dotenv(); key = os.getenv('GOOGLE_API_KEY'); print('GOOGLE_API_KEY:', 'OK' if key else 'MISSING')"
	@.venv/bin/python -c "import google.adk; print('google-adk:', 'OK')"
	@.venv/bin/python -c "import google.genai; print('google-genai:', 'OK')"
	@echo "Environment OK"

