# Architecture Decision Records

This document explains key design decisions in the StoryLand AI project and the rationale behind them.

> Reconciled against `main` on 2026-07-19 (MYS-554). Per engineering-standards §6, a PR that makes a new architecture decision records it in the same PR.
>
> **A new decision does not go into this file.** Since 2026-12-25 each one is its own file in [`decisions/`](decisions/README.md), so two pull requests never take the same number or edit the same lines (storyland-ai-private#104). The numbered entries below stay as they are; a dated addendum to one of them still goes under it.

---

## 1. Two-Phase Workflow with Human-in-the-Loop

### Decision
Split itinerary generation into two separate workflow phases with human region selection between phases 1 and 2.

### Architecture
```
Input: pre-confirmed book_title + author (DTO from Backend)
    ↓
Phase 1: Discovery & Region Analysis (LLM agents)
    ↓
[USER SELECTS REGION(S)] ← Human-in-the-Loop
    ↓
Phase 2: Itinerary Composition (LLM agents)
```

**Wire-numbering note (2026-07-19):** the workflow is conceptually two-phase, but `Phase(IntEnum)` in `core/events.py` keeps its legacy values — `BOOK_SEARCH = 1` (retired, ADR #12), `DISCOVERY = 2`, `COMPOSITION = 3` — and SSE `progress` events serialize these ints, so clients receive **2 for discovery and 3 for composition** today. Renumbering the enum is a breaking wire change and must be its own code PR, never a docs edit. In this document, "Phase 1/Phase 2" means the conceptual workflow; anything about events or diagnostics uses the wire values explicitly.

### Rationale

**Problem:** Books often span multiple distant locations. Examples:
- "Gone with the Wind" → Atlanta (USA) + Civil War sites across Georgia
- "Pride and Prejudice" → England (Derbyshire, Bath) + author sites in Hampshire
- "The Nightingale" → Multiple regions of France during WWII

Auto-generating itineraries for ALL discovered regions would create:
- Impractical multi-continent trip plans
- Wasted tokens on regions the user doesn't want to visit
- Loss of user agency and personalization

**Solution:** After discovering and analyzing all locations, present region options to the user:
```
[1] England (Derbyshire, Bath) - 7 days
[2] Scotland (Edinburgh) - 3 days
[3] Author Sites (Hampshire) - 2 days

Which region(s) would you like to explore? [1/2/3]:
```

User selects regions of interest, and Phase 2 only generates itineraries for those regions.

### Trade-offs

**Benefits:**
- User control over trip scope (single region vs. multi-region)
- Prevents impractical itineraries (no forced England → Scotland → France trips)
- Token efficiency (only generate itineraries for wanted regions)
- Better personalization (user implicitly expresses preferences through selection)

**Costs:**
- Not fully autonomous (requires human input)
- Cannot use in eval mode without modification (see ADR #5)
- Adds UX complexity (users must understand region grouping)

### Note on ADR #12 (Google Books removal)
Book title and author are now **pre-confirmed inputs** — the Backend service owns the Google Books API lookup and passes the confirmed DTO to this service. storyland-ai no longer performs any book search.

### Alternatives Considered

1. **Single workflow, auto-select all regions**
   - Rejected: Creates impractical multi-continent itineraries

2. **Post-generation filtering**
   - Rejected: Wastes tokens generating unwanted itineraries
   - Still requires human input, but after expensive generation

3. **Upfront preferences**
   - Considered: "Which countries are you willing to visit?"
   - Rejected: Requires users to know geography before seeing options

---

## 2. Two-Stage Pipeline Pattern

### Decision
Every research agent follows a two-stage sequential architecture:
1. **Researcher Agent** (LLM + tools)
2. **Formatter Agent** (LLM + Pydantic output_schema)

### Implementation
```python
# Stage 1: Researcher with tools
researcher = LlmAgent(
    tools=[google_search],
    instruction="Search for X and return ALL findings"
)

# Stage 2: Formatter with Pydantic
formatter = LlmAgent(
    output_schema=XDiscovery,  # Pydantic model
    output_key="x_discovery",
    instruction="Format into XDiscovery. Do NOT hallucinate."
)

pipeline = SequentialAgent(sub_agents=[researcher, formatter])
# ^ historical (ADK 1.x). Since the graph rewrite (ADR #24) the pair is wired
#   as Workflow edges: (START, researcher, formatter) — same two-stage contract.
```

### Rationale

**Problem:** LLMs can hallucinate data, especially when combining research with formatting. Single-agent approaches risk:
- Fabricating book metadata when Google Books returns empty results
- Inventing city names that sound plausible but don't exist
- Making up landmarks that "feel right" for the book's setting

**Anti-Hallucination Mechanism:**

1. **Stage 1 (Researcher):**
   - Has access to tools (Google Search, Google Books API)
   - Gathers **real data** from authoritative external sources
   - Returns raw, unprocessed results
   - No output schema constraints

2. **Stage 2 (Formatter):**
   - **Has NO tools** (cannot generate new data)
   - Only processes previous agent's conversation history
   - Validates against strict Pydantic schema
   - Instruction: "If researcher found nothing, return empty fields - do NOT hallucinate"

**Why it works:** Formatter cannot fabricate data because it has no tools. It can only structure what the researcher found. Empty research → Empty output.

### Trade-offs

**Benefits:**
- **Data integrity:** All output comes from real API calls, not LLM imagination
- **Type safety:** Pydantic validation catches malformed data early
- **Separation of concerns:** Research logic separate from formatting logic
- **Debuggability:** Can see raw research results vs. formatted output
- **Reusability:** Same pattern used 5+ times (metadata, context, city, landmark, author)

**Costs:**
- **2x LLM calls** per pipeline (higher cost)
  - Example: book_metadata = researcher call + formatter call
- **Increased latency:** Sequential execution adds ~2-3 seconds per pipeline
- **Code duplication:** Similar two-stage pattern across multiple agent files

### Alternatives Considered

1. **Single agent with tools + output_schema**
   - Rejected: ADK agents can have tools OR output_schema, not both (in our usage)
   - Even if possible, single agent more prone to hallucination

2. **Tools with Pydantic return types**
   - Considered: Make Google Books tool return BookMetadata directly
   - Rejected: Tools handle API calls, not complex data structuring
   - LLM better at parsing varied API responses into consistent schemas

3. **Post-processing validation**
   - Considered: Single agent, then Python validates output
   - Rejected: LLM already generated hallucinated data, validation just catches it
   - Two-stage prevents hallucination at generation time

### Usage Across Codebase
This pattern appears in:
- `book_context_agent.py` → BookContext
- `discovery_agents.py` → CityDiscovery, LandmarkDiscovery, AuthorSites

**Note:** `book_metadata_agent.py` previously followed this pattern (researcher + formatter). It was later removed entirely when the ADK web UI was dropped and the Google Books lookup moved to the frontend (see ADR #12).

---

## 3. Parallel Discovery Execution

### Decision
Run city, landmark, and author discovery agents concurrently using `ParallelAgent`.

> **Implementation superseded (2026-07, ADR #24):** the fan-out is now explicit graph edges — `book_context_formatter → (city, landmark, author) → JoinNode → region_analyzer`. The decision (parallelize the three independent branches) is unchanged; only the mechanism moved from the template agent to the graph runtime.

### Implementation
```python
parallel_discovery = ParallelAgent(
    name="parallel_discovery",
    sub_agents=[
        city_pipeline,      # Searches for cities in book's setting
        landmark_pipeline,  # Searches for landmarks mentioned in book
        author_pipeline,    # Searches for author birthplace, museums, etc.
    ],
)
```

### Rationale

**Performance Analysis:**
- **Sequential execution:** ~45-60 seconds (3 agents × 15-20s each)
- **Parallel execution:** ~15-20 seconds (max of 3 concurrent operations)
- **Speedup:** 3x faster with same token usage

**Why safe to parallelize:**
- Each agent makes independent Google Search queries
- No data dependencies between city/landmark/author discovery
- All three need the same input (book_title, author, book_context)
- Results are aggregated later by region_analyzer

### Trade-offs

**Benefits:**
- **3x speedup:** User sees results in ~20s instead of ~60s
- **No additional cost:** Same number of LLM calls and tokens
- **Better UX:** Reduced waiting time improves perceived performance
- **Resource efficiency:** Better utilization of API rate limits

**Costs:**
- **Higher peak concurrency:** 3 simultaneous Google Search API calls
- **Rate limit risk:** More likely to hit 15 RPM limit on free tier
  - Mitigation: Exponential backoff retry (see ADR #4)
- **Debugging complexity:** Harder to trace issues when agents run concurrently

### Why NOT Parallel Everywhere?

Other parts of the workflow remain **sequential** because they have dependencies:

```python
# Sequential workflow (dependencies exist)
sub_agents = [
    book_context_pipeline,    # Must run first (provides context)
    reader_profile,           # Can run anytime (reads preferences)
    parallel_discovery,       # Needs book_context output
    region_analyzer,          # Needs parallel_discovery output
]
```

- `book_context` must complete before discovery (discovery needs setting info)
- `region_analyzer` must wait for all discoveries (needs cities to group)
- `trip_composer` needs region selection (can't run until Phase 2)

**Rule:** Parallelize only when agents have zero data dependencies.

---

## 4. Bounded Exponential Backoff Retry Strategy (revised)

> **Revised 2026-07 (doc reconciled 2026-07-19).** The original decision here was aggressive backoff (`exp_base=7`, `attempts=5`, no delay cap, hardcoded inline in `core/executor.py`). It was replaced: its ~400s worst-case cumulative backoff exceeded the 300s `workflow_timeout`, so a 429/500/503 burst sat in multi-minute blind backoff until the timeout wall fired — surfacing a false "timed out" error to the user precisely when the API was throttling.

### Decision
Retry transient Gemini errors with **bounded** exponential backoff — `exp_base=2`, an explicit `max_delay` cap, and env-configurable knobs — built in one place, `core/retry.py`, shared by the executor and the eval runner.

### Implementation
```python
# core/retry.py — build_retry_options(), the single source of truth
# Defaults (env-overridable via common/config.py):
#   RETRY_ATTEMPTS=4 · RETRY_EXP_BASE=2.0 · RETRY_MAX_DELAY=12.0
retry_config = build_retry_options(
    attempts=4, exp_base=2, initial_delay=1, max_delay=12
)  # called from core/executor.py and evaluation/tools/run_scheduled_eval.py
```
Retry status codes unchanged: `[429, 500, 503, 504]` (`RETRY_STATUS_CODES` in `core/retry.py`).

### Rationale

**Constraint:** every workflow phase runs inside `workflow_timeout` (300s default, ADR #7). The retry schedule must resolve — success or clean error — well inside that window, or backoff converts throttling into false timeouts.

**Backoff schedule (worst case):** 1s → 2s → 4s ≈ **~7s cumulative** (3 retries; the 12s `max_delay` caps any further growth). Two orders of magnitude under the timeout wall.

`core/retry.py` also exposes `worst_case_backoff_seconds()` so the relationship between the retry schedule and `workflow_timeout` is checkable, not folklore.

### Trade-offs

**Benefits:**
- **No false timeouts:** throttling resolves to a fast success or a fast, honest error.
- **Single source of truth:** executor and eval runner can't drift apart.
- **Tunable per environment** via `RETRY_*` env vars without code changes.

**Costs:**
- **Less patience with long throttle windows:** a sustained RPM exhaustion fails fast instead of waiting out the window (acceptable: prod runs on a billed key, and the UI surfaces a clean retryable error).

### Alternatives Considered

1. **Aggressive backoff (`exp_base=7`, no cap)** — the original design. Rejected in practice: worst case (~400s) exceeded `workflow_timeout`, producing blind multi-minute waits and false "timed out" errors.
2. **No retries** — rejected: transient 429/5xx would fail workflows immediately.
3. **Fixed 60s delay** — rejected: wastes time on non-rate-limit errors.

---

## 5. Session State for Cross-Workflow Communication

### Decision
Use ADK session state as shared memory for passing data between workflow phases.

### Implementation
```python
# Phase 1: Write to state
formatter = LlmAgent(
    output_key="book_metadata",  # Writes to session.state["book_metadata"]
    output_schema=BookMetadata,
)

# Phase 2: Read from state
book_metadata = session.state.get("book_metadata", {})
exact_title = book_metadata.get("book_title")

# Phase 2→3: Manual state update
session.state["selected_regions"] = selected_regions  # User's choice
```

### Rationale

**Problem:** Two-phase workflow requires data to flow across Runner instances:
- Phase 1 extracts metadata → Phase 2 needs exact title/author
- The discovery phase produces regions → the composition phase needs the user's selected regions
- All phases share user preferences → Read from `state["user:preferences"]`

**ADK Session Model:**
- Each `Runner` instance gets a `session_service`
- Session identified by `(app_name, user_id, session_id)`
- `session.state` is a persistent dict (JSON-serializable)
- Agents write to state via `output_key="key_name"`
- Python code reads/writes via `session.state["key"]`

### Trade-offs

**Benefits:**
- **Simple API:** Dict-like access to shared state
- **Persistence:** DatabaseSessionService saves to SQLite (survives restarts)
- **Multi-user:** Isolated state per user_id
- **Type flexibility:** Store any JSON-serializable data

**Costs:**
- **No schema enforcement:** `session.state` is untyped dict
- **Manual key management:** Risk of typos (`"book_metdata"` vs. `"book_metadata"`)
- **No transactions:** Race conditions possible with concurrent access
- **Debugging:** Must inspect database to see state between phases

### Alternatives Considered

1. **Function parameters**
   - Rejected: Can't pass data between separate Runner instances
   - Would require merging all phases into single workflow (loses HITL)

2. **Conversation history**
   - Considered: Agents read previous agents' outputs from history
   - Rejected: Fragile (depends on parsing text), not structured

3. **External database**
   - Considered: Write discoveries to Postgres, read in next phase
   - Rejected: Over-engineering for small data volumes
   - session.state with SQLite backend is sufficient

4. **In-memory cache**
   - Rejected: Doesn't persist across restarts
   - session.state already has in-memory backend option

---

## 6. Dual Session Backend (In-Memory vs. SQLite)

### Decision
Support two session storage backends: `InMemorySessionService` and `DatabaseSessionService`.

### Implementation
```python
def create_session_service(connection_string, use_database):
    if use_database:
        return DatabaseSessionService(db_url=connection_string)
    else:
        return InMemorySessionService()
```

### Rationale

**Development needs:**
- Fast iteration (no database setup)
- Clean slate every run (no state pollution)
- Simple debugging (print session.state)

**Production needs:**
- Persistence across restarts
- Multi-user support with isolation
- Conversation history for debugging
- Future: User preference learning across sessions

### Trade-offs

**In-Memory Backend:**
- ✅ Fast (no I/O)
- ✅ Zero setup (no database required)
- ✅ Clean state every run
- ❌ Lost on restart
- ❌ No multi-user isolation (all share memory)

**SQLite Backend:**
- ✅ Persistent (survives restarts)
- ✅ Multi-user (isolated per user_id)
- ✅ Queryable (SQL for debugging)
- ❌ Slower (disk I/O)
- ❌ Requires database file/permissions

### Usage
```bash
# Set in .env to use SQLite backend
USE_DATABASE=true
```

### Future: PostgreSQL
For production scale, add third backend:
```python
elif use_database and connection_string.startswith("postgresql://"):
    return PostgresSessionService(db_url=connection_string)
```

Requires implementing PostgresSessionService with same interface.

---

## 7. Workflow Timeout with Diagnostic Reporting

### Decision
Wrap all workflow phases in `asyncio.timeout()` context with diagnostic error reporting.

### Implementation
```python
event_count = 0
try:
    async with asyncio.timeout(workflow_timeout):
        # Phase 1, 2, 3...
        async for event in runner.run_async(...):
            event_count += 1
except asyncio.TimeoutError:
    raise WorkflowTimeoutError(
        f"Workflow exceeded {workflow_timeout}s timeout. "
        f"Processed {event_count} events before timeout."
    )
```

### Rationale

**Problem:** Workflows can hang on:
- Rate limit errors (429) with long backoff delays
- Slow Google Search queries (10+ seconds per query)
- Network issues (dropped connections, DNS failures)
- LLM generation stalls (rare but possible)

Without timeout: Workflow runs indefinitely, user doesn't know if it's stuck or slow.

**Diagnostic Value of event_count:**
- `event_count=5` → Stuck in Phase 1 (metadata extraction)
- `event_count=50` → Stuck in discovery (wire `phase: 2`)
- `event_count=100` → Stuck in composition (wire `phase: 3` — legacy enum value, see the wire-numbering note in ADR #1)

Helps debug WHERE the timeout occurred without detailed logs.

### Trade-offs

**Benefits:**
- **User confidence:** Workflow won't hang forever
- **Actionable errors:** "Processed 5 events" tells user it failed early
- **Configurable:** `--timeout 600` for complex books
- **Safety net:** Catches unexpected hangs

**Costs:**
- **False positives:** Complex books might need >300s legitimately
- **Abrupt failures:** Timeout interrupts mid-agent execution
- **Lost work:** Partial results not saved (could save Phase 1/2 results)

### Default Timeout: 300s (5 minutes)

**Typical workflow timing:**
- Phase 1 (metadata): ~5-10 seconds
- Phase 2 (discovery): ~30-60 seconds
- Composition (wire `phase: 3`): ~20-30 seconds
- **Total:** ~60-100 seconds

300s provides 3x safety margin.

### Future Improvements

1. **Per-phase timeouts**
   ```python
   async with asyncio.timeout(60):  # Phase 1: max 60s
       await phase_1()
   ```

2. **Partial result saving**
   - Save Phase 1 metadata even if Phase 2 times out
   - User can retry from last successful phase

3. **Streaming progress**
   - Show "Discovering cities... 45s elapsed" while waiting
   - User knows it's working, not stuck

---

## 8. FastAPI SSE Streaming API

### Decision
Add a FastAPI HTTP API layer with Server-Sent Events (SSE) streaming for the agent workflow, splitting the two-phase workflow into two streaming endpoints.

### Architecture
```
Client                          FastAPI Server
  |                                |
  |-- POST /discover ------------->|  Phase 1: Discovery agents
  |<-- SSE: metadata --------------|  (book DTO formatted into BookMetadata)
  |<-- SSE: progress (×N) ---------|
  |<-- SSE: regions ----------------|  ← regions for user selection
  |<-- SSE: done {job_id} ---------|
  |                                |
  |  [user selects regions]        |
  |                                |
  |-- POST /{job_id}/compose ----->|  Phase 2: Composition agent
  |<-- SSE: progress --------------|
  |<-- SSE: itinerary --------------|
  |<-- SSE: done ------------------|
```

### Rationale

**Problem:** The two-phase workflow takes ~60 seconds. Synchronous HTTP would mean clients wait with no feedback. The human-in-the-loop region selection between phases 1 and 2 doesn't fit a single request-response cycle.

**Solution:** Two SSE streaming endpoints that mirror the existing HITL pattern:
1. `/discover` streams Phase 1 (discovery + region analysis), returns regions with a `job_id`
2. `/compose` accepts the `job_id` + selected region IDs, streams Phase 2

**Key design decisions:**
- **Session ID = Job ID:** The ADK session serves as job storage. All intermediate state (metadata, discoveries, regions) persists in `session.state` between the two HTTP calls.
- **SSE over WebSocket:** SSE is unidirectional (server→client), which matches the workflow pattern. No need for bidirectional communication during streaming.
- **Errors as SSE events:** Once headers are sent (200 OK), HTTP status can't change. All errors during streaming are emitted as `error` SSE events.
- **Fresh LangfusePlugin per request:** Isolates token counters between concurrent requests. (Later found insufficient under parallel discovery: branches of one request shared scalar generation/span state — now scoped per ParallelAgent branch via `_branch_key()` in `plugins/langfuse_plugin.py`; see ADR #21.)

### Trade-offs

**Benefits:**
- **Real-time progress:** Clients see step-by-step progress during the ~60s workflow
- **Preserves HITL:** Two-endpoint design maps naturally to the discover→select→compose flow
- **No existing code changes:** API layer is purely additive — reuses orchestrator, models, and session service
- **Standard protocol:** SSE works in all browsers via `EventSource` API

**Costs:**
- **Long-lived connections:** SSE streams stay open for ~30-60s per phase
- **No reconnection for partial results:** If client disconnects mid-discover, must restart
- **Session lookup requires user_id:** Compose endpoint needs the same `user_id` as discover

### Files
- `api/app.py` — FastAPI application factory with lifespan
- `api/routes.py` — HTTP endpoint definitions
- `api/streaming.py` — Async generators wrapping ADK Runner → SSE events
- `api/models.py` — Request/response/SSE event Pydantic models
- `api/dependencies.py` — Shared app state (config, model, session service)

---

## 9. Transport-Agnostic Core SDK with Thin HTTP Adapter

### Decision
Split the codebase into two distinct layers: a transport-agnostic **Core SDK** (`core/`) that yields domain events, and a thin **HTTP adapter** (`api/`) that maps those events to SSE. Keep all business logic in the Core SDK so it can be consumed directly as a Python library or indirectly via HTTP.

### Architecture

```
Two consumption patterns — same business logic:

Pattern A: Library (direct import)
  Tests / Evaluation tools
    └── from core.executor import WorkflowExecutor
         └── executor.discover("1984")  → yields DomainEvent (in-process)

Pattern B: HTTP API
  Frontend / Gateway
    └── POST /api/v1/itinerary/discover
         └── api/routes.py         (thin wiring)
              └── api/streaming.py  (DomainEvent → SSE dict)
                   └── core/executor.py → yields DomainEvent
```

**Core SDK layer** (`core/`):
- `WorkflowExecutor` — the only public interface; has no HTTP imports
- `executor.discover()` / `executor.compose()` — async generators yielding `DomainEvent`
- `DomainEvent` types: `ProgressEvent`, `MetadataReady`, `RegionsReady`, `ItineraryReady`, `WorkflowError`, `WorkflowComplete`
- `ExecutorConfig` — plain dataclass; config values come from the caller, not `os.environ`

**HTTP adapter layer** (`api/`):
- `api/streaming.py` — single function `domain_event_to_sse(event: DomainEvent) -> dict`; pattern-matches each domain event type → SSE format
- `api/routes.py` — wires HTTP requests to executor calls, returns `EventSourceResponse`
- `api/models.py` — Pydantic request/response models (HTTP-specific, not shared with core)
- Zero business logic — no branching on content, no state manipulation

**Interface between layers:**
```python
# core/events.py — language-native, no serialization
@dataclass(frozen=True)
class RegionsReady:
    job_id: str
    regions: list[dict]
    analysis_note: str

# api/streaming.py — converts at the HTTP boundary only
case RegionsReady(job_id=j, regions=r, analysis_note=n):
    yield {"event": "regions", "data": json.dumps({...})}
```

### Rationale

**Problem:** The two-phase workflow was originally built for CLI/Streamlit use (direct Python calls). Adding a web API shouldn't require rewriting the workflow logic — and the API shouldn't be the only way to use the system.

**Why transport-agnostic core matters:**
- Evaluation tools import `WorkflowExecutor` directly — no HTTP, no serialization, no service to run
- Unit tests instantiate the executor without starting a web server
- Future consumers (WebSocket, gRPC, batch runner) can reuse the same executor without touching `api/`
- The executor can be published as a standalone Python package if needed

**Why a thin adapter (not a fat controller):**
- If business logic lived in `api/routes.py`, it would be invisible to direct library users
- All bugs and features would need to be fixed in two places (routes + library)
- A thin adapter means: if the agent behavior changes, only `core/` changes — HTTP wiring stays the same

### Trade-offs

**Benefits:**
- **Two consumption modes:** Evaluation tools use library mode (zero latency, single process); web frontend uses API mode (language-agnostic, independently scalable)
- **Single source of truth:** `core/executor.py` is the authoritative implementation — no duplicate logic
- **Testability:** `WorkflowExecutor` is directly instantiable in tests without spinning up FastAPI
- **Future-proof:** Adding WebSocket or gRPC transport is a new thin adapter, not a rewrite

**Costs:**
- **Interface drift risk:** The backend gateway (`backend/`) calls the agent API via hand-written `httpx` calls. If `api/models.py` renames a field, the backend silently sends wrong data (no compile-time check). Mitigation: keep a typed `AgentClient` wrapper in the gateway that uses the Pydantic request models.
- **Domain event → SSE mapping is manual:** `domain_event_to_sse()` in `api/streaming.py` must be updated whenever a new `DomainEvent` type is added. Missing a case silently drops the event.

### Files
- `core/executor.py` — `WorkflowExecutor`, transport-agnostic async generator
- `core/events.py` — frozen dataclasses for all domain events
- `core/types.py` — `ExecutorConfig` (plain dataclass, no env coupling)
- `api/streaming.py` — `domain_event_to_sse()`: the only place domain events become HTTP
- `api/routes.py` — thin wiring, no business logic

---

## 10. Gateway Service-to-Service Authentication (fail-closed)

*Decided 2026-06-27 → 2026-07-11 (MYS-399); entry backfilled 2026-07-19 — the Patterns table row existed but the section was never written. Default flipped to fail-closed 2026-07-19 (July 2026 architecture review).*

### Decision
When deployed behind the backend gateway, require a shared secret on every itinerary endpoint and take end-user identity **only** from the trusted `X-User-ID` header the gateway sets after JWT validation. Fail closed.

### Implementation
- `api/dependencies.py` — `verify_gateway_secret`: when `INTERNAL_API_SECRET` is set, all itinerary endpoints require a matching `X-Internal-Secret` header (`/health` stays open). The secret is compared as **bytes**, constant-time.
- Identity: the `X-User-ID` header only — the service trusts nothing else from the request. Missing header → 403 (except standalone dev, where identity falls back to the shared `dev_user`).
- `REQUIRE_GATEWAY_SECRET` (`common/config.py`) refuses to **start** with an empty secret — closing the foot-gun where an empty secret silently accepts everyone and `X-User-ID` becomes a forgeable identity.
- **Default flip (2026-07-19):** `REQUIRE_GATEWAY_SECRET` originally defaulted to `false` — enforcement was opt-in, and a fresh deploy that never set the secret came up open with only the `gateway_auth_disabled` boot warning. The July 2026 architecture review called this the cheapest real risk on the board, so the default is now **`true`**: running open requires an explicit `REQUIRE_GATEWAY_SECRET=false` (standalone/local dev; `.env.example` ships that opt-out). Prod is unaffected — `.env.prod` on the deploy box already sets `INTERNAL_API_SECRET`, and the switch only bites when the secret is empty.

### Rationale
The service holds per-user sessions; without the secret gate, anyone who can reach the container could read/mutate any user's sessions by forging `X-User-ID`. The gateway owns real authn (JWT); this service only needs to verify "this request came through the gateway."

### Trade-offs
**Benefits:** blocks direct access in prod; identity model stays trivially simple; standalone dev still works.
**Costs:** one more env var to coordinate between gateway and service; `/health` deliberately unauthenticated.

---

## 11. Job Failure Status Tracking via Session State Flag

### Decision
Track terminal workflow failures with an explicit `job_failed` boolean flag in session state, rather than inferring failure from the absence of data.

### Architecture

```
WorkflowExecutor error path:
    await _mark_session_failed(job_id, user_id)
        → append_event(session, state_delta={"job_failed": True})
        ↑ In-place mutation of session.state does NOT persist across get_session() calls
          in ADK's InMemorySessionService (each call returns a new Session object).
          Persistence requires append_event() with state_delta.
    yield WorkflowError(...)
    yield WorkflowComplete(...)

WorkflowExecutor compose() retry (after validation passes):
    append_event(session, state_delta={
        "job_failed": False,          → clears stale failure flag
        "final_itinerary": None,      → removes stale itinerary from a prior successful compose
        "selected_regions": [...],    → persists selected region IDs for COMPOSING status
    })

_derive_job_status() precedence (routes.py):
    job_failed      → FAILED      (terminal failure — highest priority)
    final_itinerary → COMPLETED   (terminal success)
    selected_regions → COMPOSING
    regions         → REGIONS_READY
    book_metadata   → DISCOVERING
    (none)          → SEARCHING
```

**Error paths covered:**
- `discover()`: book search exception, book not found, discovery timeout, generic exception, `asyncio.CancelledError`
- `compose()`: no regions, invalid region IDs, extraction failure, composition timeout, generic exception, `asyncio.CancelledError`
- **Excluded**: session creation failure (no session exists yet — `/status` returns 404, which is correct)

### Rationale

**Problem:** Status was derived purely from which data keys were present in session state. This worked for the happy path but had a critical gap: after any error, the session still contained whatever partial data existed at failure time, so `/status` would report the last _in-progress_ phase indefinitely instead of `failed`.

For example, after "book not found":
- `book_metadata` is absent → status reads `searching` (correct during search, wrong after failure)

After a composition timeout:
- `book_metadata` ✓, `region_analysis` ✓, `selected_regions` ✓ → status reads `composing` forever

**Why an explicit flag?**

The fundamental issue is that "no data yet" and "failed before data was written" are indistinguishable from presence checks alone. An explicit `job_failed` flag makes the failure state unambiguous and directly writable from any error path.

**Why `FAILED` beats `COMPLETED` in precedence?**

If a compose retry succeeds, `final_itinerary` is written and `job_failed` is `False` (cleared at retry start) — so both checks agree on `COMPLETED`. The conflict only arises when a retry *fails*: `job_failed=True` is set, but a `final_itinerary` from a prior successful compose still lives in session state. Checking `job_failed` first ensures the current failure is visible rather than silently masked by the stale result.

`clear_final_itinerary()` (called at retry start) removes the stale itinerary from the previous run. This is the primary guard; the `FAILED > COMPLETED` precedence is a secondary defence for any edge cases where both flags end up set simultaneously (e.g., runner writes `final_itinerary` and then an extraction error occurs).

**Why clear both `job_failed` and `final_itinerary` in `compose()` rather than elsewhere?**

Clearing happens unconditionally after validation passes (valid regions, valid IDs) — at the point where we're committed to running a new composition attempt. Doing it earlier (before validation) would clear the state even if we're about to reject the request with a validation error, leaving a misleading "no data" state instead of `failed`. Doing it at the start of `discover()` would not help because discover always creates a brand-new session with a new `job_id`.

**`asyncio.CancelledError` handling:**

When a client disconnects, the framework cancels the SSE generator coroutine. Once caught in the `except asyncio.CancelledError` block, subsequent `await` calls are not automatically cancelled — we're past the cancellation point. `_mark_session_failed()` is therefore safe to `await` here before re-raising.

### Trade-offs

**Benefits:**
- **Correct terminal states:** Clients can distinguish "still running" from "failed" reliably
- **Retryable compose:** Stale failure flag is cleared automatically on the next valid retry
- **Disconnection safety:** Client disconnects mark the job failed instead of leaving it in-progress forever
- **Minimal state overhead:** One boolean per job in the existing session state dict

**Costs:**
- **Async cleanup in cancellation handler:** `await _mark_session_failed()` runs inside an `except CancelledError` block — unusual but safe (see rationale above)
- **Flag requires explicit clearing via `append_event`:** Compose retries must call `append_event` with `state_delta={"job_failed": False, ...}`. In-place mutation of `session.state` after `get_session()` does not persist — ADK's `InMemorySessionService` reconstructs the Session object on each retrieval. This was the root cause of a bug where `/status` continued to report `FAILED` after a successful retry.
- **That clearing append can meet another writer (ai-private#149, 2026-12-23):** a dropped compose's `on_cancel` marks the job failed from its own task, so a new compose on the same job can find its session changed between its load and its clearing append. The database service then raises `StaleSessionError`, and before this fix it escaped the stream (STORYLAND-AI-M). `compose()` now loads, re-reads its regions, the book-identity rejection and the selection, and appends inside a loop of two tries. A second conflict logs `compose_session_conflict` with the job id and ends the stream with the usual `SessionError` pair. The other early appends need no retry: discover's cache replay and `local_atmosphere`'s metadata write go to a session the same request just created, and the compose-cache replay runs inside `run_guarded`, which turns a conflict into the normal error events.
- **`_mark_session_failed` is best-effort:** If the session service itself is unavailable, the flag is not set (failure is logged and swallowed). The `/status` endpoint may then report a stale in-progress state, which is preferable to masking the original error.

### Alternatives Considered

1. **Separate status key (`_job_status = "failed"`)**
   - Considered: Store the full status string in state
   - Rejected: Adds redundancy with the derived-status logic; `_derive_job_status` would need to both read the key AND fall back to data-presence derivation for forward/backward compatibility

2. **Dedicated status table in the database**
   - Considered: Track job lifecycle in a separate `job_status` table
   - Rejected: Over-engineering; session state is already the job store, adding a separate table creates two sources of truth

3. **Error event replay on `/status`**
   - Considered: Store the last `WorkflowError` in session state and surface it on `/status`
   - Partially implemented: The `job_failed` flag could be extended to include the error message in a future iteration

---

## 12. Frontend Owns Google Books Lookup; storyland-ai Accepts Pre-Confirmed DTO

### Decision
Remove the Google Books API integration from storyland-ai. The system architecture is `Frontend → Backend → storyland-ai`. The Backend service now owns book discovery (Google Books API). It passes a pre-confirmed `book_title` + `author` DTO to storyland-ai after the user selects a book. storyland-ai treats these as authoritative inputs.

### Architecture Before
```
storyland-ai: POST /discover { book_title: "1984" }
    → search Google Books API → select best match → extract exact title/author
    → Phase 2: Discovery agents
```

### Architecture After
```
Frontend: user searches for book
Backend: calls Google Books API, user confirms book
storyland-ai: POST /discover { book_title: "1984", author: "George Orwell" }
    → both fields required; no search step
    → Phase 1: Discovery agents
```

### Rationale

**Problem:** storyland-ai was performing its own Google Books API lookup as Phase 1. This created:
- A duplicate search (Backend already owns the book-selection UX and calls Google Books)
- A dependency on `GOOGLE_BOOKS_API_KEY` in storyland-ai's config
- A complex multi-step Phase 1 (search → select best match → extract metadata)
- Fragile behavior when Book API returned no results or ambiguous matches

**Solution:** Move book selection entirely to the Backend service. storyland-ai receives a pre-confirmed DTO and proceeds directly to discovery.

### Changes
- `tools/google_books.py` — deleted
- `core/executor.py` — Phase 1 replaced with direct `BookMetadata` construction
- `api/models.py` — `author` field made required (both `book_title` and `author` required)
- `agents/book_metadata_agent.py` — deleted (no longer needed; see ADR #12)

### Trade-offs

**Benefits:**
- **Separation of concerns:** storyland-ai focuses on itinerary generation; Backend handles book discovery
- **Simpler code:** Removes ~300 lines of Google Books integration, retry logic, and ambiguity handling
- **Faster workflows:** Phase 1 (book search) is eliminated from storyland-ai's processing time
- **No API key dependency:** `GOOGLE_BOOKS_API_KEY` no longer needed in storyland-ai config

**Costs:**
- **Caller must provide both fields:** Any client calling storyland-ai directly (e.g. CLI, tests) must supply both `book_title` and `author` — there is no fallback lookup

---

## 13. Local Atmosphere Mode (Single-Phase, No HITL)

### Decision
Add a **separate single-phase endpoint** (`POST /api/v1/itinerary/local-atmosphere`) for users who want to feel a book's atmosphere near their current location, instead of retrofitting the existing two-phase discover/compose flow.

### Rationale
- The two-phase HITL design (ADR #1) exists because discovery returns multiple candidate regions and the user must pick one. When the user is already pinned to a single geographic point, region selection is meaningless — there is one region (the area around them) by construction.
- Forking `discover()` to skip region selection conditionally would tangle two distinct workflows into one orchestrator. A separate endpoint keeps the original flow untouched and makes the "near me" semantics explicit at the API boundary.
- The pipeline reuses `book_context_pipeline` (so the composer has themes/era/mood) but **deliberately skips** `city_pipeline`, `landmark_pipeline`, and `author_pipeline` — those agents discover the book's *actual* geography, which is irrelevant when the goal is to find atmospheric matches *elsewhere*.

### Implementation
- New agent `local_atmosphere_pipeline` follows the **two-stage researcher → formatter pattern** (ADR #2): a `google_search`-enabled researcher locates candidate places near the user, then a structured-output formatter validates them into a `TripItinerary`. Reuses the same model class, same session state, and the existing `extract_itinerary_from_response` helper.
- The user's `{lat, lng, label}` is stored under a new `USER_LOCATION` session state key. `radius_km` is enforced soft-side via the prompt (no routing API).
- Frontend collects the location via Nominatim (browser geolocation, ZIP/city lookup, or a saved home location on the User row); the server only sees the resolved coords.

### Trade-offs
**Benefits:**
- Original two-phase flow untouched — no regressions in the travel mode.
- Reuses the validated researcher/formatter pattern; no new model architecture risk.
- Single endpoint = single quota class (counts toward `discover_count`); no schema change needed for accounting.

**Costs:**
- A second top-level endpoint to maintain alongside `discover` + `compose`.
- Radius enforcement is LLM-side only (no routing/distance API), so very sparse rural locations may yield fewer-than-ideal results. Acceptable for v1.

---

## 14. Book Recommendation Agent (On-Demand, Single-Agent, Server-Stamped Chip)

### Context

After generating a travel itinerary based on a book, readers often want to know what to read next — books set in the same destination, books with similar themes, or other works by the same author. This feature adds on-demand book recommendations triggered by clicking a "Find books like this" chip in the UI.

### Decision

**Two-stage researcher → formatter pipeline:** Mirrors the expansion and local-atmosphere flows. ADK's `LlmAgent` forbids combining `tools=[...]` with `output_schema=...` on the same agent (the model can either reply with structured output OR call tools, not both). The researcher uses `google_search` to find candidate books and capture their facts; the formatter has no tools and applies `output_schema=BookRecommendationsResult` to produce exactly 5 balanced entries. Even though books are well-known LLM entities, web search is essential for fresh recommendations and accurate metadata, so the second stage is necessary.

**Server-stamped chip (not LLM-generated):** The "Find books like this" chip is created deterministically by the executor after composition (`_build_book_recommendation_chip`) — not by the LLM. The chip dict is stored in session state under `BOOK_RECOMMENDATION_CHIP` (and its UUID under `BOOK_RECOMMENDATION_CHIP_ID`), and surfaced as a dedicated `book_recommendation_chip` field on the `itinerary` and `expansion` SSE events (separate from `suggestions[]`, which is reserved for expansion chips). The `/recommend-books` endpoint validates the incoming `action_id` against the stored id. This eliminates LLM flake risk and provides clean routing: expansion chips go to `/expand`; the books chip goes to `/recommend-books`.

**Separate lock and counter from expansion:** `BOOK_RECS_IN_PROGRESS` and `BOOK_RECOMMENDATION_COUNT` are distinct from expansion's equivalents, allowing concurrent expand + recommend-books without false conflicts.

**No follow-up chips:** Book recommendations are a terminal action. The hard cap is 5 requests per session.

### Files Affected

- `agents/book_recommendation_agent.py`, `agents/orchestrator.py`, `agents/prompts/v2.json`, `agents/prompts.py`
- `models/book.py` — `BookRecommendation`, `BookRecommendationsResult`
- `core/events.py`, `core/session_state.py`, `core/extraction.py`, `core/executor.py`
- `api/models.py`, `api/streaming.py`, `api/routes.py` — `POST /api/v1/itinerary/{job_id}/recommend-books`

### Trade-offs

**Benefits:** Zero LLM flake for chip routing; researcher → formatter split satisfies ADK's "tools XOR output_schema" constraint while preserving structured output; save infrastructure requires no changes; independent lock allows concurrency with expansion.

**Costs:** New endpoint to maintain; image_url may be null (covers resolved by frontend); two LLM hops per recommendation request (consistent with expansion/local-atmosphere flows).

---

## 15. Persistent, Content-Versioned Discovery Result Cache (2026-06 → 07-01)

### Decision
Cache Discovery results in a **persistent, SQLite-backed `diskcache`** store that survives restart/redeploy, keyed with a **content fingerprint** so code changes self-invalidate the cache.

### Implementation
- `core/cache.py` + `core/disk_cache.py`; config `CACHE_ENABLED` (default **true** — a missing env var degrades to caching on, never a correctness bug), `CACHE_BACKEND` (`disk` = persistent SQLite on a docker volume, or in-memory), `CACHE_DIR`, `CACHE_TTL_SECONDS` (default **2592000 = 30 days** for journeys, Olga 2026-12-10; a prompt change still empties the cache through the version hash in the key), `CACHE_MAX_ENTRIES` (default **5000**). Place-to-book has its own TTLs: 30 days found, 1 h not-found. Effective config logged at boot.
- `core/cache_version.py` — `compute_cache_version()` hashes the model name plus the **source of the prompt/schema modules** (`_PROMPT_MODULES`, which includes `models.discovery`, `models.place_key`, `core.regions`). A model/prompt/schema change mints a new namespace; stale entries can never be served after a deploy that changed what a cached result means. **Prompt data (MYS-462):** the prompt JSON is data, not source, so `inspect.getsource()` can't see it; the fingerprint therefore also mixes in `agents.prompts.prompt_content_hash()` — a hash of the *active* `vN.json` file's content. A `CURRENT_PROMPT_VERSION` bump and an in-place JSON edit both flush the cache; editing an inactive version (e.g. `v1.json`) does not.

- Below this cache, ADR #52 keeps the researchers' answers under keys that a writing-prompt change does not move, so a flush here no longer means a new search.
- ADR #53: requests that arrive while a book is being researched share that run, and the key ignores author spellings and preferences that reach no prompt.

### Rationale
Discovery is the expensive phase (parallel LLM fan-out + search). Same book → same regions, so recomputing per request wastes tokens and seconds. An earlier `ENABLE_RESULT_CACHE` feature flag was removed — caching is core behavior, not an experiment. Content-fingerprinting removed the post-deploy "cache warmup / manual flush" ritual.

### Trade-offs
**Benefits:** repeat lookups return in milliseconds at zero token cost; persistence survives redeploys; self-invalidation makes deploys safe by construction.
**Costs:** a real-API integration test (`tests/integration/test_cache_real_api.py`) is needed to prove the seam; disk growth bounded by `CACHE_MAX_ENTRIES`/TTL.

---

## 16. Canonical Cross-Job `place_key` Identity (2026-07-15, MYS-435/MYS-460)

### Decision
Mint a canonical `"<cc>:<locality-slug>"` key (ISO-3166-1 alpha-2 country code + canonicalized principal locality) for every grounded region, emitted on the `regions` SSE payload, so the **same real place can be recognized across different book jobs** (combined "readaway" journeys).

### Implementation
- `models/place_key.py` (~650 lines: ISO table, transliteration, slug hardening) — minting only through the ONE checked seam `mint_checked_place_key()`, which enforces locality-matches-cities and country self-consistency.
- `core/regions.py` — `enrich_region_analysis()` stamps `place_key` (and `admin_area`) onto each region; `models/discovery.py` — `RegionOption.place_key`.
- Deliberately **never** derived from `region_id` (a per-response ordinal) or `region_name` (prose). If the checked mint can't be confident it returns `None`: the asymmetry is "a missed combine, never a wrong one."
- The minting modules are part of the cache-version fingerprint (ADR #15), so the persistent cache could not serve keyless/legacy regions after this landed.

### Rationale
Combining two books' journeys needs a place identity to intersect on; nothing existing was stable across jobs. Frontend-side name matching would guess; a wrong merge is worse than no merge.

---

## 17. Harness-First CI: Hash-Locked Deps, Coverage Ratchet, Audit Gate, ADK Pin (2026-07-17; pin 2026-06-18)

### Decision
Make "done" mechanical (per team engineering-standards): reproducible dependencies, a coverage floor that only ratchets up, a strict vulnerability gate, and a guarded major-version pin — all wired to fail CI, not to report.

### Implementation
- **Hash-locked deps:** `requirements.lock` / `requirements-dev.lock` from `uv pip compile --universal --generate-hashes`; the unit workflow (`codex.yml`) installs `--require-hashes` and fails if `make lock` would change the committed lock. `integration-tests.yml` installs from the same dev lock as of the ADK 2 lift (the previously documented live-resolution gap bit exactly as predicted: a fresh resolve drifted httpx/vcrpy and broke VCR replay with a method-case mismatch the locked env couldn't reproduce).
- **Coverage ratchet:** `fail_under = 74` in `pyproject.toml` (76% baseline; bare `--cov` honoring `[tool.coverage.run]`). Ratchet, not target — raise, never lower.
- **Audit gate:** `pip-audit --strict --require-hashes` on the prod lock; ignores are inline with justification + ticket.
- **ADK pin:** `google-adk[db]>=2.12.0,<2.13` in `pyproject.toml` (2026-10, storyland-ai-private#60: lifted from `>=2.4.0,<3` on 2.5.0; the `<2.13` hold is because 2.13 switches telemetry to the OTel GenAI v2 schema and drops the `call_llm` span that Ops Watch's `langfuse_health.py` reads — lift it once that script moves, or set `ADK_TELEMETRY_SCHEMA_VERSION_OPT_IN=otel_semconv_1_36`) + a CI guard asserting the **locked** resolution stays 2.x (prevents a non-reproducible jump to the next major). Historical: this was `google-adk[eval]>=1.33.0,<2` guarded at 1.x until the ADK 2 lift (ADR #23), which moved the pin one major and swapped the extra — `[db]` restores the `DatabaseSessionService` deps that are no longer core on 2.x, and nothing imports `google.adk.evaluation`. The mechanism is unchanged: the guard tracks the tested major, it does not forbid a particular one.

### Rationale
The agent (and everyone else) is only as autonomous as the definition of "done" is mechanical; a green build must mean tests passed, coverage didn't regress, deps are exactly what was reviewed, and no known-vulnerable package ships.

---

## 18. Sentry Error Tracking with Privacy Hardening (2026-07-17/18, MYS-541/543)

### Decision
Env-gated Sentry for the API — performance tracing **off** by default, logs and metrics **opt-out** (on unless disabled), with aggressive scrubbing, because agent runs are already traced in Langfuse and our payloads carry user reading taste and location data. Setting only `SENTRY_DSN` ships exceptions **plus INFO+ logs plus metrics**; set `SENTRY_ENABLE_LOGS=false` / `SENTRY_ENABLE_METRICS=false` for a genuinely errors-only posture.

### Implementation
- `api/sentry.py`, gated on `SENTRY_DSN`; `common/logging.py` bridges structlog → Sentry (INFO+ as Logs, auto-counted `log.events` metrics) — both default **on** (`SENTRY_ENABLE_LOGS`/`SENTRY_ENABLE_METRICS` default `true`). Release tagging via `SENTRY_RELEASE` (deployed SHA).
- Performance tracing off by default: `traces_sample_rate` resolves to `None` (not `0.0`) so inbound trace headers that would bypass scrubbers aren't honored.
- Privacy: `send_default_pii=False`, `max_request_body_size="never"`, `include_local_variables=False` (frame locals hold prompts, taste context, lat/lng), URL query-string scrubbing across events/logs/breadcrumbs/spans, health-probe noise dropped.
- **Addendum (2026-11-10, ai-private#74): the scrub backstop.** Behind the per-key rules, `tests/unit/test_sentry_scrub_backstop.py` runs events captured from the real SDK + app + google-genai client (`scripts/capture_sentry_fixtures.py`: synthetic local run, Gemini stubbed in-process; re-run after a sentry-sdk or google-genai bump) through the hooks `init_sentry()` wires and walks every string at any depth, failing on anything that looks like a query (`?`/`#` tail or a bare `k=v`). Its first run found HTTPX breadcrumbs carrying `data['http.query']`; breadcrumb data now gets the same record rules as span data (query-named keys dropped).
- **Addendum (2026-11-20, ai-private#77): request headers.** `send_default_pii=False` drops only the SDK's fixed header list and its `EventScrubber` matches whole key names, so backend-forwarded transactions carried `x-internal-secret` and `x-user-id` in `request.headers`. `_scrub_event` now drops any request header whose name contains `secret|token|key|auth|session|cookie` (case-insensitive) plus `x-user-id`, from a dict or a pair list, and the same names as `http.request|response.header.*` span/trace attributes. The backstop has a second property: no such header name survives anywhere in a captured event (red on `transaction_status_request.json` before the fix).
- **Addendum (2026-12-25, ai-private#18): the error path is filtered like every other.** `logger.error` used to attach every field to the event, and nearly every error site passes `error=str(e)`, which can hold a keyed URL or what a reader typed. Both paths now go through one filter in `common/logging.py`: listed fields leave the process, and the others leave only their names (`redacted_keys`). An error always carries its `error_type`. As a second lock, `_scrub_event` cuts the query string from every context and from the exception's own message. That message is otherwise sent as it is, so an exception that quotes reader text still carries it.

### Rationale
We need to see production exceptions without shipping user data to a third party; Langfuse owns the "what did the agents do" question, Sentry only the "what broke" question.

---

## 19. Single-Box Deployment via G5-Gated Manual Workflow (2026-06-24 → 07-02)

### Decision
Decommission ECR-build/ECS-deploy; production is a **single self-hosted Lightsail box** running docker compose, deployed only through a founder-gated manual workflow.

### Implementation
- `.github/workflows/deploy-ai-prod.yml` — `workflow_dispatch`-only, paused on the `production` GitHub Environment for required-reviewer approval (that pause **is** the G5 gate), then a reusable SSH-deploy workflow.
- Hardening: just-in-time SSH via OIDC — port 22 opens only during a deploy and closes after (fully closed at rest); `rsync --delete` so removals/rollbacks reach the box; on-box `.env.prod` excluded from rsync. `Dockerfile`: non-root, HEALTHCHECK, digest-pinned base.
- CI (`.github/workflows/ci-cd.yml`) compiles and tests; it never deploys.

### Rationale
One small product, one box: ECS added cost and indirection without capacity needs. The founder gate keeps deploys a deliberate act; JIT SSH removes the standing attack surface a always-open management port is.

---

## 20. Place→Book Reverse Routing + Server-Derived Grounding (2026-06-19 → 06-22)

### Decision
Add an isolated, gateway-internal capability that routes a **place back to books** (the reverse of the main flow), and derive grounding labels **server-side** rather than trusting the model's self-report.

### Implementation
- `core/place_to_book.py` + `models/place_to_book.py` + `agents/place_to_book_agent.py`, exposed as its own endpoint; follows the researcher→formatter pattern (ADR #2); dedicated eval runner `evaluation/tools/run_place_to_book_eval.py`.
- Grounding: `CityStop` gained `match_type` (`literal | historical | thematic | vibe`) and `grounding_source`; `match_type` is **derived server-side** so ungrounded literal/historical claims get downgraded regardless of what the model asserts about itself.

### Rationale
"What should I read for this place?" is the inverse product question and shares the anti-hallucination machinery. The model grading its own grounding is exactly the "uncomputed claim" class the team bans in UI copy — so the server computes it.

---

## 21. API Abuse + Operational Hardening (grouped; 2026-06-23 → 07-17)

Five smaller decisions, recorded together:

- **Rate limiting + concurrency cap** (2026-06-23): per-identity request rate limit and in-flight concurrency cap on discovery endpoints (`api/ratelimit.py`); input-size bounds return 422 **before** any Gemini tokens are spent.
- **Bounded session retention** (2026-06-24): a periodic retention sweep (`services/session_retention.py`) bounds the in-memory/SQLite session store — extends ADR #6, which predates it.
- **Recommendation-tone guardrail** (2026-06-28): rec explanations are fit-only and never grade the reader (`core/guardrails/tone_guardrail.py`).
- **Reader clarity rules** (2026-11-22): `READER_CLARITY_RULES` in `agents/prompts.py` is appended by `load_prompts()` to the same explanation agents plus `city_formatter` and `landmark_formatter` (the one-line "connection" text). It tells the model to state the book↔place link first, name the actors, avoid noun stacks and invented verbs, keep every hedge, and add nothing the research does not support. It lives in `agents.prompts` so the discovery cache fingerprint flushes on any edit; the place→book cache prefix moved to `place2book:v2:` for the same reason.
- **Langfuse per-branch scoping** (2026-07-17, MYS-398): generation/agent-stack/span state is scoped **per ParallelAgent branch** (`_branch_key()` in `plugins/langfuse_plugin.py`) — per-request plugin instances (ADR #8) were not enough under the ADR #3 parallel fan-out.
- **Langfuse run I/O lives on the root observation** (2026-11-04, supersedes MYS-788's trace-level write): Langfuse v4 is observations-first and removes trace-level I/O, so the plugin no longer calls the deprecated `set_trace_io()`. `plugins/langfuse_plugin.py` writes the user message and the run's final-response text to its root observation (last event where `is_final_response()` is true, the same rule as `core/run_harness.py`), falling back to `{"status": "completed"}` when the run produced no final text.

---

## 22. Shared Run Harness (Single ADK-Facing Scaffold for All Flows) (2026-07-19)

### Context

By mid-2026 `core/executor.py` had grown to ~1,700 lines: five endpoint flows (`discover`, `compose`, `local_atmosphere`, `expand`, `recommend_books`) plus the place→book resolver each carried a near-identical copy of the same scaffolding — Runner construction, the event-drain loop with agent→progress mapping, researcher-text capture, final-response tracking, the workflow timeout, and a four-branch `TimeoutError` / `CancelledError` / `Exception` boundary ending in `WorkflowError` + `WorkflowComplete`. Every new flow copy-pasted ~150 lines, and any change to how we drive ADK (e.g. the planned ADK 2.x migration) had to be applied and verified six times.

### Decision

Extract the ADK-facing scaffolding into `core/run_harness.py` as four small primitives, leaving all business logic (guards, caching, merging, grounding filters) in the flows:

- **`pump_events(runner, ...)`** — drains `runner.run_async`, yields at most one `ProgressEvent` per agent (from a per-flow `agent_steps` map), and optionally fills a **`RunCapture`** with per-author text (grounding post-validation input) and the final response.
- **`run_guarded(body, GuardSpec)`** — wraps a flow body (an async generator) in the workflow timeout and the shared exception boundary. `GuardSpec` parameterizes the per-flow differences that MUST stay different: cleanup policy (`expand`'s exception path clears the lock but does *not* mark the session failed, while its timeout path does both), timeout message, and an optional `map_exception` hook that classifies TaskGroup/generic failures into client-safe typed errors via `classify_discovery_failure` (MYS-400, 2026-07-26: wired into all five flows through a shared `_map_phase_exception` helper — originally only `discover` set it, so the other four leaked a raw `str(e)`/`ExceptionGroup` string to the client).
- **`collect_token_usage(plugin)`** / **`error_events(...)`** — the token-usage close-out and the standard `WorkflowError` + `WorkflowComplete` terminal pair.

Runner **construction** deliberately stays in the calling module (`WorkflowExecutor._build_runner` resolves the module-level `Runner` name at call time), preserving the historical test seams — unit tests keep monkeypatching `core.executor.Runner` / `core.place_to_book.Runner` unchanged.

The timeout context wraps the *iteration* of the body, so consumer time (a slow SSE client between events) still counts against the workflow timeout — identical to the historical inline placement.

### Files Affected

- `core/run_harness.py` (new), `core/executor.py` (flows rewritten on the harness), `core/place_to_book.py` (pump + shared `_normalize_text` from `core/extraction.py`)
- `tests/unit/test_run_harness.py` (harness contract), `tests/unit/test_golden_stream.py` (SSE wire-contract snapshot for discover→compose — the migration safety net)

Note: the grounding *filters* in `core/extraction.py` and `core/place_to_book.py` remain intentionally separate — they have different fail-open contracts (all-dropped is a valid honest not-found for place→book, but a fail-open trigger for book recommendations).

### Trade-offs

**Benefits:** One place to change how we drive ADK (the prerequisite for the ADK 2.x migration); a new flow needs ~30 lines of scaffold instead of ~150; the error-cleanup policy of each flow is now explicit data (`GuardSpec`) instead of five hand-maintained try/except blocks; behavior-frozen — the full pre-existing unit suite passed unmodified.

**Costs:** Flow bodies are nested async generators (one more level of indirection when reading a single flow top-to-bottom); per-flow error policy lives in a spec object rather than inline try/except, so a reader must know the harness contract.

---

## 23. ADK 2.x Migration (Template-First, Graph Runtime Deferred to a Follow-Up PR) (2026-07-19)

### Context

The service ran on `google-adk 1.x` (pinned `<2`) for eight months. ADK 2.0 (GA 2026-05) replaced the hierarchical agent executor with a graph-based workflow runtime and shipped breaking changes (incompatible session schema, removed `Gemini.api_key`, `[db]` extra required for `DatabaseSessionService`). The `<2` cap had two growing costs: five starlette CVE pip-audit ignores (ADK 1.x capped `starlette<1`) and a private-attribute coupling in the Langfuse plugin.

### Decision

Migrate in stages, eval-gated against a two-run pre-migration baseline (storyland_eval pooled avg ≈4.33/5, books_v1 pooled ≈3.14/5 on `gemini-2.5-flash-lite`; gates calibrated to measured judge noise — ±0.17 and ±0.40 respectively — not a flat percentage):

1. **PR 1 — run harness** (ADR #22): all ADK-facing scaffolding behind one seam, behavior-frozen.
2. **PR 2 — this lift**: `google-adk[db]>=2.4.0,<3` on the still-supported `SequentialAgent`/`ParallelAgent` template workflows (deprecated in 2.x but functional), so the dependency jump and the orchestration rewrite are separately bisectable. Model stays pinned to `gemini-2.5-flash-lite` so eval deltas are attributable to ADK alone. Gate result: PASS (storyland_eval 4.33 — dead-on baseline; books_v1 3.20 — above baseline; per-generation usage audit: 216/216 generations on both sides with non-zero recorded usage).
3. **PR 3 — graph rewrite** (follow-up): re-express the workflows on `google.adk.workflow` (`Workflow`/`Node`/`Edge`), keeping the two-endpoint HTTP contract. Native HITL pause/resume is deliberately deferred — the discover→select→compose split stays as-is.
4. **PR 4 — model upgrade** (follow-up): single `gemini-3-flash` + cassette re-record.
   **Outcome (2026-07, PR #228):** shipped as **`gemini-3.1-flash-lite`** ($0.25/$1.50 per 1M tok), not `gemini-3-flash` — the like-for-like modern replacement for the deprecated 2.x lite tier, chosen over the pricier 3-flash/3.5-flash tiers; eval-gated with the both-shapes gating (see `DEFAULT_MODEL_NAME` in `common/config.py`). The eval **judge** deliberately stayed on `gemini-2.5-flash-lite` (`evaluation/tools/llm_scorer.py`) so scores remained comparable across system-model lifts. **Superseded 2026-08-09 (MYS-825):** the 2.5 line began returning 404 "no longer available" on this key, so the judge is now the pinned `_DEFAULT_JUDGE_MODEL` in that file — comparability across the re-pin is bounded by the calibration run recorded in `evaluation/calibration/`, not assumed. **2026-08-25 (MYS-666):** the CI `MODEL_NAME` injections were the third place the retired generation was spelled and were not covered by either fix; they now sit in the same family as `DEFAULT_MODEL_NAME`, asserted by `tests/unit/test_eval_shapes.py`. *Prod drift note (observed 2026-07-20 via Langfuse, `production` env):* the deployed box's `.env.prod` pins `MODEL_NAME=gemini-3.1-flash-lite-preview` — the preview alias, presumably set before the stable alias existed. Deploys never rewrite `.env.prod`, so aligning prod to the stable `gemini-3.1-flash-lite` requires editing that file on the box. (Cost tracking is unaffected: the pricing lookup matches by substring, so the `-preview` alias bills at 3.1-flash-lite rates.)

**Key 2.x facts this migration verified against the real package** (spike, `google-adk==2.4.0`/`2.5.0`):
- `tools` + `output_schema` may now coexist on one `LlmAgent` — ADR #2's researcher→formatter split is no longer *forced* by the framework. Collapsing pairs is a separate, eval-gated experiment; the anti-hallucination rationale stands until disproven per-pipeline.
- `Gemini(api_key=...)` is **silently dropped** on 2.x (pydantic ignores it; auth falls back to env) — the key must go through `client_kwargs={"api_key": ...}`. Both construction sites fixed.
- Session storage: **fresh DB at cutover** (default file renamed to `storyland_sessions_v2.db` so 2.x never opens a 1.x file). Jobs are minutes-long and the retention sweeper prunes anyway, so no data migration. The v-current schema keeps `sessions.update_time` and exposes the engine as `db_engine`, so the retention sweeper's raw-SQL prune still works — now proven by `tests/integration/test_session_retention_db.py` (previously the prune was fail-open and untested against a real store).
- The ADR #11 `append_event(state_delta)` persistence contract holds unchanged on both backends.
- All eight `LangfusePlugin` hooks survive; `CallbackContext.branch` is now **public**, removing the private `_invocation_context` coupling (kept only as a fallback). Token-usage extraction treats absent/None `usage_metadata` as missing (never a zero-token success) and logs a WARNING so cost tracking can't silently zero.
- ADK 2.x auto-retries a tool only when its exception propagates; `tools/preferences.py` deliberately stayed fail-open. (The `tools/` package was later deleted as dead code: its only consumer, `reader_profile_agent`, was removed in MYS-436.)
- starlette resolves to >=1.3 → the five PYSEC ignores were removed from `codex.yml` and `Makefile`; the CI pin guard (ADR #17) now asserts a 2.x resolution.
- `[eval]` extra dropped (nothing imports `google.adk.evaluation`); `[db]` + explicit `greenlet` added.

### Trade-offs

**Benefits:** supported dependency line; five CVE ignores retired; public-API-only plugin; per-stage bisectability with the golden-stream SSE snapshot + eval gates proving "no functionality broken."

**Costs:** template workflows emit deprecation warnings until PR 3; a fresh session DB drops in-flight jobs at the cutover deploy (accepted — deploy in a quiet window); cassettes may need one extra re-record if genai 2.x changed the wire surface before PR 4's planned re-record.

---

## 24. Graph-Runtime Orchestration + the Primary Flow Named `book_to_place` (2026-07-19)

### Context

PR 2 of the ADK migration (ADR #23) ran on the deprecated-but-functional `SequentialAgent`/`ParallelAgent` templates. Separately, the codebase had a naming asymmetry: the reverse direction was a named capability (`place_to_book`) while the primary direction — a book in, real places out — was the unnamed default ("the workflow"), which is why the harness had grown two dialects for driving the same runner.

### Decision

**All six workflows are explicit `google.adk.workflow.Workflow` graphs** built in `agents/orchestrator.py`; the `agents/create_*_agents` factories return plain `(researcher, formatter)` `LlmAgent` pairs and own NO composition. Zero template agents remain (asserted: constructing every workflow emits no Sequential/ParallelAgent deprecation warning). `Runner` is driven via `node=` (one seam: `_build_runner` in the executor and the resolver).

**The primary flow is named `book_to_place`**, the symmetric counterpart of `place_to_book`: phase workflows `book_to_place_discovery` and `book_to_place_composition` (factories `create_book_to_place_discovery_workflow` / `create_book_to_place_composition_workflow`). Executor methods keep their phase verbs (`discover`/`compose`) and the HTTP contract is byte-identical (golden-stream snapshot unchanged).

Discovery graph (the only non-linear one):

```
START → book_context_researcher → book_context_formatter
      → fan-out: city_r→city_f, landmark_r→landmark_f, author_r→author_f
      → JoinNode(discovery_join) → region_analyzer
```

The JoinNode is load-bearing: a plain node fires on ANY predecessor; region_analyzer must wait for ALL three branches.

**Graph semantics are pinned by tests, not assumed** (`tests/unit/test_graph_workflows.py` drives real Workflows through a real Runner with a scripted model): (1) downstream nodes see upstream responses in their request contents — the ADR #2 researcher→formatter contract; (2) `output_key` still writes session state — ADR #5; (3) events keep per-agent authorship — the progress-mapping contract; (4) JoinNode gates the fan-in to exactly one run after all branches. `tests/unit/test_agents.py` pins the graph shapes (edges, join, terminals).

Kept deliberately: the researcher/formatter split (ADK 2.x would allow tools + output_schema on one agent; collapsing is a separate eval-gated experiment), the ADR #11 `append_event` persistence pattern (verified compatible), the two-endpoint HITL facade (native pause/resume still deferred).

### Trade-offs

**Benefits:** off the deprecated path before removal; composition is explicit data (edges) instead of nested agent trees; dead progress-map entries for container agents removed; the primary capability is greppable by name; symmetric naming ends the "named reverse, unnamed default" asymmetry.

**Costs:** factory renames touch the executor's imports and monkeypatch targets (mechanical); Langfuse span hierarchy shows graph node names (dashboards keyed on `discovery_workflow_invocation` see `book_to_place_discovery_invocation` after this change).

---

## 25. Per-Session Lock for `expand()`/`recommend_books()` Concurrency Guards + Merge Re-validation (2026-07-26)

### Context

Tech Radar's AI review (2026-07-09, MYS-401) flagged that `expand()`'s and `recommend_books()`'s "already in progress" guards were check-then-set with an `await` boundary in between: each read `session.state` (a snapshot copy — `InMemorySessionService.get_session` returns `_copy_session(...)`, never a live reference) captured once near the top of the call, then later wrote the flag via a separate `append_event`. Two overlapping requests for the same `job_id` (a double-clicked suggestion chip, or an FE retry) could both read the flag `False` from their own independent snapshot before either's write landed — both proceed, double-billing Gemini, and whichever `append_event` lands last silently overwrites the other's merge (`expansion_count` ends up a lost update instead of the correct total). A second, independent finding on the same ticket: `expand()`'s itinerary merge mutates raw dicts and persists the result to `FINAL_ITINERARY` with no schema check, so a formatter quirk anywhere upstream (a stop missing a required field, an empty `cities` list) would silently persist a structurally-degraded itinerary that `/status` re-serves forever after. A third, low-severity finding: target-city selection for a suggestion chip used a plain substring test, so a trip city literally named "York" would match an `action_prompt` mentioning "New York".

### Decision

- **Atomic guard, single-snapshot admission (r4).** A per-`job_id` lock registry (`WorkflowExecutor._session_locks`) and `_get_session_lock(job_id)` serialize both guards. Every admission decision — job lookup, failed/not-ready state, the hard cap, `action_id` validity, and the in-progress flag itself — is made from **one** session snapshot fetched **while holding the lock**; there is no separate pre-lock read left to go stale. (r1–r3 iterated toward this: r1 added the lock but only re-fetched to check the flag; r2 wrapped that re-fetch in the SSE error envelope; r3 adopted the re-fetch for the merge base but still ran admission checks against the stale outer capture, which Codex correctly flagged as reopening the double-charge finding one line later.) In-process only: sufficient because this service runs a single uvicorn worker (`Dockerfile` has no `--workers`); a multi-process deployment would need a durable compare-and-set instead (the same coupling MYS-176/MYS-168/MYS-169 already flagged for this code path).
- **Bounded lock registry, eviction strictly before insertion (r4, re-owned r6).** `_session_locks` is an `OrderedDict`, not an unbounded `defaultdict`. `_get_session_lock` moves an entry to MRU on access and evicts least-recently-used, currently-unheld entries once the registry reaches `_SESSION_LOCK_REGISTRY_CAP` — never evicting a lock that's held or has a pending waiter, so a genuinely-overlapping second caller for the same `job_id` can never be handed a different `Lock` instance. r4's version ran eviction *after* inserting the new entry: usually harmless (a brand-new entry sorts last), but not structural — if every pre-existing entry happened to be held or waited-on at cap, the eviction loop would walk past all of them and delete the entry the same call had just created, handing the caller a `Lock` no longer in the registry. r6 reorders this: eviction now runs *before* the new entry is created, so it is never a candidate — the entry simply doesn't exist yet when eviction runs, independent of how many older entries are evictable. This is the fix Eng Lead review asked for after r5, framed as re-owning the guard rather than a sixth incremental patch (see PR discussion); no further hardening was layered onto this diff beyond it.
- **Merge re-validation.** Before `expand()` persists the merged `FINAL_ITINERARY`, it now runs the merge through `validate_trip_itinerary` (the same `TripItinerary.model_validate` helper `core/extraction.py` already uses elsewhere). On failure, the merge is **not** persisted — `FINAL_ITINERARY` stays whatever it already was, so `/status` keeps re-serving the last-known-good result instead of a newly-degraded one — and the client gets a typed `MergeValidationError` instead of a silently-corrupted success.
- **Word-boundary city match, hyphen-aware (r4).** `expand()`'s target-city scan uses `_matches_city_as_standalone_word(city_name, action_prompt, other_city_names)` — a regex word-boundary match that rejects a match only when the preceding word forms another trip city (not any capitalized word — r2). The boundary itself is plain `\w` adjacency, not `[\w-]` (r4): a hyphen already ends a word on its own, so a city immediately followed by a hyphenated compound ("Bath-based") is no longer misrouted to `cities[0]`. Moved to `core/extraction.py` (r4) so `_drop_suggestions_naming_removed_cities` (MYS-660) can call the exact same predicate `expand()` uses, instead of the plain substring test that used to let the two silently drift apart. Not a gazetteer; documented as a heuristic, tradeoffs included, in its own docstring.
- **Addendum (2026-11-30, ai-private#20): the stop/city guard covers expansions.** Composition already re-files a stop whose address names a different city on the same trip (`reconcile_stop_city_grouping`, MYS-660). An expansion used to merge its 3-5 places into its one `parent_city` unchecked. `expand()` now runs each NEW place through `refile_expansion_places` (the same `_find_reconciliation_target` test: own-city evidence wins, case and accents ignored, country-checked, no address or an off-trip city stays put). A re-filed place is saved under its own city in `FINAL_ITINERARY` and left out of `ExpansionReady.places` and the `EXPANSIONS` history entry, because the event carries one `parent_city` and the SSE contract stays unchanged. The reader does not see a re-filed place: web never reloads a journey from `/status` and saves the itinerary on screen, so the place is dropped from what the reader sees, saves and shares (the card allows "dropped, re-filed"). Sending it under its own city would change the SSE contract and is a separate card. Only new places are checked, so no city can be emptied here. Every move logs `stop_city_mismatch_refiled` with `path="expansion"` (composition moves now carry `path="composition"`), so the rate can be read per path.
- **Addendum (2026-12-09, ai-private#103): an expansion place in an off-trip city is dropped.** The re-file above can only send a place to a city that is on the trip. A place whose address named another city stayed under the expansion's city, because an off-trip name is "no signal" there (prod 2026-12-03: two Bogotá places and the town of Ciénaga filed under Aracataca). Two layers now. (1) Prompt v11: `expansion_researcher` and `expansion_formatter` ask for places in the parent city or within about 30 km, and leave out a place in another city even when it fits the request (films and series use the same text; `screen_v1.json` does not replace it). (2) Code, after the re-file: `drop_off_trip_expansion_places` drops a new place whose address names, as a whole comma segment, a city that this job's own discovery knows and that is not on the trip (`job_known_cities`: every region's cities from `region_analysis`, plus `city_discovery`). It reads the address the same way as the re-file: own-city evidence anywhere wins, the trailing country segment is the country, US state names never count, and a disagreeing country is not a match. An address that names no such city is kept, so an unknown off-trip town is still "no signal". Each drop logs `stop_city_mismatch_dropped` (`stop`, `filed_under`, `named_city`, `path="expansion"`). When every new place is dropped, the chip answers like an expansion that found nothing (an empty `ExpansionReady`). Composition does not change.
- **Addendum (2026-12-25, ai-private#16): the guard reads the city by its position in the address.** It used to try every comma segment as a city and needed a list of US states to undo the false hits, so a stop addressed "New York, New York, USA" could never leave Boston. `core/address_locality.py` now reads from the end: the country, then a state or province if there is one, then the city. A two-letter ending keeps both readings ("MA" is Massachusetts or Morocco), and a city must fit one of them. A city with a state's name counts only next to its own state, because there is also a Washington in Virginia. Own-city evidence anywhere in the address still wins, and an unclear address still moves nothing. A chip is dropped only when its text names the removed city, with a capital ("nice restaurants" is not Nice).
- **Addendum (2026-12-25, ai-private#17): the grounding check covers expansions.** A new place that claims `literal` or `historical` becomes `vibe`, and loses its `grounding_source` and `book_hook`, when no research names it: the same function as on the compose path. Two texts count as support: the job's discovery research, and the expansion researcher's own findings when it searched. What it wrote without a search counts for nothing, and with no discovery research either (a near-me journey) every strong claim is weakened. The check runs in `extract_expansion_from_state`, so a saved answer passes it like a fresh one. These are the paths that write stops into a journey, and the checks each one passes:

  | Path | Grounding check | Wrong-city check | Off-trip city |
  | -- | -- | -- | -- |
  | Compose, fresh or saved (`extract_itinerary_from_response`) | yes | yes | left where it is |
  | Book places put back after compose (`backfill_book_places`) | yes, it runs before the check | yes | only cities of the journey |
  | Near-me outing, fresh or saved (the same function) | no discovery research, so nothing to check against | yes | left where it is |
  | Expansion, fresh or saved (`_merge_expansion`) | yes, since this change | yes (ai-private#20) | dropped (ai-private#103) |
  | Text rewrite (`core/journey_rewrite.py`) | changes words only, never adds a stop | not needed | not needed |

### Files Affected

- `core/extraction.py` (`_matches_city_as_standalone_word` — moved here from `core/executor.py`, r4; `_drop_suggestions_naming_removed_cities` now calls it instead of a plain substring test)
- `core/executor.py` (`_session_locks` — now a bounded `OrderedDict` — + `_get_session_lock`/`_evict_stale_session_locks` on `WorkflowExecutor`; `expand()` and `recommend_books()` guards restructured to single-snapshot admission; `expand()`'s merge persist path)
- `tests/unit/test_executor_expansion_concurrency.py` (interleaving/merge-revalidation/word-boundary/hyphen/registry-bound cases)
- `tests/unit/test_core.py` (`_drop_suggestions_naming_removed_cities` cases proving it now agrees with `expand()`'s real resolution)

### Trade-offs

**Benefits:** no more double-billed Gemini calls or lost-update `expansion_count` on a double-clicked chip, including the delayed-replay-of-a-consumed-chip case; a degraded merge can never reach `/status`; a same-name-substring city mismatch is much rarer, including hyphenated-compound prompts; the lock registry no longer grows unbounded; the removed-city suggestion filter can no longer disagree with `expand()`'s own resolution.

**Costs:** the word-boundary heuristic is capitalization-dependent and can still mismatch on inconsistently-cased `action_prompt` text; a city that's the tail of a genuinely hyphenated proper noun ("Winston-Salem") can now match a bare search for the tail word alone (r4, documented in the helper's own docstring); the lock registry's eviction is best-effort LRU, not a hard guarantee, and relies on `asyncio.Lock`'s private `_waiters` attribute; if every existing entry is held/waited at cap, a newly-inserted entry can leave the registry one above `_SESSION_LOCK_REGISTRY_CAP` until a later call finds room to evict (r6) — an accepted, bounded, and rare relaxation, never a correctness issue.

---

## 26. Search-Grounding Receipts + Fail-Closed Discovery Enforcement (2026-08-12)

### Context

Researcher agents are configured with Gemini's built-in `google_search` and their prompts instruct them to use it — `city_researcher` carries an explicit "You MUST call google_search at least once" clause. Nothing verified that it happened. A researcher answering from model memory produced output structurally identical to a grounded one, and every downstream stage treated it as researched fact; one observed run returned an author site named `Personal Office`. Measured across the full evalset (18 cases, 72 researcher calls), **46% of researcher calls skipped search** — `book_context_researcher`, the first node in the chain, at 83%. The skipping is stochastic and near-universal, not an edge case tied to fictional settings (an earlier framing this ticket's own measurement refuted), and its root cause is the task framing in `build_discovery_prompt` (MYS-846): reframing the request as research drops the skip rate to 0/12, while appending an explicit search instruction to the real prompt moves nothing (6/12 either way).

### Decision

- **Receipts, not inference.** `LangfusePlugin` keeps a per-agent ledger written in `after_model_callback` *before* the Langfuse `enabled` gate, so grounding remains answerable on a deploy with no credentials. `searched_agents()` reports only agents **positively observed** calling `google_search`; `unsearched_agents()` is deliberately three-valued (an agent that never ran is not a skip); `observed_any()` reports whether the ledger saw anything at all. Receipts are read from **both** channels a response can carry them on — reading only `grounding_metadata` made every server-side-invocation agent read as "never searched".
- **Fail closed on unverified evidence, not on missing evidence.** Payload keys whose researcher produced no receipt are written to session state as `unverified_discovery` and excluded from `grounding_research_text`, so the existing `downgrade_ungrounded_match_types` guard stops finding evidence for them. The load-bearing asymmetry: an empty haystack means *"cannot prove anything ungrounded — change nothing"* on the local-atmosphere path, and *"nothing here can possibly be grounded — demote everything"* when discovery ran and every present payload is unverified. Both arrive at the guard identically, so the caller passes `all_discovery_unverified` to tell them apart. Without it the guard is weakest precisely when the run is least trustworthy.
- **An unobserved receipt is not a verification, and enforcement is scoped to the payloads that EXIST (r4).** The enforcement path originally asked `unsearched_agents()`, whose three-valued rule omits an agent the ledger never saw — so a researcher whose receipts were missed was left out of `unverified_discovery` and went on vouching for `literal`/`historical` claims, while the metric path (`searched_agents`, positive-only) already refused to call the same researcher grounded. Two paths, two answers, and the permissive one reached the user. The reconciliation is *not* to disqualify every **expected** payload — that would re-break the case the three-valued rule exists for — but every **present** one: a payload's existence is proof its researcher ran, and it is the only such proof available where the ledger being empty is the state under test. An agent that never ran contributes no payload and is untouched; an agent that ran and left no receipt is unverified, whether it skipped or the seam broke. Those two are indistinguishable from here and, for "may this vouch for a real place", identical.
- **"Everything was verified" is always a measurement, never an inference from an absence.** This shape had to be closed at three separate sites in one feature, and the third only surfaced in review round 3: the ledger (`searched_agents` is positive-only, because `total - len(unsearched)` reported a clean 4/4 on an empty ledger); the enforcement path (`observed_any()` + a `discovery_search_ledger_empty` warning, because a broken observation seam and a clean run both returned `[]`); and session state itself (`discovery_verification_ran`, because writing the verdict only `if unverified:` left a clean run and a run where the pass never happened byte-identical). **The verdict is therefore written unconditionally, empty list included, and the cache bundle replays it by type rather than truthiness** — an empty list is a verdict; a missing key is silence.
- **The trigger is documented rather than tightened.** `all_discovery_unverified` is true when *at least one* discovery payload is non-empty and every non-empty one is unverified — not, as earlier descriptions claimed, only when all four researchers skipped. Empty payloads filter out as absent and `all()` over one element is `True`, so a lone unsearched payload blanket-demotes the itinerary. That is correct: the lone payload is excluded from the haystack, so requiring the full researcher set would restore the fail-open at a different maximum.
- **Report, don't gate, in the eval.** Skips are near-universal today, so a hard eval gate would be red from day one and get switched off. `search_grounding` is reported beside the judge scores; the eval applies production's downgrade before scoring so it stops measuring claims the product would never ship.

**Addendum (2026-12-15, storyland-ai-private#150): a place researcher that did not search is asked once more.** On prod, the landmark researcher for The Great Gatsby (2013) wrote its search call out as text (`call:google:search{queries:[...]}`) and ran no search. The landmark formatter turned that text into two landmarks, this decision's guard rightly refused them, and on a film a `set_here` stop without evidence is removed, so the New York journey was empty. The discovery was cached, so every reader got the same result.

- `agents/search_retry.py` wraps the model of `city_researcher` and `landmark_researcher`. A response with no search receipt is requested once more: always when its text is a written-out search call, and for a film or series also when it answered from memory. Books keep their old behavior for answers from memory, because there an unverified place loses its label but stays in the journey.
- A film or series discovery whose `landmark_discovery` is unverified is neither stored in the Discovery cache nor served from it, so entries stored before this change are re-run.
- The guard itself is unchanged. If the second attempt does not search either, the payload is still unverified.
- Cost: one extra researcher call on the affected runs. The replaced response's tokens are not in the run's reported token usage.

**Addendum (2026-12-22, storyland-ai-private#7): the author and book-context researchers are asked once more too, for every kind of work.** Skipping depends on the model more than on the wording. With the same instruction, `city_researcher` skipped in 12 of 35 production book runs on `gemini-3.1-flash-lite-preview` and in 1 of 85 on `gemini-3.8-flash` with low thinking (12-04 to 12-21). Two earlier rewordings changed nothing. The author and book-context researchers stay on flash-lite and skipped in 19 of 120 and 13 of 122 runs.

- One retry, never a loop. It is cut off after `FACT_RETRY_SECONDS` (20 s) and the first answer stands. When the first request itself took longer than that, there is no retry.
- `book_context_researcher` is wrapped in the local-atmosphere flow as well.
- The answer carries how the retry ended (`searched`, `still_unsearched`, `failed`), and the Langfuse generation shows it as `metadata.search_retry`. The rate to watch is the share of these researchers with no search receipt.
- City and landmark keep the 2026-12-15 behavior: a book's answer from memory is not asked again there.

**Addendum (2026-12-25, storyland-ai-private#157): a refused search is asked once more, and a failed place search is not cached.** On 2026-12-15 Gemini refused the landmark answer for *The Name of the Rose* (`RECITATION`: too close to a published text), with no text and no search. The discovery ended as a success with one landmark, and the next run found five more. It was 1 of 34 landmark calls that day.

- `SearchRetryLlm` sends the same request once more when the answer is a `RECITATION` refusal with no text, for every researcher it wraps. A second refusal keeps the first answer. Other errors are not repeated here: 429 and 5xx have their own backoff (ADR #4), and a safety refusal would only repeat.
- When the city or the landmark researcher still ends in an error, the reader gets the thin discovery, but it is neither cached nor shared with readers who wait for the same book. The next reader's request searches again.
- Cost per affected book: at most one more researcher call for the retry. While the search stays refused, each new reader of that book pays for a full discovery, because nothing is cached.

### Files Affected

- `common/search_grounding.py` (new), `common/logging.py` (Sentry allowlist; query strings deliberately never forwarded — they embed the user-supplied book title)
- `plugins/langfuse_plugin.py` (the ledger), `core/place_to_book.py` (registers a `LangfusePlugin` so its researcher is not invisible to the ledger; see the 2026-08-24 update below for how it's credentialed)
- `core/session_state.py` (`unverified_discovery`, `all_discovery_unverified`, `discovery_verification_ran`), `core/extraction.py` (`evidence_disqualified`), `core/executor.py` (verdict write + cache replay; cache key `v2` → `v3`)
- `evaluation/tools/run_scheduled_eval.py`

### Trade-offs

**Benefits:** a claim the product cannot support is demoted rather than shipped at full confidence; the skip rate is measurable per researcher instead of invisible; the guard's blind spot at its own maximum is closed; a broken observation seam is now loud rather than indistinguishable from a clean run.

**Costs:** a user-visible downgrade — stops that would previously have read `literal`/`historical` now read `vibe` with no source whenever their supporting researcher skipped, which at today's 46% rate is a substantial fraction of stops; **a wholesale instrumentation fault (an ADK callback rename, or an agent renamed without `RESEARCHER_PAYLOAD_KEYS` following) now demotes every strong claim on every itinerary rather than silently passing unverified ones** — a deliberate choice of direction, since the alternative is asserting `literal` with a `grounding_source` for places nobody checked, with `discovery_search_ledger_empty` and `test_payload_map_covers_every_researcher` as the compensating controls; one bounded cold-cache window for the `v3` key bump; `search_grounding_absent` fires for every tool-less formatter (roughly half of all model calls) and is INFO-level noise a Sentry health pass must learn to ignore; the Sentry allowlist widening is per-key across the whole codebase, so generic keys (`kind`, `total`, `agent`) now forward from anywhere — namespacing them is deferred to its own card. This does **not** fix the skipping; MYS-846 owns the cause.

### Update (2026-08-24) — real Langfuse credentials on `/place-to-book`

This decision's original scope was narrower than "never trace this path": the
goal was the search-grounding receipts above, and building `LangfusePlugin`
with no credentials was the cheapest way to get `_log_search_grounding`
(which runs before the `enabled` gate) without also standing up full tracing,
which nobody had asked for at the time. `/place-to-book` was consequently the
only production endpoint with no real Langfuse trace, unlike
discover/compose/local-atmosphere (`WorkflowExecutor._create_langfuse_plugin`).

`PlaceToBookResolver` now takes the same `langfuse_secret_key` /
`langfuse_public_key` / `langfuse_host` triple `WorkflowExecutor` gets from
`Config`, threaded in by `api/dependencies.py`'s `get_place_to_book_resolver`,
and builds its `LangfusePlugin` with them in `_build_runner`. Direct
construction (tests / EVAL / a future BE call, per the resolver's own
docstring) still defaults to no credentials — the same credential-less,
`enabled=False` plugin this resolver always built — so nothing outside the
FastAPI app's own wiring changes behavior. The search-receipt invariant this
decision rests on (`_log_search_grounding` runs before the `enabled` gate) is
unaffected either way and stays pinned by
`test_the_observer_still_records_receipts_while_disabled` in
`tests/unit/test_place_to_book.py`.

Observability only — no LLM calls were added, so the production traffic-cost
delta is expected to be negligible, but flagged explicitly for whoever reviews
the PR rather than assumed.

---

## 27. Judge-Calibration Reads a UNION of the Legacy Runs API and the Experiments API (2026-08-20)

**Update 2026-11-04:** the legacy leg is removed (the "PR3" below). `collect_candidates` reads the Experiments API only, so runs written before the 2026-10-11 write migration no longer reach calibration. Text below records the decision as made.

### Context

Langfuse retires the legacy dataset-run endpoints on **2026-11-16**. The obvious sequencing — move the writes and the reads together — was argued for on real evidence: `GET /experiments` returns **zero** runs today, so a reads-only cutover finds nothing and calibration goes dark.

That argument rules out a *switch*, not a *union*. Every run is either legacy-written or experiment-written and never both, so reading both is total at every moment of the migration, and the read side can therefore land first and alone.

Building it surfaced the constraint that decides the shape: **`ExperimentItem` exposes no dataset-item id.** Its `experiment_item_id` is run-scoped by Langfuse's data model — one per dataset item *per experiment* — while `select_candidates` caps generations per case on `(dataset, item_id)` so one evalset case cannot crowd the pack. Fed run-scoped ids, that cap silently stops capping: same key name, same type, no error.

### Decision

The dataset-item id travels on the **root span's metadata as `eval_id`**, written by all four eval tools (three already did; `run_scheduled_eval.py` was the gap), and the experiment leg reads it back and **raises when it is absent**. It never falls back to `experiment_item_id`.

🔴 **Correction (2026-08-21).** This entry originally justified the raise with *"the population is empty: zero experiment runs exist, so a leg that raises on absence is raising on a bug, never on history."* A live probe on 2026-08-20 found **ten** pre-existing experiment runs. The premise was false, and it was the entire argument.

The raise stands, on a different and weaker footing: the runs the probe read do carry `eval_id`, but no one has asserted that over all ten. So it is safe by **loudness**, not by an empty population — a build that stops is recoverable; a green pack quietly missing a leg is not. The distinction matters because the two sentences have different failure modes, and only the second one is true.

🟢 **Probe returned 2026-08-21** (live Langfuse, read-only, zero spend): **54** experiment runs, **248** items, **0** missing `eval_id` — every one carried in `experiment_item_metadata`, and no run hit the page bound. The raise is now safe on evidence over the whole population rather than on loudness alone. ⚠️ The probe also established a fact the code depends on and could not have derived: the **request** spelling of the metadata groups is the camelCase enum (`itemMetadata`, `experimentMetadata`) while the **response** exposes snake_case attributes — sending the snake_case spelling is a 400. `_EVAL_ID_GROUP_REQUEST_FIELDS` names that mapping so a narrowing of `_EXPERIMENT_ITEM_FIELDS` reds a row instead of silently reading a group nobody asked for.

Two supporting choices:

- **`from_start_time` is required by the endpoint and is deliberately wide.** The legacy path applies no time window at all — it selects the newest *N* runs by count — so there is no existing window to derive a floor from, and a floor derived from the oldest kept legacy run is only safe while that leg is saturated. Both endpoints return time-descending and the same count is applied after the union, so a floor that is never later than anything cannot filter a candidate.
- **De-duplication keys on `trace_id`, not on run name.** The two APIs' id spaces are disjoint — the same partition that makes the union total — so a name is the only cross-API handle a *run* has, and it is the wrong one: two genuinely different runs sharing a name would lose one silently. A generation is one trace whichever endpoint described it.

Two decisions from review, both about what the leg does when the data is not what it expects:

- **The data-contract signal has its own class, `CalibrationDataError(LookupError)`.** The caller must re-raise our fail-closed signal while still degrading on a transport fault, and stating that guard over bare `LookupError` over-reaches badly: it is the base class of `KeyError` and `IndexError`, so any incidental container miss inside the langfuse SDK became indistinguishable from a malformed write and aborted the whole build. *A guard stated over a base class inherits every meaning that class already had.*
- **A paged read that hits its page bound with a cursor outstanding raises (`CalibrationTruncatedError`) rather than returning what it has.** The bound guarantees termination; it is not permission to answer a different question. The first version returned the first 2000 items silently — and a test asserted that truncation as correct, so the suite pinned it. Since 2026-12-25 the run list follows the same rule (`_experiment_runs`, ai-private#4): it read one page of 50 runs before.
- **A transport fault is scoped to the ONE run it happened on; a data-contract fault is not.** `_experiment_items` is split out so `collect_experiment_candidates` can skip a single unreadable run — naming it on stdout — and keep the runs already fetched, the way the legacy per-run loop always has. Previously one flaky read propagated out of the function and the caller's broad arm replaced the entire experiments leg with `[]`; after the legacy endpoint retires that dataset would contribute nothing. `CalibrationDataError` (and therefore `CalibrationTruncatedError`) is re-raised unchanged: *the scope of a degrade is a claim about the fault's subject, and a run-scoped catch must not acquire a dataset-scoped one.*
- **A per-run skip is only per-run if some other run succeeded (@el r4 FL-1, 2026-08-21).** The skip above discriminates on the exception *class*, and class cannot see whether a fault is run-scoped. A wrong or narrowed camelCase spelling in `_EXPERIMENT_ITEM_FIELDS` is a 400 on **every** request; so are an expired key, a revoked scope and a moved endpoint. Each arrives as a plain exception once per iteration, so every run was skipped and named, `run_lists` returned `[]`, and the pack was rebuilt from the legacy leg and reported as a success — *reaching exactly the state the bullet above argues the old behaviour was wrong for*, silently. `collect_experiment_candidates` now counts attempts and skips and raises `CalibrationDataError` when every attempted run was skipped; `attempted == 0` stays a legitimately empty leg, which is the state every dataset is in until PR2 moves the writes. ➡️ *The scope of a degrade is a claim about the fault's SUBJECT, and the subject is not readable from the type — it is readable from the outcome.*
- 🔴 **That rule was WITHDRAWN one round later, by its own author, and the correction is kept here rather than edited over (@el r5 ruling, 2026-08-22).** The sentence above is true; the predicate it asks for cannot express it. At `attempted == 1` there is no other run, so `skipped == attempted` is satisfied by **any** single failure and carries zero bits about systematicity — and `storyland_eval` with a monthly prefix routinely matches exactly one experiment, so n=1 is the middle of this distribution, not its tail. The counting rule therefore (a) turned an ordinary transient `list_items` failure into a build abort on the common case, and (b) **could not fire at n=1 on the 400 it was justified with**. ➡️ *An outcome-based discriminator inherits its population's SIZE as a hard bound on what it can distinguish* — the same error as citing a probe whose 248 items never took the branch, arriving from the other side.
- **So the fault is CLASSIFIED, primary, at every n.** An `ApiError` carrying a **4xx** raises `CalibrationDataError`: a bad `fields` spelling (400), an expired key (401), a revoked scope (403), a moved endpoint (404/405) are all the server stating that the *request* is wrong, and no retry and no sibling run makes that better. A **5xx**, a transport error, a timeout, or an `ApiError` with no status at all degrades to a per-run skip, regardless of count. ⚠️ **429 and 408 degrade despite being 4xx** — rate limiting and a request timeout are 4xx by number and transport-shaped by nature, and a monthly calibration that hits a rate limit must not abort the build. The classification is grounded against the pinned SDK, not against a double: langfuse raises *typed* subclasses (`UnauthorizedError`, `NotFoundError`, …) rather than bare `ApiError`s, so a row asserts that each one really does carry the fixed `status_code` the rule reads — a typed error that stopped setting it would degrade instead of raising, which is the failure direction that ships.
- **The count survives as a SECONDARY signal, gated at `attempted >= 2`.** It covers the one world classification misses: an endpoint that is genuinely down answers 5xx on every request, every run degrades correctly, and after 2026-11-16 the legacy leg is empty by construction — so the pack would go out thin and green. At `attempted >= 2` all-skipped is weak evidence, and weak evidence should still push a calibration pack fail-closed; at `attempted == 1` it is not evidence and must not fire.
- ⚠️ **Named residual, deliberately NOT fixed in PR1 (@el r5).** After this change a single transport failure at `attempted == 1` *does* yield a silently empty experiments leg. That is harmless today — the legacy leg is alive and carries everything — and it stops being harmless at **PR2**, when the writes move and the experiments leg becomes the only source. It is recorded on [MYS-909](https://linear.app/mystoryland/issue/MYS-909) as a required PR2 item, beside the run-level pagination item already parked there: *once the experiments leg is the sole source, a degraded leg must be distinguishable from an empty one at the caller, not just in the log.*
- **`root_span.update(metadata=…)` does NOT erase the `eval_id` written at span creation (Codex `r3834098109`, refuted 2026-08-22).** Codex read `run_scheduled_eval.py`'s four metadata updates and argued that Langfuse v4 keeps observation metadata in one OTel attribute, so each update replaces the mapping and drops this PR's `eval_id` — which would abort every calibration build that read such a run. Checked against the pinned SDK rather than reasoned about: `_flatten_and_serialize_metadata` emits one attribute **per key** (`langfuse.observation.metadata.<key>`) for a dict, and `set_attributes` merges by key, so an update naming `current_phase` cannot touch `eval_id`. ⚠️ The probe recorded above (54 runs / 248 items / 0 missing `eval_id`) could **not** have caught this either way: all three sibling writers pass only `input`/`output` to `root_span.update`, never `metadata`, so no run in that population exercised the path — `run_scheduled_eval.py` is the first writer that does. The claim therefore rests on the SDK's flattening and nothing else, so `TestSymbolPresence` now asserts it: a langfuse bump that serialises the dict whole reds there instead of dropping `eval_id` silently on the one writer that matters.

- **🔴 The systematic/transient classifier lives at the LEG'S CHOKE POINT, not only in the per-run loop (r6 FL-1, Codex `r3836481943`, 2026-08-22).** The r5 rule — a 4xx `ApiError` is evidence about the *request* and aborts, anything else degrades, with 429/408 carved out — went in at `list_items` inside the per-run loop. But the faults its own rationale names (expired key 401, revoked scope 403, endpoint moved 404/405) never reach `list_items`: they arrive at the leg's **first** call, `experiments.list`, or at `resolve_dataset_id`'s `datasets.get` before it. Both are outside the loop, so an `ApiError` there fell to `collect_candidates`'s broad `except` and emptied the whole leg behind a warning — and once the legacy leg retires on Nov 16 that is a green build with an empty pack, i.e. this ADR's own failure one call site above its fix. The classification now runs in that broad arm, which is the single funnel for `resolve_dataset_id`, `experiments.list`, the per-run loop and any call added to the leg later; the in-loop check stays, because it does a different job (scoping a degrade to one run and feeding the `attempted >= 2` count rule). ➡️ *A rule installed at the site where a fault was OBSERVED does not cover the site where it ENTERS* — so the boundary the rule is stated over is the leg, not the loop.

- **🔴 The count's population is the CLASSIFIER'S OWN LEFTOVERS, not every skip (r7 FL-1, Codex `r3837185006`, 2026-08-23).** The two rules above collided at the exact case one of them was written for. `_experiment_fault_is_systematic` carves out 429/408 and returns *degrade*; the `attempted >= 2 and skipped == attempted` guard then counted those same skips and raised — so a dataset with two matching experiments, every `list_items` call rate-limited, aborted the build. And rate limiting is precisely the fault that does **not** politely hit one request in three: it persists across consecutive requests, which is why 429 is in the carve-out at all. ➡️ *Two rules over the same population, one classifying and one counting, do not compose — the counter re-decides what the classifier already decided, without the evidence the classifier used.* The count now ranges over `countable_skips`: skips whose cause the classifier did **not** positively name retry-able (5xx, no status, non-`ApiError`), which is exactly the world it was kept for. One classification feeding one count over its own result. Two consequences worth stating: a **mixed** window (one 429, one 503) does not abort, because the guard requires every attempted run to have failed for a countable reason; and the carve-out is deliberately **narrow** — writing it as `not _experiment_fault_is_systematic(e)` would empty the counter entirely while reading like a narrowing, so a row refuses that shape.

### Consequences

The read is additive, flagless and revertible, and it is correct before, during and after the write migration (PR2) and after the legacy leg is removed (PR3). The cost is that calibration now depends on a metadata key rather than a first-class API field, and that dependence is enforced by a raise rather than a degradation — a missing `eval_id` stops the pack instead of quietly skewing it.

## 28. Eval Dataset Runs Are Written as EXPERIMENTS, via OTel Span Attributes (2026-08-24)

### Context

ADR #27 migrated the calibration READ to a union of the legacy runs API and the Experiments API. The write half never moved: all four eval tools recorded a run with `langfuse.api.dataset_run_items.create(...)`, the deprecated `POST /dataset-run-items`, retired **2026-11-16** — six days after launch. `GET /experiments` returned zero runs created that way, so the experiments leg of #27's union had never been exercised against data this repo produced: *a union over an empty leg reads exactly like a union that works.*

### Decision

Each eval tool marks its per-item root span as an experiment item by setting Langfuse's OTel attributes directly, through one shared helper (`evaluation/tools/experiment_run.py`). The legacy write is gone from this repo.

**Why not `dataset.run_experiment(...)`, the obvious replacement.** At the pinned `langfuse==4.14.0` the SDK's own experiment runner reaches `self.api.dataset_run_items.create` for every dataset-backed item — as `asyncio.to_thread(that_method, …)`, so it is invoked while never appearing in call position. Adopting it would have moved the retired write one layer down, out of this repo and out of the guard's reach, and the acceptance criterion ("no remaining references") would have gone green over a codebase that still wrote through the endpoint being retired. ➡️ *A guard over our own source is a claim about our source, not about the call.* The third option, `propagate_attributes()`, has no experiment parameter in its public signature.

**The identity is minted here, and that is the load-bearing change.** In the SDK the experiment id IS the legacy write's return value (`experiment_id = dataset_run_id or fallback`). Without that call we derive a stable 16-hex id ourselves — derived, not random, because every item of a run must land on the same experiment and a retried run would otherwise split into two half-populations, neither visibly wrong.

🔴 **The derivation is scoped to `(dataset_id, dataset_name, run_name)`, not to the run name alone** — a correction to the first version of this module, found in review. `run_evaluation_on_dataset` is called once per dataset in a loop and builds `eval_run_{YYYYmmdd_HHMMSS}_{version}`: second resolution, no dataset in the string. Two datasets whose evaluation starts inside the same second share a run name, and a name-derived id would have grouped their items into one experiment carrying two dataset ids — a merge that looks like one healthy run. The legacy write never had this exposure because it never minted an identity: `dataset_run_items.create` passed `dataset_item_id`, so the backend scoped the run to that item's dataset. ➡️ *An id whose uniqueness rests on wall-clock resolution is a claim about timing, not about identity.* The components are joined with `\x1f` so the hash is injective at the boundary, and both scope arguments are required rather than defaulted so a future call site cannot fall back to the name-only identity silently.

⚠️ **Deliberately not fixed: a per-execution nonce.** Two concurrent invocations sharing a run name *and* a dataset still converge on one experiment. That is not a regression — the legacy write behaved the same way — and no derivation can fix it, because a retry and a concurrent twin present identical inputs. Separating them means making the run *name* unique across the four tools; a naming change, on its own ticket.

**`eval_id` goes in the ITEM metadata specifically.** ADR #27's reader recovers the dataset-item id from `experiment_item_metadata` (the group the 2026-08-20 live probe observed) and *raises* when it is absent. The tools' existing `metadata=` lands in TRACE metadata — a different group — so a write that looked correct would abort every calibration build. A row drives our attributes through the real reader.

### Files Affected

- `evaluation/tools/experiment_run.py` (new) — the attribute keys, the dataset-scoped run-id derivation, `link_experiment_item()`.
- `evaluation/tools/run_scheduled_eval.py`, `run_local_atmosphere_eval.py`, `run_place_to_book_eval.py`, `run_expansion_eval.py` — the `finally:` block, unchanged in position: a case that raised is a case that RAN, and dropping it would make a failing evalset look smaller rather than worse.
- `tests/unit/test_experiment_run.py` — key/SDK pinning, the identity properties (stability, dataset separation, join injectivity), the read-side round trip, the live-SDK accessor rows (a real span, exported in memory), and two class guards: no file in the tree calls the retired endpoint, and every call site names its dataset and its run description.

### Trade-offs

- The attribute keys are our literals, so an SDK rename would stop linking silently. Paid for by rows asserting every key against the installed SDK — chosen over importing `langfuse._client.attributes`, whose reorganisation would crash an eval mid-run with spend already committed.
- Eval traces move into the `sdk-experiment` environment (the SDK forces it wherever the root-observation attribute is present). Any saved Langfuse view filtered on the old environment stops showing eval runs.
- The dataset scope is enforced twice, because once is not enough: the signature makes it a `TypeError`, but the four call sites live in `finally:` blocks inside async loops that no unit test executes, so the first machine to notice a forgotten argument would be the runner, mid-eval, with spend committed. An AST row reads the call sites without running them. ➡️ *A required argument is checked at the call, and a call nobody executes is not checked at all.*
- The class guard parses rather than greps, and matches the ATTRIBUTE rather than the call: prose naming the retired endpoint (this ADR, the module docstring) is not a reference, while `to_thread(method, …)` is. ➡️ *A function can be invoked without ever being the callee.*
- **The write goes through `span._otel_span`, a PRIVATE SDK attribute, and there is no public alternative** — a decision, not an omission. `LangfuseObservationWrapper.update()` carries no parameter for raw attributes, and its `**kwargs` are documented as ignored, so the public call *succeeds and writes nothing*: the failure mode of preferring it is silence, not an error. The accessor gets the same protection the keys get — rows that build a REAL span from the installed SDK, export it to an in-memory exporter, and assert the attributes land on the exported span. Verified by renaming `_otel_span` inside the installed package: those rows red, and every fake-backed row in the file stays green. ➡️ *A test that defines the shape it depends on cannot report that the shape changed.*
- **`run_description` survives the endpoint that used to carry it.** All four tools passed a human-readable description to `dataset_run_items.create`; the SDK exposes `langfuse.experiment.description`, so it is set rather than dropped. It is optional where the dataset scope is required: a missing scope merges two datasets invisibly, a missing description is a blank label anyone can see. The drop-class is closed by the AST reader instead — extended one keyword, so a writer that stops sending one reds in CI. ➡️ *A parameter deleted alongside the call it fed disappears from the diff and reappears as a blank field in a dashboard.*

### Consequences

**Verified 2026-11-04:** a read-only live run of `collect_candidates` found the self-minted experiments joined to `books_v1` and `storyland_eval` (5 runs, 41 candidates) and hydrated a candidate. The paragraph below is the earlier state.

🔴 **Not verified end-to-end.** Whether a self-minted experiment id joins its dataset in `GET /experiments`, and whether #27's union then finds those runs, needs a live scheduled-eval run and a calibration dry-run — real LLM spend, so a founder G4 gate. The code is written so one minimal run settles it; until then this ADR records a design, not a confirmed behaviour. The legacy READ leg stays deliberately in place, which is what makes that survivable.

---

---

## 29. A Truncated Composer Envelope Fails at the Model Boundary, With One Retry (2026-10-13)

### Context
The trip composer intermittently emitted a `ComposerEnvelope` whose JSON stopped mid-string (ai-private#33). The eval explained it as score noise for weeks. Nothing read the finish reason or set an explicit output ceiling, and the text fallback's `{ … rfind('}')` slicer (`core/extraction.py`) can parse a smaller, different object out of a cut-off envelope.

### Decision
- `agents/composer_truncation.py::detect_composer_truncation` is the composer's `after_model_callback`. A `MAX_TOKENS` finish, or a final text that is not a valid envelope, logs `composer_envelope_truncated` (with the output length) and raises `ComposerEnvelopeTruncated`. It does this **before** ADK writes `output_key`, so the envelope never reaches state or the slicer.
- `WorkflowExecutor.compose()` retries the composer **exactly once** (`COMPOSER_ATTEMPTS = 2`). A second truncation re-raises into `run_guarded`, whose mapper returns the existing client-safe `DiscoveryComposeError(kind="transient")`. A partial itinerary is never shipped.
- The ceiling is explicit: `common/config.py::COMPOSER_MAX_OUTPUT_TOKENS = 65_536`, which is gemini-3.1-flash-lite's documented output token limit (65,536 on the model page), so there is no cost or behaviour change.
- The retry reuses the run's `LangfusePlugin`, and ADK runs `after_run_callback` only when a run succeeds (on an error it calls `on_run_error_callback`). The plugin's `on_run_error_callback` therefore ends the failed attempt's root span at level `ERROR` with the error type only (never the message, which can carry user text) and exits its `propagate_attributes` context, so the retry starts a clean trace. This also closes the same leak on every non-retry error path.
- The scheduled eval records a case that hits it as `defect: composer_envelope_truncated`, and the report prints the count on its own `DEFECTS` line, so it is counted, not absorbed into variance.

### Trade-offs
The module lives in `agents/`, not `core/`, because `core/__init__` imports the executor, which imports the composer agent (a cycle). The local-atmosphere composer (`agents/local_atmosphere_agent.py`, same `output_key`) is not covered yet. Defect 2 (bimodal "crater" itineraries) is characterised separately and is not assumed to share this root.

## 30. Place→Book Answers Live on Disk, and "Couldn't Check" Is Never Stored (2026-11-05)

### Context

Place→book results sat in an in-process `TTLCache`, so every deploy or restart wiped them and the same place paid for a fresh AI run. The in-process store also hid two things a persistent one can't: a restart used to wash out answers from an older prompt, and an empty or malformed pipeline answer was cached as "not found" for the full TTL.

### Decision

- The resolver's cache follows `CACHE_BACKEND`. On disk it is its own store at `<CACHE_DIR>/place2book`, on the same volume as Discovery but with its own LRU budget (`build_place_to_book_cache`).
- Keys are `place2book:v1:<CURRENT_PROMPT_VERSION>:<place>`, so a prompt bump invalidates them.
- `found` is kept 30 days (Olga, 2026-12-10; was 6h) and `not_found` 1h (matching the gateway), through a per-entry `ttl_seconds` on both cache backends.
- A model error raises before any write. No formatter output, a malformed one, or no researcher text with nothing to show is "couldn't check": the caller gets the same not-found envelope, unwritten.
- Entries are plain dicts validated on read. An unreadable entry or a failed read is a miss; a failed write still answers.

### Trade-offs

- An in-place edit to a prompt's JSON doesn't change the key (storyland-ai-private#40); the stale window is bounded by the 30-day TTL, so bump the prompt version or the key prefix after such an edit.
- The gateway can't tell a "couldn't check" from a real `found: false`, so it still remembers that answer for its own 1h. The envelope is unchanged here on purpose.
- **Update (2026-12-25, storyland-services#522):** the envelope now says so. Every not-found the resolver does not write (a "couldn't check", two runs that never searched for a book with nobody calling the place invented, and a `cache_only` miss) carries `inconclusive: true`; a written not-found, a found answer and every saved entry carry `false`. The gateway keeps an inconclusive answer only briefly instead of for its 1h. A gateway that does not know the field ignores it, and entries saved before it read as `false`.

### Addendum (2026-11-10, ai-private#71): v4 place→book prompts and a one-entry-per-book guard

- Prompt set `v4` = `v3` with only `place_to_book_researcher` / `place_to_book_formatter` revised: `literal` only when the story is set inside the place typed (a book set in the country around it is `vibe` at most); a place that exists only in fiction returns an empty list rather than its real-world stand-in; each book once; the real author; queries that cover regions and countries.
- `PlaceToBookResolver.resolve()` also runs `drop_repeated_titles()` after `enforce_label_invariants()`: a book is its normalized title + author, so a repeat (casing, a leading article, punctuation) is dropped while same-title books by different authors are both kept; a `literal` repeat replaces a `vibe` entry in place.
- The bump moves both the place→book key (`place2book:v1:v4:…`) and the discovery cache namespace (`CURRENT_PROMPT_VERSION` is in the fingerprinted source), so there is one cold-cache window for both.
- Count wording (Olga's B, 2026-11-11): for a well-known place the researcher looks for at least 5 books that happen there (6-8 candidates, 2-3 vibe) and searches more when it has fewer. The one approved run, `p2b_eval_20261111_181533`, holds 14/14 with Macondo/Wakanda empty; literal books per found place 4.36 vs v3's 4.73 (table in `evaluation/PROMPT_CHANGELOG.md`).

### Addendum (2026-11-21, Luga): v5 place→book prompts and a no-book-search guard

- Prompt set `v5` = `v4` with only `place_to_book_researcher` / `place_to_book_formatter` revised: a small real town is never an early exit; an empty answer only after book searches ("novels set in X", "X in fiction"), plus a region/country/history search for small towns; "5 literal" is a target for famous places, and 1–2 confirmed books is a valid answer. Trigger: trace `22802024ae591d84ff203bb7cb4198a0` (Luga answered not-found after only reality-check searches).
- `core/run_harness.py` `RunCapture.captured_queries` records the google_search queries of each captured author (both receipt channels, via `common.search_grounding.extract_search_metadata`); `searched_authors` records who left any receipt, one with sources and no queries included.
- `PlaceToBookResolver.resolve`: an empty answer with no book query (`searched_for_books`) re-runs once before anything is cached. A second empty answer without a book search is the Step 0 "invented place" verdict and is cached as not-found (1h); a malformed second answer is "couldn't check" and is never written. An empty answer after a book search is cached for 1h as before. Cost: an invented place (Wakanda, a gibberish string, which stop before any book search by design) takes two pipeline runs per cache window instead of one.
- Live eval 2026-11-21: 16/16 on both v4 and v5; the Luga failure did not reproduce on v4 (6 tries), so the guard, not the eval, is what pins the fix. Numbers in `evaluation/PROMPT_CHANGELOG.md`.
- The bump moves the place→book key (`place2book:v1:v5:…`) and the discovery cache namespace, so the cached Luga not-found is not served under v5. The backend's own 1h not-found cache (`storyland-services app/place_to_book/service.py`) is separate and expires on its own.

### Addendum (2026-12-15, ai-private#142): v14, story researchers and section labels

- The graph fans out: the general researcher plus three short story researchers (`STORY_SEARCHES`; their search phrases are in the prompt version file) → join → `place_to_book_research` (their texts, one block each) → formatter. A prompt version before v14 has no story prompt and runs the general researcher alone.
- The answer gains `kind` and `classic` per book, and `pick`, `moments` and `kind_lines`. All are optional, so a cached or older answer stays valid. The place page builds its sections from them.
- A researcher that did not search is not evidence. The search receipt is the only sign: an answer from memory reads the same.
- A short list (under 6 books) gets a second run, merged with the first. A small town therefore takes about twice as long on its first search, and then lives 30 days in the cache.


## 31. A Work Has a Kind; Book Fields Stay on the Wire for Compatibility (2026-11-10)

### Context

Every entry into the service was a book: `DiscoverRequest` / `LocalAtmosphereRequest` take `book_title` + `author`, and the metadata event, the session and the discovery cache key all speak of a book. The Movies epic (storyland-team-os#45) needs films and series as one more *kind* of work, not a second pipeline, and its non-negotiable rule is that "filmed here" and "set here" never blur. fe, be and ios all parse the book fields today, and the persisted discovery cache is keyed on them.

### Decision

- `models/work.py` defines `WorkKind = Literal["book", "film", "series"]` and `WorkRef(kind, title, creator, year?)`; `creator` is the author, director or showrunner. Title and creator have the same bounds as `book_title` / `author`.
- Both requests take an optional `work`. Absent, `book_title` + `author` mean `kind="book"` and validate exactly as before. Present alone, it fills `book_title` / `author` (so every downstream reader is unchanged); sent with them, both must name the same work or the request is a 422.
- The metadata SSE event carries `kind` and `creator` **only for a film or series**. A book's event is byte-identical to before (pinned in `tests/unit/test_work_kind.py`); a missing `kind` on the wire means book.
- `SessionStateKeys.WORK_KIND` holds the kind (missing ⇒ book, for older sessions). The discovery cache key gets `|kind=<kind>` only when it isn't a book, so no book key changes and no persisted entry is lost.
- `CityStop.screen_claim` (`filmed_here` | `set_here`, default null) sits next to `filming_scene`. Extraction nulls it on every stop of a book journey, whatever the composer emitted.
- `agents/work_prompts.py:for_kind(kind)` is the prompt seam: every kind returns the book prompt set until the film/series prompts land (Movies story 4). It lives outside the cache fingerprint (`core/cache_version.py`) because it changes no prompt text; story 4 adds it to `_PROMPT_MODULES` when it does.

### Trade-offs

- Two names for one thing on the wire (`book_title` / `author` beside `work.title` / `work.creator`) until every client sends `work`. Removing the book fields is a separate, cross-repo decision.
- Until story 4, a film request runs the book prompts on the film's title. It is accepted and cached under its own key, but nothing sends one yet (be forwards `work` in services#218).

## 32. Session DB Work Survives a Cancelled Caller (2026-10-22)

### Context
A client that drops the SSE stream mid-generation makes sse_starlette cancel its anyio task group. anyio re-delivers that cancellation at every later `await` in the scope, so ADK's `DatabaseSessionService` unwind (`rollback()`, then the session `close()`) is cancelled too and the pooled aiosqlite connection is never checked back in. That one bug family showed up as three Sentry issues: `OperationalError: no active connection`, the GC "non-checked-in connection" warning, and `Task was destroyed but it is pending!` (ai-private#11). The weekly e2e smoke triggers it for free.

### Decision
- `services/session_service.py::CancellationSafeDatabaseSessionService` (what `create_session_service(use_database=True)` now returns) runs each `create_session` / `get_session` / `list_sessions` / `delete_session` / `append_event` as its own task under `asyncio.shield`. The caller still gets `CancelledError` at once, and the task, outside the cancelled scope, finishes and returns its connection.
- In-flight tasks are held by strong reference until done. A failure that lands after the caller has gone is logged as `session_db_op_failed_after_caller_left`, not swallowed by the shield. `close()` drains them before disposing the engine.
- Pinned by `tests/unit/test_session_service_cancellation.py`, which drops a real `EventSourceResponse` mid-query and asserts the pool's `checkedout() == 0`.
- The disconnect `CancelledError` itself is expected and is not part of this fix. (Correction, 2026-11-23, ADR #39: it never reached Sentry on its own. Every STORYLAND-AI-A event is the `sqlalchemy.pool` log "Exception terminating connection", part of this same leak, so no Sentry-side filter is needed.)

### Trade-offs
A dropped stream's last DB statement still runs to completion (milliseconds on SQLite), so nothing is cancelled half-written. The wrapper overrides ADK's public method names with pass-through `*args/**kwargs`, so an ADK upgrade that adds a new DB-touching method needs it added here.

## 33. The Two Reader Waits Have Numbers: a Langfuse Latency Report (2026-11-01)

### Context
"Quicker" (storyland-web#519, track B7) had no number behind it. A reader feels two waits: until the regions appear after they pick a book, and until the full journey arrives after they pick regions (storyland-ai-private#65).

### Decision
- `scripts/latency_report.py` reads p50/p95 latency per UTC day, with the sample size, from `GET /api/public/v2/metrics` (one call per wait and window, through the SDK's bare `LangfuseAPI` REST client, so no tracer starts and nothing is written). Keys come from the repo's `.env` when not exported; an exported variable wins.
- **First region** = the `book_to_place_discovery_invocation` root: `RegionsReady` is yielded when the discovery workflow ends (`core/flows/discovery.py`), so that root's latency is the wait. **Full journey** = the `book_to_place_composition_invocation` root. Only the `*_invocation` root counts (each trace also has an `invoke_workflow <name>` root). Environment `production` by default.
- A discovery-cache hit runs no workflow and writes no trace, so the numbers are **fresh runs only**: the slow path, which is the one worth tracking.
- Fewer than 20 runs in a row prints "too few", and no runs prints "no data", never 0 s. An API error, a missing data list or a malformed row (a daily row with runs but no day in the window included) exits 2 (`latency unverified`), the same contract as Ops Watch's `langfuse_health.py`.

### Baseline (measured 2026-11-01, production)
| Wait | 30 days (10-03 … 11-01) | Last 7 days |
|---|---|---|
| First region | p50 15.1 s · p95 20.6 s (n=46) | too few (n=11) |
| Full journey | p50 4.5 s · p95 5.7 s (n=43) | too few (n=9) |

No single day comes close to 20 fresh runs yet, so per-day rows say "too few"; read `--days 30` until traffic grows.

### Targets
Proposed in the PR; Olga sets them at merge. Proposed: first region p95 ≤ 15 s, full journey p95 ≤ 6 s (hold today's level).

### Trade-offs
It measures the workflow inside the agent service, not the browser: the be hop, the executor's post-workflow steps (enrichment, cache write) and the SSE delivery are not in it, so a reader's wait is somewhat longer than the report.

## 34. A Screen Journey's "Set Here" Needs Evidence; Unsure Means "Filmed Here" (2026-11-20)

### Context
A film or series journey makes a claim a book journey never does: "the story is set here" versus "scenes were filmed here" (`CityStop.screen_claim`, ADR #31). Conflating them is the Movies epic's failure class: Dubrovnik sold as the setting of *Game of Thrones* (Westeros is invented), Ischia as the setting of *The Talented Mr. Ripley* (Mongibello is invented). It is invisible in a demo and obvious to a fan (storyland-ai-private#67; measured by `evaluation/screen_v1`, ai-private#68).

### Decision
- `models/screen.py::ScreenContext` holds the three separate answers: `story_locations`, `filming_locations`, `source_work` (a book or nothing) and `is_fictional_world`. An invented world has no story locations, enforced by the model.
- `core/guardrails/screen_claims.py`, applied in `core/extraction.py` before any `ItineraryReady`/expansion event leaves: on a film or series journey, a `set_here` stop becomes `filmed_here` + `vibe` unless it is labelled `literal`/`historical` **and** has a `grounding_source` (a `vibe`/`thematic`/missing label is no evidence for a setting) (the weaker claim, the book path's "choose the weaker claim when unsure" rule). A `set_here` stop whose cited evidence the book-path downgrade (`downgrade_ungrounded_match_types`) rejects is demoted the same way. Stops are never upgraded; `filming_scene` is kept. (Since ADR #46 a `filmed_here` stop without a `filming_scene` is dropped, a demoted one included.)
- Book journeys are untouched; their screen claims are still nulled by `clear_screen_claims_unless_screen_work`.

### Trade-offs
A true setting the composer labelled without a source reads as "Filmed here" until the prompts cite it (the screen prompts, ADR #36, ask for the source). That under-claims; it never over-claims.

### Addendum (2026-12-03, storyland-ai-private#102): the world reaches the site
The site draws a world line on a screen journey ("Westeros is fictional ..."). The itinerary dict now carries two optional top-level keys, `is_fictional_world` and `world_name`, on the same path as `screen_claim` (the `itinerary` SSE event; be passes the dict through untyped). `core/extraction.py::stamp_screen_world` copies them in `_finalize` from `state["book_context"]` (`ScreenResearch`), never from the composer, whose schema has no slot for them. Rules: a book journey carries neither key (absent, not `false` or `""`). `ScreenResearch.is_fictional_world` is now `Optional[bool]`, defaulting to None, so an undecided answer stays absent instead of becoming `false`. `world_name` is kept only for an invented world. `models.screen` joined the discovery cache fingerprint, so research cached under the old `False` default is not served.

## 35. Discovery Stops When the Search Found a Different Book (2026-11-21)

### Context
`discover()` takes the title and author on trust and hands them to a google_search researcher. A search does not fail on a title that names no book: it resolves it to whatever the web associates with it. In prod on 2026-11-21, "dddd" by "ddd" resolved to Inio Asano's manga *Dead Dead Demon's Dededede Destruction* (fans write it "DeDeDeDe"), set in Tokyo, and the reader got a Tokyo trip titled "dddd by ddd". Nothing on the page said which book it was for. The LLM judge rated the run "generic" because discovery data was nearly empty.

### Decision
- Prompt set `v6` = `v5` with only `book_context_researcher` / `book_context_formatter` changed. The researcher first states which book its sources describe and whether it is the requested one (a different author, or a different work sharing an abbreviation or spelling, is not). The formatter fills three new optional `BookContext` fields: `matches_requested_book`, `identified_title`, `identified_author`, and returns empty locations/themes for a different book.
- `core/book_identity.py:check_book_identity()` turns them into `ok` / `mismatch` / `not_found`. `discover()` runs it after the discovery workflow and before the region guards and the cache write. Anything but `ok` marks the session failed and emits `WorkflowError(error_type="BookNotFound", reason="book_mismatch" | "book_not_found")`; a mismatch also carries `suggested_title` / `suggested_author` (on the SSE `error` event too) for a "did you mean …?".
- The rejection is persisted, not only the failure flag: `discover()` writes `book_identity_rejected` (the BookNotFound payload) with `job_failed` in one `append_event`. `compose()` clears `job_failed` on every retry and the wrong book's regions stay in state, so it reads that key first and answers the same BookNotFound; retries after ordinary composition failures are unaffected (Codex on ai#317).
- Book journeys only: a film or series request carries its director or showrunner as `author`, so the book researcher naming the source novel's author (Persuasion → Jane Austen for the Carrie Cracknell film) is not a different work. The guard is skipped when the work kind is not `book`.
- It fails **open**: a missing or null label (pre-v6 payloads, the local-atmosphere flow) is `ok`, and a `false` label that names the requested book itself (same title tokens, a shared author-name token, accents and case folded) is overruled. Blocking a real book is worse than the old behaviour.
- `core.book_identity` is in the cache fingerprint (`_PROMPT_MODULES`): it decides which runs may reach the cache, so a stricter guard must not be bypassed by entries a looser one let in.

### Trade-offs
- The check runs after the whole discovery graph, so a wrong-book run still pays for the three discovery branches. It is rare, and this keeps the graph and its pinned tests as they are. Stopping right after `book_context_formatter` is the follow-up if the cost shows up.
- The verdict rests on the model's label. The deterministic overrule only protects against a self-contradicting `false`, not against a wrong `true`.
- The `v6` bump moves the discovery cache namespace and the place→book key (`place2book:v1:v6:…`): one cold-cache window for both.
- fe still shows its generic discover error for `BookNotFound` until a designed "did you mean" state lands. The SSE event already carries what it needs.

## 36. Film and Series Prompts Are an Overlay on the Book Set, Keyed Apart in the Cache (2026-11-20)

### Context
ADR #31 left `agents/work_prompts.py::for_kind` as a seam that returned the book prompts for every kind. A film or series needs different instructions (story locations vs filming locations, creator sites instead of author sites, a composer that writes `screen_claim` on every stop) but the same graph: the screen path must add no agents and must not move a book journey by a byte (storyland-ai-private#67 Part 2).

### Decision
- `agents/prompts/screen_v1.json` is an overlay, not a full prompt version: `replace` swaps six instructions (context researcher + formatter, city, landmark and creator researchers, and the landmark formatter, pinned to v7's since prompt v8: the v8 book formatter's `in_book`/`model` labels and `mood_only` ordering do not fit the screen researcher's filmed-here / set-here places, ai#337), `append` adds a "Step 6" claim section to the book `trip_composer`. `for_kind("film"|"series")` applies it to `load_prompts(CURRENT_PROMPT_VERSION)`; `for_kind("book")` returns the loaded set itself. An overlay naming an unknown agent raises.
- The discovery and composition workflows take `work_kind` (the executor passes the journey's kind) and pick `for_kind(work_kind)`. For a screen kind the context formatter's schema is `models/screen.py::ScreenResearch` (ScreenContext without `source_work`, plus `time_period`), still written to `state["book_context"]`, which the composer and the recommender read as a plain dict. The model has no field in which to invent a source book: that comes from the backend (Story 6).
- The overlay is NOT in `core/cache_version.py::_PROMPT_MODULES`: that fingerprint is global, and hashing a film-only file there would cold-start every cached book. A screen journey's discovery key carries `|screen=<screen_prompt_hash()>` after `|kind=`, so an overlay edit re-keys films only; a book key is unchanged (pinned).

### Trade-offs
Two places now version prompts (`vN.json` for books, `screen_vN.json` for films). The overlay rides whichever book version is current, so a future book bump also changes film text that the overlay does not replace; the film key moves with it because the global fingerprint is in every key. The `screen_v1` numbers (ai-private#68's eval set, live Gemini) are Part 3/3.

## 37. A Trace Names Its Work Kind (2026-11-21)

### Context
With film and series journeys on the same graph (ADR #36), a Langfuse trace looked the same whatever it ran for, so screen-journey cost, latency and errors could not be read apart from book journeys (storyland-ai-private#67 Part 3).

### Decision
- `LangfusePlugin(work_kind=...)` writes `work_kind` into the trace metadata (beside `prompt_version` / `prompt_hash`) and a `work_kind:<kind>` trace tag via `propagate_attributes`. A film or series trace also carries `screen_prompt_hash`.
- An MCP-started job (storyland-services#266) adds its source tags after the kind tag: `work_kind:<kind>`, `mcp`, `tool:<tool>`, `client:<client>`. A website job carries the kind tag alone.
- `WorkflowExecutor._create_langfuse_plugin(work_kind)`: discovery passes the request's kind, composition the session's `work_kind`. Every other run keeps the `book` default.

### Trade-offs
A book trace's metadata gains one key (`work_kind: book`); nothing a reader sees changes. A film's local-atmosphere run is tagged `book`, because only discovery and composition use the screen prompts.

## 39. Cancel Cleanup Runs Shielded; a Reader Leaving Is Counted, Not Reported (2026-11-23)

### Context
#32 made each session DB call survive sse_starlette's anyio cancel. The `on_cancel` hook of `core/run_harness.py::run_guarded` still ran inside the cancelled scope, so it died at its first `await`. A cancelled discover, compose or local-atmosphere job was never marked failed (`/status` stayed at its last phase), and a dropped expand or book-recs stream left `EXPANSION_IN_PROGRESS` / `BOOK_RECS_IN_PROGRESS` set, so every later request of that kind on the job was refused. Who drops streams: readers closing the page or starting another search (the web app aborts the previous stream), the backend MCP server (it closes discover right after `regions`), the weekly e2e smoke, and deploy restarts.

### Decision
- `run_guarded` runs `on_cancel` inside `anyio.move_on_after(CANCEL_CLEANUP_TIMEOUT_S, shield=True)` on `CancelledError`, and also on `GeneratorExit` (a stream closed at a yield), then re-raises. The cancel still propagates; the shield has a 5 s deadline, so it can never hang a request.
- `on_cancel` is skipped once the flow's result event (`RegionsReady`, `ItineraryReady`, `ExpansionReady`, `BookRecommendationsReady`) has been handed on. Otherwise the MCP server's close after `regions` would mark a delivered job failed.
- `anyio` is now a declared dependency: it is imported directly.
- `api/streaming.py::track_abandonment` wraps every SSE route. A stream that ends early logs ONE info line, `sse_stream_abandoned`, with `flow`, `reason` (`client_closed` / `server_shutdown`), `last_event`, `phase`, `result_sent`, `events_sent` and `elapsed_s`. It is read in Sentry Logs (`message:sse_stream_abandoned`, grouped by those attributes) and counted as `log.events{event=sse_stream_abandoned}`. `result_sent=false` is a reader who gave up during the wait.
- No Sentry `before_send` filter. A reader leaving produces no error event, and the pool's error logs stay reported because they are the leak signal.
- Pinned by `tests/unit/test_stream_disconnect_cleanup.py`. One test drops a real `EventSourceResponse` mid-discovery over the real SQLite session service and asserts the pool is empty, nothing is logged at error level, the job is marked failed and one abandonment line is logged. The converse test checks that a real discovery failure still logs `discover_error` at error level.

### Trade-offs
A dropped stream's response task stays alive for the cleanup (milliseconds on SQLite, 5 s at most). The cleanup can still lose a race with a shielded `append_event` the cancelled run started just before (ADK raises `StaleSessionError`); that case is logged as `{flow}_cancel_cleanup_failed` at warning level, not retried.

## 40. The Reader's First Compose Is Cached Too (2026-11-23)

_Extended by ADR #54 (2026-12-15): a journey through any one region is cached, and the prompt digest no longer depends on how the title was typed._

### Context
Only `discover()` was cached. On mystoryland.ai on 2026-11-22, a first search for *A Gentleman in Moscow* showed the journey after 17.4 s, and a repeat showed it after 4.7 s. The repeat still waited for a live compose: `compose()` ran the composer on every call (about 4–5 s on prod, about $0.0027 a call). So a reader who clicked a book the site offers waited for a model call even when that book's discovery was cached.

### Decision
- `compose()` now caches the reader's **first** compose of a discovered book: a selection of exactly `regions[0]`, which is what Home composes (`regionToComposeFirst` in the web app). Any other selection composes fresh and is not stored. This keeps the store at no more than one compose entry per discovery entry.
- **Key:** `dv:<compose_version>:compose:v1:<discover key>|region=<place_key>|in=<prompt digest>`. The discover key is the one `discover()` used (title, author, vibe, taste and kind, but no user id; preferences only when they reach a prompt, ADR #53). `compose()` receives only the session, so `discover()` now writes that key into session state as `discovery_cache_key`. The region falls back to `id=<region_id>` when it has no `place_key`. The prompt digest is a sha1 of the exact composer prompt. It protects one case: the discovery entry is evicted or expires, and a fresh discover finds other grounding or other regions. The prompt then changes, so an old envelope is never replayed for a new input.
- **Value:** the composer's **raw envelope**, as ADK's `output_key` writes it into `composer_envelope`, not the finished itinerary. On a hit, `compose()` writes that envelope into the session and runs the same `extract_itinerary_from_response()` that a fresh run uses, against the new session's own grounding. So every guard that runs after the model (match-type downgrades, set-here checks, city regrouping, explanation sanitizing) also runs on every hit. A guard fix therefore applies to hits on the next request, with no cache flush.
- **A hit leaves the session exactly as a fresh compose leaves it.** A fresh compose writes `job_failed=False` and `selected_regions`, then `composer_envelope` (through `output_key`), then `final_itinerary`, `last_suggestions`, `book_recommendation_chip` and `book_recommendation_chip_id` (through `_persist_suggestions`). A hit takes the same first step and the same last steps. The suggestion chip ids and the book-recommendation chip id are minted fresh on every call. Two readers therefore never share an id, and `expand()` resolves a hit's chips exactly as it resolves a fresh run's chips. The only difference is the ADK event history: a hit has no `trip_composer` events. Nothing reads those events, because each graph invocation sees only its own history (ADR #24) and `expand()` builds its prompt from state. `tests/unit/test_compose_cache.py` compares the two sessions key by key.
- **What is stored:** only an envelope that validates on its own and extracts into a journey with at least one city. An empty journey is a degraded answer, and storing it would serve it to every reader of that book for the whole TTL. An itinerary rescued by the text fallback is not stored either, because its envelope would extract to nothing on replay.
- **Namespace:** `compute_compose_cache_version()` hashes everything the Discovery namespace hashes (the model, `_PROMPT_MODULES` and the active `vN.json`). It adds the composer's own modules (`_COMPOSE_MODULES`: `agents.trip_composer_agent`, `models.itinerary` for the response schema, and `agents.composer_truncation`) and the `COMPOSER_MAX_OUTPUT_TOKENS` value. A prompt change or a model change flips both caches. A change to the composer alone flips only the compose cache, because a discover costs about three times as much as a compose, plus about ten search queries. `_PROMPT_MODULES` is unchanged, so this change does not empty the discovery cache.
- **Store:** the same backend, TTL and entry budget as the Discovery cache, in its own directory (`<cache_dir>/compose`, like `place2book`). Compose entries therefore never evict discovery entries from a shared LRU. On prod that means disk, 30 days (`2592000` s) and 500 entries, which gives a 16 MB byte budget (500 × 32 KB). A saved three-city journey from the site is about 4 KB of JSON, so 500 envelopes fit with room to spare.
- **Failure:** a cache read or write error is logged (`compose_cache_unreadable`, `compose_cache_write_failed`), and the compose runs fresh. If a stored entry no longer extracts (`compose_cache_hit_unusable`), it is cleared from the session, the compose runs fresh, and the fresh envelope replaces the entry. Hits and stores log `compose_cache_hit` and `compose_cache_store`, and Sentry counts both through `log.events`.
- **Stream:** a hit emits `ItineraryReady` and then `WorkflowComplete`, with no `ProgressEvent` and no `token_usage`. A client, or the warm-up script's `--compose` step, tells a hit from a fresh run by that absence, the same way it does for discover.

### Trade-offs
- A hit serves the same journey to every reader of that book for up to 30 days. That is the purpose, and the discovery cache already does the same with the regions.
- The guards after the model run on every hit, but the model output itself does not change. A fix that needs the model to answer differently (a prompt or schema change) flips the namespace instead.
- If two first readers of an uncached book arrive at the same moment, both compose and both store, and the later write wins. The discovery cache accepts the same race.
- The compose cache starts empty after the first deploy of this change, while the discovery cache keeps its entries. Sessions created by a discover before the deploy have no `discovery_cache_key`, so they compose fresh.

## 41. Reading Highlights: Names by Code, One Fact by the Model (2026-11-25)

### Context
The itinerary page bolds up to two phrases per paragraph (storyland-web#814). Three live runs on prompt v7 asked the composer to pick them while it wrote: about half the picks were generic ("central hub", "visual splendor") even when the prompt banned them, and some were not in the text.

### Decision
Split the choice. `core/reading_highlights.py` bolds the book's known names in code: the title, the author (and surname) and the main characters (and their first or last names), which `book_context` now returns as `main_characters`. The composer adds at most one other phrase per field; it is kept only if it appears verbatim, holds a name or a number, and does not overlap. The step runs last in `extract_itinerary_from_response._finalize`, so a replayed compose-cache envelope gets it too, and the eval runner applies the same function. Main places are not bolded: a city name already sits in the heading above its overview.

### Trade-offs
- Known names are exact and free; a character missing from `main_characters` (older cached discovery, a thin search) is simply not bolded.
- A first or last name alone ("Theo") is matched as a whole word; a character who shares a common word as a name would be bolded where the word appears capitalized.
- The model's one pick can still be weak; the page and this step both drop it unless it holds a name or number.

## 42. Wikidata Is a Second Place→Book Source Behind a Variant Switch; Production Stays on Search (2026-11-26)

**Context.** `place_to_book` finds books for a place with one technique: a Gemini researcher running Google Search,
then a formatter. Wikidata already states the fact in structured form (P840, narrative location, with a stable QID for
every work and place). storyland-ai-private#81 asks for Wikidata as a second source and a measured comparison before
anything changes for readers. Part 1 (ai#324) built the lookup (`core/wikidata.py`): fixed SPARQL templates filled only
with validated QIDs, a name resolved only to one clear place, written works only, fail-open with a status.

**Decision.**
1. `create_place_to_book_workflow` takes a `variant`: `search` (unchanged graph, production), `wikidata`
   (`START → wikidata_lookup → wikidata_evidence → formatter`, no researcher) or `both` (the researcher and
   `wikidata_lookup` run side by side into a `JoinNode`, then `wikidata_evidence → formatter`). Running Wikidata beside
   the researcher means it adds latency only when it is the slower branch (Dublin measured ~13 s on 2026-11-25).
2. Both Wikidata nodes are plain code (`agents/wikidata_nodes.py`); neither calls a model. `wikidata_lookup` writes the
   parsed `WikidataLookup` to `state["wikidata_lookup"]`. `wikidata_evidence` gives the formatter the researcher text
   unchanged plus a fixed note and the records as a JSON data block (title and authors only, capped at 20). QIDs never
   reach the model, so it cannot copy or invent one.
3. The merge happens where it does today: the formatter keeps each book once. Code then labels the result
   (`attach_receipts`): `search` when the title is grounded in the researcher text, `wikidata` with `work_qid` and
   `place_qid` (the place the P840 statement names) when a record is the same book (title key, plus an author when both
   name one). The grounding filter checks titles against the researcher text plus the records, so a title from neither
   is still dropped. Under `wikidata` there is no researcher, so a lookup with no works (`empty`, `not_found`,
   `unavailable`) leaves no evidence: every candidate is dropped and the answer is an unwritten "couldn't check", never
   a found answer the grounding filter let through on empty evidence.
4. The receipts live on `PlaceBookCandidateWithReceipts`, used only in `PlaceToBookResult`. The formatter's
   `output_schema` stays `PlaceBookCandidate`. All three fields are optional and null under `search`, so
   `/place-to-book` stays backward compatible and answers cached before this change still validate.
5. Each non-search variant gets its own cache-key segment (`place2book:v3:<prompt>:<variant>:<place>`; v3 since ai-private#114, see 55); the `search`
   key is unchanged. `run_place_to_book_eval.py --variant` runs any of the three and records latency, search calls,
   tokens, cost and the cases where Wikidata returned nothing. Tokens and search calls add up over every pipeline run
   one `resolve()` makes (the no-book-search retry runs it twice), because latency covers the whole call.

**Consequences.** Production behaviour is unchanged until Olga picks a default from the comparison table. A Wikidata
outage leaves `both` on search alone. The card's MCP transport (the Wikidata project's MCP server as a second
`WikidataSource`) is ADR 43; the HTTP source stays the transport here.

**Update (2026-12-21): the gateway's place id is reused (Part 4).** `POST /place-to-book` takes an optional `place_qid`,
the Wikidata id that the gateway's place check already read from its geocoder. The lookup then skips its search by name
and its "is this a place" query, and it cannot pick another town with the same name. The field is optional on both
sides: a missing or malformed id counts as missing, and the name is searched as before. `search` asks Wikidata nothing,
so in production the id changes neither the answer nor the cache key; a Wikidata variant's key carries it.

## 43. The Wikidata MCP Server Is a Second Transport, Chosen per Eval Run; HTTP Stays the Default (2026-12-01)

**Context.** ADR #42 put Wikidata behind one interface, `WikidataSource`, with the public HTTP endpoints as its only
implementation. storyland-ai-private#81 also asks for the Wikidata project's own MCP server
(`https://wd-mcp.wmcloud.org/mcp/`) as the connection, through ADK's MCP toolset with an allow-list. That server runs
on Wikimedia Cloud Services, which promises no uptime. A probe on 2026-12-01 showed what it answers: `search_items`
returns lines of `QID: label — description` (semantic ranking, no limit argument, ~50 hits for "Dublin"), and
`execute_sparql` returns a `;`-separated table with a row-index column and entity URIs shortened to QIDs, the
sentence "SPARQL query returned no data" when nothing matched, and Blazegraph's message as plain text for a broken
query, with `isError` false.

**Decision.**
1. `McpWikidataSource` (`core/wikidata.py`) implements `WikidataSource` over ADK's `McpToolset` with
   `StreamableHTTPConnectionParams` and `tool_filter=["search_items", "execute_sparql"]`. A call to any other name
   raises before it reaches the server. It sends the same fixed SPARQL templates as the HTTP source, so the
   "the model never writes SPARQL" rule holds, and no model ever sees this toolset.
2. The answers are parsed back into the shapes the lookup already reads: search lines become entity-search hits, and
   table rows become SPARQL-JSON bindings. Only our templates' entity columns (`item`, `work`, `loc`) become URIs; a
   work titled with its own QID stays a literal, so `parse_works` still skips it. The "no data" sentence is an empty
   answer. Any other text that is not a table is a `WikidataError`, so the lookup fails open as `unavailable`,
   never as "no works here".
3. `K` (the server's row cap) is 501, one above the location template's `LIMIT` (500), so that query is never cut.
   The details template has no `LIMIT` (one row per author × ISBN-13 × ISBN-10 × Open Library id), so a big city's
   answer can reach the cap. An answer of `K` rows is treated as cut: a `WikidataError`, so the lookup reads it as
   `unavailable`, never as a shorter `found` than HTTP would give. Every search hit is kept, because more same-name
   places can only make `pick_place` more careful. A search answer with text but no `QID: label` line is also a
   `WikidataError`, never zero hits (which would read as `not_found`). Since 2026-12-25 the search also fetches the
   English aliases of every hit whose label is not the name asked for, in one fixed query with one row per item
   (ai-private#101): the server's text has no aliases, so "NYC" used to lose "New York City", which HTTP finds. The
   exact-name rule is unchanged, and an alias answer that misses an item is `unavailable`, never "no aliases".
4. The tools run with `tool_context=None`. The Wikidata nodes are plain code under no agent, and with no auth, no
   confirmation and no progress callback configured, `McpTool.run_async` never reads the context (checked on
   google-adk 2.12; the replay tests run the real parsing path but a fake toolset, so a bump that starts reading it
   shows up in the live eval run, not in CI).
5. The transport is chosen per eval run: `run_place_to_book_eval.py --transport http|mcp` (default `http`) builds the
   source with `make_wikidata_source()` and hands it to `PlaceToBookResolver.with_variant(variant,
   wikidata_source=...)`. Runs through MCP are named `<variant>-mcp`, and their cache key carries the same segment
   (`cache_key(place, variant, transport)`), so an MCP run never serves an HTTP run's cached answer. The run closes the
   source in a `finally`, so a failed run does not leak the MCP session. The API keeps `HttpWikidataSource`, and
   production stays on `search` (ADR #42).
6. The MCP client comes from ADK's own `mcp` extra (`google-adk[db,mcp]`), so its version is the one ADK is tested
   against. It adds `mcp`, `mcp-types`, `httpx2`, `aiohttp` and `pyjwt` to the lock.

**Consequences.** The comparison table can now show the transport as well as the variant. On 2026-12-01 both
transports found the same works when both answered (Dublin 50, Lisbon 11), and each failed once under repeated
calls: MCP on a cold Lisbon query, HTTP on a rate-limited Dublin. That is why the lookup fails open and why HTTP stays
the default. If the MCP server goes away, nothing above `WikidataSource` changes. Reusing the gateway's place QID
(services#210) is the card's remaining step.

## 44. Absence Never Passes for an Answer: No Plausible Defaults, No "Any Exception" Assertions (2026-12-02)

### Context
storyland-ai-private#34. One idiom kept producing wrong answers with no signal, in two spellings:
- **In code:** `getattr(x, "attr", <plausible value>)`, a truthiness check, or a broad `except` that returns a value. When the subject is absent, the default looks like a real answer and flows on. Examples: every trace named `unknown_agent`; a zero-token generation recorded as a success; a renamed config field that silently turned the cache on; an unreadable prompt module hashed as `""`, so a code change in it never changed the cache version; a session with no timestamp sorted as the oldest one and evicted first.
- **In tests:** `pytest.raises(Exception)`. It passes on any failure, so a fake that raises before the code under test is reached goes green with the guard never run. It showed up twice, the second time in the test written to close the first instance.

### Decision
Classify every `getattr`-with-default and broad `except`. (a) The subject can't be absent: fine. (b) It can, and the default is a sentinel that downstream code tells apart (`None`, a label nothing prices or compares): fine. (c) It can, and the default is a plausible value: rewrite it as an explicit absence check that logs a WARNING (no user content; `common/logging.py` forwards it to Sentry) and falls back to a value downstream code can tell apart. Examples: `UNKNOWN_AGENT` in the search ledger, which no ADK agent can be named; `ExecutorConfig`'s own field default, read from the dataclass; a per-process `_UNREADABLE` in the cache version, so the cache misses instead of serving stale entries; `inf` as the eviction key, so an undated session goes last.

In tests, name the exception type and add `match=`. Alternatively, bind it with `as name` and assert on what was caught. `tests/unit/test_no_any_exception_asserts.py` fails on a new bare `pytest.raises(Exception)`. Each (c) fix has a test where the subject is absent (`tests/unit/test_absent_defaults.py`).

### Trade-offs
- Some fallbacks now log on every occurrence (a model-less request, an agent with no name). They are rare by construction; if one turns out to be common, it is a (b) site in disguise and gets reclassified, not silenced.
- An unreadable module now costs a cache miss on every boot instead of a silent stale hit.
- The sweep covered `plugins/`, `core/`, `agents/`, `api/`, `services/` and `common/` (storyland-ai#331), then `evaluation/` and `scripts/` (Part 2: 72 sites, one case (c)). `judge_calibration.fetch_human_scores` returned `{}`, which means "no labels yet", when the Langfuse read failed, so an outage told the labeler to go and label. It now returns None, and `agreement` refuses to report while any trace is unread.

## 45. The Work's Identity Reaches Every Discovery Agent: Title AND Author (2026-12-02)

### Context
storyland-ai-private#12. A reader picked Jerri Holan's *Norwegian Wood: A Tradition of Building* and got a correct primary region in Norway, plus a "More Destinations" region in Tokyo and Waseda, the setting of Murakami's novel with the same title. Under the graph runtime (ADR #24), a node sees only its trigger chain. The three researchers got the title and the author back through `book_facts_block`. The three discovery formatters, the book-context formatter and `region_analyzer` got neither: the analyzer groups cities with nothing to separate the two works. This is the second time the class has come up (MYS-548 was the cover lookup).

### Decision
Every agent in the discovery graph is told the title and the author. The formatters and `region_analyzer` get `book_identity_block`; the researchers keep `book_facts_block`. Both carry `SAME_TITLE_RULE`: another work may share the title, so keep only places tied to this title by this author. The text lives in `agents/prompts.py`. The three discovery factory modules are now fingerprinted by `core/cache_version.py` too, so a wiring change (an agent gaining or losing the block) also flips the cache namespace. `tests/unit/test_book_identity_reaches_every_agent.py` walks the discovery graph for a book, a film and a series, and fails if any agent lacks the title or the author.

`_discovery_cache_key` escapes `|` and the backslash in the title and the author, so `("A|B", "C")` and `("A", "B|C")` no longer share an entry. A key without those characters is byte-identical.

### Trade-offs
- This PR flips the discovery and compose cache namespaces once (new prompt text), so the first requests after the ship are cold.
- Fingerprinting the factory modules also flips the namespace on an unrelated edit to them. The orchestrator stays out because it builds the other flows too.
- Prompt text can't guarantee the model drops a same-title place. The live check (Holan's book returns no Tokyo or Waseda region) is a paid run and waits for Olga.

## 46. A Film or Series Journey Never Stands on Its Creator's Biography (2026-12-06)

### Context
storyland-ai-private#106. On staging, an original film with no source book (*The Altruist*, Kristoffer Borgli, 2026) got a Day 1 in "Sarpsborg, Norway, the birthplace of Kristoffer Borgli", with a woods stop tagged "Filmed here" and "vibe" and a reason about the director's early life. Nothing in it was a filming location. The cause was the screen overlay itself (ADR #36): the city researcher searched "[creator name] hometown", the creator researcher was a "creator biography specialist" that looked for the birthplace, and the composer's Step 6 told it to label creator sites "filmed_here". With few real filming places, the biography places were all discovery had. The Movies epic's rule is that "filmed here", "story set here" and "book set here" are never conflated.

### Decision
- **Prompts** (`agents/prompts/screen_v1.json`): no researcher searches the creator's life; the creator researcher now looks only for studios and studio tours where scenes of this work were shot, and says an empty list is normal. The composer must name the scene of every `filmed_here` stop and never builds a stop, city or day from the creator's life. The region analyzer gets an appended rule: only filming or story cities, an empty region list when none qualifies.
- **Regions** (`core/guardrails/screen_regions.py`, called in `discover()` before the empty-discovery guard and the cache write): a film or series region is kept only if one of its cities, its `primary_locality` or its `admin_area` appears in the context research's `story_locations` or `filming_locations` (whole words, accents and case folded), or a bare-country entry names its country. With no evidence, every region goes and discovery ends as the usual `NoRegions`. The filtered analysis is written to session state with `append_event`, so `compose()` cannot select a dropped region.
- **Stops** (`core/guardrails/screen_claims.py::drop_filmed_here_without_filming_scene`, in `_finalize` and the expansion path): a `filmed_here` stop with a blank `filming_scene` is dropped, after the ADR #34 demotions, so a demoted `set_here` that cannot name a scene goes too. A city this check empties goes with it.
- Books are untouched by all three.

### Why evidence checks and not a biography detector
Biography shows up as free text ("grew up near", "early life", "hometown") in any phrasing, so a keyword list would both miss cases and catch honest ones. The research lists and `filming_scene` are typed fields the model fills only from its sources. A region either touches the work's own places or it does not, and a "Filmed here" stop either names its scene or it does not.

### Trade-offs
- A film whose context research came back with empty lists now ends as `NoRegions` even if the city researcher found real filming cities. The empty state is honest; a wrong "Filmed here" is not. The live `screen_v1` run will show whether this costs real titles.
- The research lists are themselves model output. If the context formatter lists the creator's birthplace as a filming location, this check cannot tell; the prompts are the defence there.
- "Book set here" (a source book author's house on a film journey) has no claim value yet, so such stops are no longer offered: they used to be mislabelled "Filmed here".
- The overlay edit re-keys film discovery in the cache (ADR #36); books keep their keys.

### Update (2026-12-07, review of #336)
- **The unclaimed kind is now dropped on screen journeys.** A composed stop whose `screen_claim` is neither `filmed_here` nor `set_here` (the schema default is `None`) is dropped by `drop_unclaimed_screen_stops`, right after the `filmed_here` check, and a city it empties goes with it. Before this, a biography stop that the composer left unclaimed survived both checks. Expansions are exempt: the expansion formatter writes no claim, so every "Add restaurants" place arrives unclaimed, and dropping them would empty every expansion on a film journey. An unclaimed expansion place stays and draws no kind pill; a `filmed_here` expansion place without a scene is still dropped.
- **Chips follow the dropped cities.** `_finalize` takes its "cities before" snapshot before both screen drops, so a chip that names a city they emptied ("Add restaurants in Sarpsborg") is removed instead of filing its places under `cities[0]` (MYS-660).
- **An emptied compose ends as `NoRegions`.** When the screen drops leave a film or series compose with no city, `compose()` emits discovery's `NoRegions` error (same reader-facing words, `phase=COMPOSITION`) instead of an `ItineraryReady` with no days whose summary could still narrate the dropped city.
- **Country-only evidence compares resolved countries.** A bare-country evidence entry and a region city's country are both passed through `models.place_key.resolve_country_name`, so "United Kingdom" keeps a region whose city says "UK".

### Update (2026-12-09): a setting-only city keeps its evidenced stops; an empty film journey has its own error
- **Case.** *The Great Gatsby* (2013) was filmed in Sydney and is set in New York. Discovery found both regions. On New York the composer once returned three stops with no `screen_claim`; `drop_unclaimed_screen_stops` dropped all three, and the page showed the book error "check the spelling". The run is not repeatable (the same title composed New York with `set_here` stops twice afterwards), so the fix has three layers.
- **Prompt `screen_v2`** (`agents/prompts/screen_v2.json`, `SCREEN_PROMPT_VERSION`): Step 6 says never to leave `screen_claim` empty (an unclaimed stop is removed); that the composer's "default to vibe" advice gives no third kind of stop; that a `set_here` source names the scene; and that a city listed under `story_locations` but not `filming_locations` is a setting-only city, built from the places the story names there. `screen_v1.json` stays in the tree for history; nothing loads it.
- **Code, `claim_evidenced_setting_stops`** (in `_finalize`, right before `drop_unclaimed_screen_stops`): an unclaimed stop gets `set_here` only when it is `literal`/`historical` with a `grounding_source` that survived the book-path check, **and** its city matches a `story_locations` entry smaller than a country (`screen_regions.story_location_evidence`; "Italy" names no city). A `vibe` stop in the story's city stays unclaimed and is dropped. A creator's hometown is not a story location, so it is still dropped (the Sarpsborg / Borgli case, `tests/unit/test_screen_setting_city.py`). It logs `screen_setting_stops_claimed`.
- **Code, `demote_set_here_in_filming_only_cities`** (right after `downgrade_unsupported_set_here_claims`): the mirror image. A `set_here` stop in a city the research lists as a filming location but not as a story city is downgraded with `_demote` to `filmed_here` (keeping its `filming_scene`; dropped later without one). A live run with the new prompt called Ischia's beach "Set here" for *The Talented Mr. Ripley* (Ischia stood in for the invented Mongibello); the research had named only New York and "Italy" as story places. A city the research does not name at all is left alone. Logs `screen_set_here_downgraded reason=filming_only_city`.
- **`ScreenJourneyEmpty`.** A film or series compose that the checks still empty ends with `error_type="ScreenJourneyEmpty"` and `screen_journey_empty_message(kind)` ("We couldn't find places here that we can tie to a scene or to the story of this film…"), no longer discovery's `NoRegions`: the title was found, and a retry of the same region would repeat the result. The site maps the type to its own card with the work's other journeys and no "Try again" (storyland-web). The MCP server treats any error event as an upstream failure, so it needs no change.
- **Trade-off.** The demotion is lossy when the research's story list is coarse: a real setting that the research listed only as a filming city ("Rome" missing from `story_locations`) is shown as "Filmed here" rather than "Set here". "Filmed here" is still true there; the reverse mistake is the Movies epic's failure class.

### Update (2026-12-09, QA pass 4): a stop's own filming text outranks its "set here"; days cover the stops
- **`demote_set_here_described_as_filming`** runs right after `demote_set_here_in_filming_only_cities`. A fresh *Notting Hill* (1999) journey labeled five of six London stops "Story happens here", while their own reasons said "This location was used as the site for the failing restaurant" and "provided the location for the period film". London is both a story city and a filming city, so the city-level guard cannot tell. The stop's own words are evidence for "filmed here". A `set_here` stop whose `reason`, `book_hook` or `grounding_source` matches a short filming pattern ("used as the site/location for", "provided the location for", "stood in for", "doubled as", "filming location", "was filmed/shot") is downgraded with `_demote`. When its `filming_scene` is blank, it gets the line that described the filming, so the stop keeps its evidence instead of being dropped. The pattern only ever weakens a claim. A story sentence that mentions no filming is untouched. The prompt side (a Step 6 line) belongs to the session that re-pins the film composer to current rules, which owns the overlay file.
- **`core/guardrails/city_days.py` `fit_days_to_stops`** runs for every work, after `reconcile_stop_city_grouping`. The film composer still carries v8's "1-3 days" line, so *Notting Hill* showed "London · 2 days" with five stops timed Morning, Afternoon, Morning, Afternoon and Full day. A `full_day` stop is a day of its own. The other stops need `ceil(n/4)` days (the v10 pace), and at least one day per stop in the busiest part of the day, capped at `ceil(n/2)`. Days only grow, up to `CityPlan`'s 7. Notting Hill's London becomes 3 days.

### Update (2026-12-15, ai-private#150): an unconfirmed story place stays, without a claim
Olga, 2026-12-15: unconfirmed places are shown in the results too, with less certainty. Books already worked that way; a film removed them, so *The Great Gatsby* (2013) came back with an empty New York journey. `release_unconfirmed_story_stops` now keeps a stop when the composer called it `set_here`, the evidence did not hold up, it names no filmed scene, **and** its city is one of the research's `story_locations`. The stop leaves with `screen_claim: null`, `match_type: vibe` and no source, so the site draws no "Story happens here". This replaces the rule above that a screen journey has no unclaimed stop, for this one case. Still dropped: a stop outside the story's cities (a creator's hometown, a filming-only city), any stop of an invented world, a `filmed_here` stop without its scene, and a stop the composer itself left unclaimed without evidence.

A journey can now have no `screen_claim` at all. The site must not read it as a book's; `is_fictional_world` is present on film and series journeys only (ADR #31) and tells them apart.

### Update (2026-12-15, ai-private#155): no filming line where nothing was filmed
*The Great Gatsby* (2013) was shot in Sydney, and prod said that scenes "were filmed" at the Plaza Hotel and on the Queensboro Bridge: the composer had filled `filming_scene` on two `set_here` stops. `clear_scenes_filmed_elsewhere` now clears that field when the research places the filming locations and none of them touches the stop's city, name or address (`screen_regions.filmed_elsewhere`). The stop keeps `set_here`. It runs before the demotions, which read `filming_scene` and the stop's own filming words as evidence for "Filmed here". With the field empty, `FILMED_CLAIM` (ai-private#143) also covers the stop's reason, hook and tip. The checks run again on a cached composition, so cached journeys are corrected too.

**Edges.** The check is as good as the research: if it lists the story's city as a filming location, the line stays. Research with no placed filming location changes nothing. A true line is lost when the research missed that town; the stop itself stays.

## 47. Place Discovery Asks for Every Scene-Backed Place, Not 3–5; Mood-Only Places Are Gated (2026-12-07)

### Context
storyland-ai-private#107. For well-known novels, Google AI Mode listed 8–11 real places, each tied to a scene; we listed 4–5, some of them mood-only filler ("St. Petersburg architectural ensemble", "Alexander Gardens represent the past"). `landmark_researcher` asked for "at least 3-5 landmarks across the cities" (3–5 for all cities together) and allowed "atmospheric locations", and the model treated the floor as the target.

### Decision
Prompt v8 (`agents/prompts/v8.json`, v7 + the two landmark agents). The researcher asks for every real, visitable place that the book names (IN_BOOK) or that a source documents as the model for a place in it (MODEL), each with an address, the specific scene or character, and the source. It must run several searches, including in the book's original language and for walking-tour and "real places in" pages. A mood-only place is allowed only for a city with fewer than 3 scene-backed places and is labeled `mood_only`; the formatter lists it last, so the composer can rank it last (ai-private#108). `LandmarkInfo` gains an optional `address`. Nothing in code caps the list: `build_composition_prompt` passes the whole landmark payload to the composer.

### Trade-offs
- Measured on four books (see `evaluation/PROMPT_CHANGELOG.md` v8): scene-backed places went from 2–6 to 4–11 per run, filler from 0–3 to 0, and mean discovery time from 13.1 s to 14.2 s.
- The labels are the model's own claim. A wrong `in_book` is still possible; the composer's `match_type` grounding guard is unchanged.
- The prompt bump flips the discovery cache namespace once, so the first requests after the ship are cold.

## 48. The Route Composer Keeps Every Scene-Backed Place and Ranks Mood-Only Stops Last (2026-12-08)

### Context
storyland-ai-private#108. After prompt v8 (ADR 47), discovery found more scene-backed places, but the composer still dropped some of them: on v7 The Shadow of the Wind's discovery found 8 of 16 gold places and the route kept 5. `trip_composer` capped each city at "3-7 stops", did not use the landmark labels, and invited "general atmospheric locations" when data was thin.

### Decision
Prompt v9 (`agents/prompts/v9.json`, v8 + `trip_composer` only). The composer ranks stops by the v8 labels: `in_book`/`model` first (every one in a selected city is kept), author sites next, `experience` (and scenic or route stops) after, `mood_only` last, and only for a city with fewer than 3 better stops. A city gets more days at the reader's pace, up to `CityPlan.days_suggested`'s maximum of 7, instead of losing places, so the pace sets stops per day, not the number of places. Each `reason` names the scene or character; mood wording is allowed only on a `mood_only` stop. Nothing in code cuts stops: `composer_truncation.py` only detects a cut-off envelope (the output ceiling is 65,536 tokens), and the post-compose passes in `core/extraction.py` relabel or re-file stops but never drop one for count (pinned by `test_no_code_caps_a_city_at_seven_stops`). Films and series keep v8's composer text through the screen overlay, because their landmark formatter does not write these labels.

### Trade-offs
- Measured as an A/B on the composer alone over the 17 books of `place_recall_v1` (`evaluation/PROMPT_CHANGELOG.md` v9): route recall (in book) rose 6 points in both runs, and places lost in compose fell from 23–25 to 16. The judged filler rate halved (21% to 11%).
- Longer trips: a book with many places in one city now gets more stops there. Compose output grows a little (compose cost across the 17 books rose by about 6%, from $0.120 to $0.128).
- The ranking alone was not enough: flash-lite ignored "keep every place" and stopped at 4–9 stops per city (card #110's breakdown: 25 of 26 lost in-book places were dropped by the composer from cities it was composing). So the rule is also enforced in code; see the addendum below.

### Addendum (2026-12-08): the route backfill
`core/route_backfill.py` runs first in `extract_itinerary_from_response._finalize`, after compose and before the grounding guard. Each discovery landmark labeled `in_book` or `model` whose city is a route city, and that no stop on the route already names, is appended to that city. The stop is built only from the discovery record: name and address, `reason` = the connection line, `book_hook` = that line when it is 12 words or fewer (or its first clause before a joining word), `match_type` `literal` for `in_book` and `historical` for `model`, and `source` `"backfilled"` (a new `CityStop.source` value; the site shows it like a composed stop). The city's `days_suggested` then grows to fit the reader's pace (3/4/5 stops a day for relaxed/moderate/fast-paced), capped at 7, and never shrinks. Nothing is removed or reordered. Each run logs `route_book_places_backfilled` with per-city counts.

Matching is tolerant, so a place the composer kept under another spelling is not added twice. It compares names and their aliases only, never addresses: bracketed parts and parts around "/", ";", a spaced dash or a comma count as aliases, accents are folded, and near spellings match. Generic place words ("Santa", "Street", "House", "Site", "Maison") and the author's name are ignored, and the shorter name's remaining words must all appear in the other. Ties go to "already there": a missed backfill is the old behavior, while a duplicate stop would be a visible defect. A landmark that is the town itself is skipped. The backfill is skipped for films and series (their landmarks carry no book labels) and when the landmark researcher never searched (an unverified payload).

**A place outside any town (2026-12-25, ai-private#45).** A trailhead or a stop on a route has a `region` and no `city`, so the backfill used to skip it. One fixed rule places it now. It belongs to the one discovered travel region that shares the most place words with its own `region`; a tie means none. When the reader chose that region, it goes to the route city that its address or region names, else to the region's principal town, else to the region's first route city. Its address stays its own ("Kennedy Meadows, Sierra Nevada, California") and never names the town it is filed under. A landmark with a city is placed as before. The composer's input is unchanged: applying the same rule there needs a new prompt version.

Measured on the 17 books of `place_recall_v1`, research on `gemini-3.8-flash` (thinking low, PR #341), with one compose per region scored without and with the backfill: route recall (in book) rose from 59% to 74%, equal to discovery recall, and in-book places lost in compose fell from 33 to 11 (the rest are in regions the eval does not compose). The backfill added 44 stops to 9 cities and took under 1 ms per route.

## 49. One Clarity Block for Every Reader-Facing Writer, and No Markdown in Generated Text (2026-12-09)

### Context
Olga found two problems in journey text on 2026-12-09: a summary with literal `**bold**` stars on the page (one cut to `**Jay Gatsby*`), and a headline in hard brochure words ("Trace the lavish world of Jay Gatsby…"). Clarity rules existed since 2026-11-22 (`READER_CLARITY_RULES`), but they covered the "why this place" link, not word choice or headlines, and the region analyzer had none.

### Decision
Prompt v12 (written as v11, renumbered after #346). Olga's "write for human understanding" rules become one block, `JOURNEY_CLARITY_BLOCK` in `agents/prompts.py`, defined once and appended at load time to every agent that writes text a reader sees (`clarity_writers(version)`), book and screen kinds alike. The block is version-gated (`clarity_block(version)`): v12+ get it, older versions keep `READER_CLARITY_RULES`, so a prompt version stays immutable. Field-level rules that the model must not miss (no markdown under Reading highlights, a plain verb at the start of the headline) also sit in `v12.json`'s composer text, because a live run showed flash-lite follows a field spec more than an appended section.

No markdown is enforced three times: the prompt forbids it; `core/reading_highlights.py` strips `**`/`*`/`__` from every itinerary text field before highlights are matched; and the web page strips it where each generated field is rendered (storyland-web `utils/plainText.ts`), which also covers journeys saved before v12.

### Trade-offs
- The block makes every writer's instruction about 700 tokens longer.
- Word bans are a list; the model can still find a new stock phrase. The live spot check (`evaluation/PROMPT_CHANGELOG.md` v12) cut listed stock words from 18 to 4 across four books, not to zero.
- The server strip removes every `*` from those fields, including a legitimate one; journey text has no use for one.
- The web strip is at render, not in `sanitizeItinerary`: a journey edit is checked against the stored row stop for stop (storyland-services `check_edit`), so the stored copy must keep its text byte for byte.

### Addendum (2026-12-09, QA on "Notting Hill"): films get the same composer, and possessives keep their apostrophe
- **The screen overlay no longer replaces the composer** (`screen_v3`). Until `screen_v2` a film's `trip_composer` was v8's text, so v10's "no reader preferences" and the v12 composer rules never reached films ("For the moderate budget traveller"). Now the overlay only appends Step 6, which tells the model how to read the book terms for a film. The current composer already reads a film's v7 labels, and the code guards (`drop_filmed_here_without_filming_scene`, `drop_unclaimed_screen_stops`, no route backfill for screen kinds) are unchanged.
- **Missing possessive apostrophes are repaired in code.** The composer sometimes writes "William Thackers home" (Langfuse trace `93613ee6…`; the research had no possessive to copy). The clarity block now asks for the apostrophe, and `restore_itinerary_possessives` (`core/reading_highlights.py`) repairs one only when the bare name is known from the same journey or the book names, the next word is a listed home, place or family noun, and no "the" comes before it. A real name that ends in s is never touched.

### Addendum (2026-12-13, ai-private#141): a film's story places are searched as hard as its filming places

A film journey mostly showed where the film was shot. The Great Gatsby (2013) came back with four Sydney days and one New York stop, and Brokeback Mountain with five Alberta days and one Wyoming town. The claims were right; the searches were lopsided. Three of the city researcher's four queries asked where the film was shot, and the landmark researcher asked only about filming, so a story city reached the composer with no spots of its own. `screen_v4` adds a search per story location, has the landmark researcher look for the real places that the story names in each setting city (or their documented real models), and tells the region analyzer to keep a story city as its own region when nothing was shot there. The research formatter now writes every place with its city and country: in a live run it wrote bare venue names ("Centennial Park"), so `keep_evidenced_screen_regions` found no evidence for the Sydney region and dropped it. The guards are unchanged: a "set here" stop still needs `literal`/`historical` + `grounding_source`, and an invented world still gets none. Two lines keep the change from overreaching: a spot where a scene was both shot and set is labeled both (the first draft cut Amélie's "set here" stops from 13 of 22 to 0 of 28 over three runs), and every researcher keeps to this title and year, never another film of the franchise (Star Wars 1977 had offered Skellig Michael, Lake Como and, on prod, Caserta). The screen eval gained `place_coverage` and the hard `no_other_work_places` to catch both failure kinds.

### Addendum (2026-12-14, ai-private#143): a story-only stop never says it was filmed

A "set here" stop with no filmed scene is a place where the story happens and nothing was shot. Its text must say so. `core/journey_rewrite.FILMED_CLAIM` treats filming wording on such a stop ("The film used these spaces…" at Sands Point, for a Gatsby shot in Sydney) as a text problem, and the existing text-only rewrite fixes it with the same stops. It is deliberately not part of the claim guards in `core/guardrails/screen_claims.py`: those demote a "set here" stop whose text describes filming to "filmed here", and a demoted stop with no scene is dropped, which would remove a true story place for a wrong sentence. `screen_v5` also tells the region analyzer to keep every listed filming and story place as a city of some region (Death Valley had been swapped for Van Nuys). The region evidence check also reads a region's own highlights for a multi-word evidence place that no region holds and that lies in the region's country, because the research may name a park by its spots ("Desolation Canyon") and a studio without its town ("Elstree Studios"); without that, prod dropped the Death Valley and Hertfordshire regions of Star Wars (1977).

## 50. Book Recommendations Name One Tie, Use Plain Names, and Never Say "Source Book" (2026-12-13)

### Context
The first book-recommendation eval (`bookrec_eval_20261210_164541`, prompt v12, flash-lite) passed 5 of 10 cases with no invented book. The failures were in the reader-facing text: false plot facts in two reasons, generic reasons with no tie to the journey or the book, titles and authors with a bracketed second title or name ("Pascal Mercier (Peter Bieri)"), and "your source book" in reasons (storyland-ai-private#130).

### Decision
Prompt v13 changes only `book_recommendation_formatter`: one concrete tie per reason (a journey city, or a named theme or character of the reader's book), no fact the researcher did not find, the plain English title and the cover name, and the book called by its title. A code backstop, `clean_book_recommendations` in `agents/book_recommendation_agent.py`, runs in `core/executor.py` after `filter_grounded_recommendations`: it drops one trailing bracketed part from `title` and `author` and replaces "source book" in `reason` and `description`. It runs after the grounding filter, so the filter still checks the formatter's own words against the researcher's.

### Trade-offs
- The cleanup cannot tell a bracketed original-language title from a bracketed part of the real title that ends the title. A title that ends in a bracket loses it; a title that is only a bracket is left as it was.
- "Source book" becomes the bare title, without italics: the reason is plain text.
- Whether a reason has a real tie and true facts is checked only by the eval's judge, not in code. (Since 2026-12-22 code checks that a tie is named; see the addendum.)

**Addendum (2026-12-22, storyland-ai-private#167): a book without a tie is dropped in code; the researcher keeps the shared model.** On flash-lite the researcher searched in 2 of 10 eval runs with prompts v12, v15 and v18 alike, so most reasons came from the model's memory.

- **Tried and not taken:** the researcher on `gemini-3.8-flash` searched every time and passed 8 of 9 books against 6 of 10, but an answer took a median of 21 seconds instead of 8 and cost about $0.10 instead of $0.02. The product decision was to keep the faster answer. The code for it is in this repo's history (614f4f2).
- `drop_untied_books` (`agents/book_ties.py`) reads each reason for the name of a journey city or a telling word of a saved theme, after taking out the reader's book title. A book with neither goes when at least 3 others have a tie. On 99 recorded reasons it drops 4 of the 8 bad ones and 2 of the 91 good ones, which say the theme in other words.
- It reads words, not meaning. The false claims in those evals were already in the researcher's notes, so comparing a reason with the notes would not find them.

## 52. Research Is Stored Apart From the Writing Prompts, and Each Place Is Its Own Row (2026-12-15)

### Context
The Discovery cache (ADR #15) keys on the whole active prompt file, so any version bump emptied it. Prompt versions v9 to v15 changed no book researcher, and each one still made every book search the web again. Evals turn that cache off, so they could not reuse research at all. The places themselves existed only inside one cached bundle per book, which a knowledge graph of places and works cannot read.

### Decision
**A second store, below the Discovery cache.** `services/research_store.py` is one SQLite file, `<CACHE_DIR>/research/research.db`, with two tables. The Discovery cache is unchanged and still answers first. When it misses, each researcher looks for its own saved answer before it searches (`agents/saved_research.py`). On a hit the saved answer is replayed into the graph, and the formatters, the region analyzer and the composer run as usual.

**One key per researcher, not one per book.** A key is a hash of everything that reaches that researcher: its rendered instruction (prompt text, the blocks it uses, title, author, vibe, taste, kind), its model, generation config and tools. The rendered text is hashed rather than the version label, so a composer, region analyzer, formatter, place→book, expansion or book-recommendation change leaves every key alone. A landmark prompt change re-runs the landmark researcher only. The city, landmark and author researchers read the book context, so their keys include the key of `book_context_researcher`: a change there searches all four again.

**Receipts travel with the answer.** Only an answer with search receipts (ADR #26) is saved, and the replay carries them, so the fail-closed check counts it as searched, which it was. An answer from memory is never saved: the researcher is asked again next time. The replay is marked, so logs say `search_grounding_reused` and the Langfuse generation shows zero tokens, zero cost and no queries.

**Nothing is saved until the run passes its guards.** Findings wait in memory until the book-identity check (ADR #35) and the region checks pass. If a run on saved research fails one of them, the saved answers are deleted, so a retry searches again. Places that an earlier good run wrote stay.

**Kept for good (Olga, 2026-12-16).** Findings and places have no expiry and no row limit. `found_at` is when the search ran, and neither reuse nor reformatting moves it. A field added to `PlaceEntity` later becomes a new column, so old rows survive. The Discovery cache above keeps its own 30 days: when an entry ends, the formatters run again on the saved research, without a search.

### The place entity
`models/research.py` `PlaceEntity`, one row in table `places`. Built by `core/research_places.py` from the formatters' schema-validated output, entry by entry, and only for researchers that searched.

| Field | Meaning |
|---|---|
| `id`, `finding_key` | Row id, and the saved answer it came from |
| `work_id`, `work_kind`, `work_title`, `work_creator` | The work; `work_id` is a hash of kind, title and creator, ignoring case and the spellings of ADR #53 and #54 |
| `name`, `kind` | `city`, `landmark`, `author_site`, or `location` (a film's filming or story place as one search string) |
| `role` | `in_book`, `model`, `experience`, `scenic_stop`, `route_point`, `mood_only`, `setting`, `author_site`, `filming_location`, `story_location`; `in_work` and `related_to_setting` for a film's landmarks |
| `label` | The formatter's own word (`museum`, `birthplace`, `in_book`) |
| `city`, `region`, `country`, `address`, `scene` | Null when unknown, never guessed |
| `sources` | Pages Google tied to the line or list item that names the place (JSON list of `title`, `uri`); empty when the receipts do not say |
| `agent`, `model`, `found_at` | Who found it and when the search ran (UTC) |

Two rows can name one real place: two researchers found it, or two works share it. Deciding that they are the same place is the graph's job. `id` is not a place identity.

### Trade-offs
- The place researchers also read the formatted book context, which is rewritten on every run and is left out of their keys. Hashing it would make every reuse a miss. A formatter change that would have steered the researchers does not search again.
- A thin search result now survives a writing-prompt change. It stays in use until a researcher's prompt, model or inputs change, or its row is deleted.
- A book's `primary_locations` are not saved as places: the list may hold an invented place or a whole continent. The city researcher covers the real ones.
- Source links are Google redirect URLs, which can stop working; the title is usually the site's domain.
- The file only grows, by tens of kilobytes per work.
- A run stopped by a timeout or an error saves nothing, although its searches were made.

## 53. Requests for the Same Book Share One Run (2026-12-15)

### Context
Finished discoveries are cached (ADR #15), but some books were still searched several times within minutes. Production traces showed why for two books. *Rebecca* ran three times in two minutes, and *The Notebook* ran twice in 44 seconds. Each run had finished and answered its reader before the next one began. Nothing timed out and nothing was cancelled. The later requests missed the cache because their key differed:

- **A travel pace.** The MCP tool `plan_trip` sends `preferred_pace`. Preferences have reached no prompt since 2026-12-08, but they were still part of the Discovery key, so `plan_trip` searched a book that `search_book_places` had just searched.
- **The author's spelling.** The third *Rebecca* request said "Dame Daphne Du Maurier" instead of "Daphne du Maurier".

Two requests that arrive at the same moment had the same cost, because the second one finds no cached result yet. No such pair was found in the traces from 2026-12-10 to 2026-12-15, but nothing in the code prevented it.

### Decision
**The key ignores preferences that reach no prompt.** `_discovery_cache_key` counts them only when `preferences_block` renders something. If preferences come back, they split the key again without a code change here. The session still stores them.

**One author has one key.** `common/author_key.py` drops case, accents, punctuation, extra spaces and a leading "Dame" or "Sir". The fold is the same as `journey_key` in storyland-services. The Discovery key, the research keys and `work_id` (ADR #52) all use it. It only builds keys: the reader and the researchers get the name as typed. Initials, "fils", "Jr.", "Lord" and "Dr." are never dropped. Titles got their own rule in ADR #54.

**A request for a book that is being researched waits for that run.** `core/shared_runs.py` holds the runs in progress, by Discovery key. The first request leads. The others keep their own job and session, show the leader's progress steps, and receive its result through the same replay as a cache hit.

| What happens | Result |
|---|---|
| The leader finishes | Every waiting request gets the result |
| The leader fails, times out or is cancelled, or its book is rejected | The first waiting request to come back leads a new run, and the others wait for that one |
| The result may not be cached (a film whose landmark search did not run) | It is not shared either; a waiting request runs its own |
| A waiting request is cancelled | Nothing changes for the others |
| A waiting request reaches `WORKFLOW_TIMEOUT` | It ends with the usual timeout error, and the run goes on |

A request joins before it reads the cache, and a run writes the cache before it closes. A request therefore cannot miss both. The table holds runs in progress only, so it cannot grow. With `CACHE_ENABLED=false` nothing is shared, because an eval that repeats a book needs separate runs.

### Trade-offs
- The runs are in memory, which is enough for one uvicorn worker. Several workers would need a shared lock, as the per-session locks already note.
- The timeout counts from a request's own start. A request that waited 60 seconds and then takes over has 60 seconds less.
- When every run fails, the waiting requests try one after another, so the last one waits longest.
- A cancelled run still saves none of its searches. It did not cause the repeats above. In the seven days to 2026-12-15, readers left 14 discoveries before the result: 12 within 4 seconds, the other two after 7.5 and 17 seconds. No discovery timed out.
- Entries whose author has an accent or punctuation ("J.R.R. Tolkien"), or that were stored with preferences, get a new key and are searched once more.

## 54. Every Paid Flow Keeps Its Answer (2026-12-15)

### Context
After ADR #40, #52 and #53 some requests still paid for an answer the service had already given:

- A journey was saved only for the first region of a book. A reader who picked the second region always started a new compose.
- The second reader of a book could miss the saved journey even for the first region (ai-private#131).
- `expand`, `local_atmosphere` and `recommend_books` each search the web, and none of them saved anything.
- "Rebecca" and "Rebecca: A Novel" were two books to the Discovery key.

### Decision
**Any one region is cached.** `_compose_cache_key` accepts every selection of a single region. A selection of several regions still composes fresh and is not stored, because few readers pick the same combination.

**Both readers send one composer prompt.** ADK saves the region analyzer's output without its null fields. A replayed discovery passes through `enrich_region_analysis`, which writes `place_key: null` for a region without an identity. The prompt contains the regions as JSON, so for such a region the two prompts, and the keys made from them, differed. `compose()` now enriches the regions it reads on both paths. The digest is also taken from the prompt with the title and author in key form, because two spellings now share one discovery. The composer itself still gets the title as typed.

**The three side flows share one store,** `<CACHE_DIR>/side_flows`, with the Discovery cache's backend, lifetime (30 days) and entry budget.

| Flow | What the key covers |
|---|---|
| `expand` | Title, author, target city, the chip's server-stored prompt, the places already in the journey |
| `local_atmosphere` | Title, author, location label, radius. Coordinates reach no prompt, so they are not in the key |
| `recommend_books` | Title, author, destination cities, themes |

The inputs are hashed, so a reader's location is never readable in a key.

**Each side flow has its own namespace.** `compute_side_flow_cache_version()` hashes the model, the flow's agent and schema modules, and only the prompt texts that flow sends (`SIDE_FLOWS` in `core/cache_version.py`). A new prompt version that does not touch a flow leaves its saved answers alone. A test fails if a flow starts to read a prompt text that is not listed. `models.itinerary` and `models.book` each serve two flows, so a schema edit empties both.

**The saved value is what the agents wrote, before any guard.** A hit writes it into the reader's own session and runs the same guards, merge and id stamping as a fresh run. For recommendations the researcher's text is saved too, because the grounding check needs it. The session ends in the same state as after a fresh run, and the in-progress flags and per-job locks work as before. If today's guards leave a saved answer empty, it is cleared from the session and the flow runs live.

**What is not saved:** an error, an answer with nothing for the reader (no new place, no city, no book), and an answer whose researcher left no search receipt. That last one is model memory, and the next reader deserves a search.

**One title has one key.** `common/title_key.py` ignores case, accents, punctuation and extra spaces. It drops a subtitle after ":" or a spaced dash only when the subtitle names the format and nothing else: "a novel", "novel", "the novel", "a novella", "a memoir". Any other subtitle stays, because it can be a different book ("Mistborn: The Final Empire"). Leading articles stay, symbols stay ("C++"), and so do marks that are letters rather than accents (Russian "й", Hindi vowels, Japanese voicing). The Discovery key, the research keys and `work_id` use it, always together with the author's key.

**These answers expire, saved research does not.** The compose and side-flow stores keep the Discovery cache's 30 days. Only the research store (ADR #52) keeps its rows for good. The side flows do not write to it, so an expired answer there means a new search.

### Saved research keeps up with the new title key
The research store had been saving rows since ADR #52 shipped, and they never expire. For a title with an accent, punctuation, a repeated space or a format subtitle, those rows carry an id that the new rule no longer computes. Two steps move them (Olga, 2026-12-18: move the ids first, then merge):

- **`work_id`, at every start.** `ResearchStore.migrate_work_ids()` runs when the store opens. It recomputes each place row's id from the row's own kind, title and creator. Each finding takes the new id of its old one. That is safe because the new title key folds the old one, so one old id never stands for two works. If a moved place repeats a place already saved under the new id (same researcher, kind, role, name and city), the moved row is dropped. Once every id is current the step changes nothing, so running it again is safe. No command is needed.
- **A finding's key, on first read.** A key hashes the researcher's rendered instruction, which is not stored, so it cannot be recomputed at start. `ResearchRun` also computes each researcher's key the old way, and tries it only when the new key misses. On a hit, `ResearchStore.rekey()` moves the finding and its places to the new key and deletes the old row. If the new key already holds a finding, that one stays and the places merge as above. An old key that is never read again keeps its row, with its id already corrected.

The backend's knowledge graph (storyland-services) is not affected. Its works have their own integer ids and title keys, and it does not read `research.db`.

### Does the compose budget still fit?
Yes. The disk budget is in bytes: 5000 entries × 32 KB = 160 MB. A saved three-city journey is about 4 KB of JSON (ADR #40). Even at 10 KB per journey, 5000 books with three regions each fit. The in-memory backend counts entries, so there 5000 means 5000 journeys.

### Trade-offs
- The same question gets the same answer for 30 days. A reader who asks for similar books twice in one journey now sees the same books.
- Two simultaneous side-flow requests for one answer both run. Only discoveries share a run (ADR #53).
- The compose cache goes cold once, because every digest changes. A Discovery entry goes cold once only if its title has an accent, punctuation, a repeated space or a dropped subtitle.
- A saved journey whose text breaks a wording rule is still rewritten on each hit (one text-only model call, no search), as before.
- The order of words, translations and numerals ("1984" and "Nineteen Eighty-Four") still make different keys.

## 55. The Place Cache Key Keeps the Country (2026-12-18, ai-private#114)

**Decision:** `normalize_place` turns a trailing ", <country>" into `|<country code>` ("Saint Petersburg, USA" ->
`saint petersburg|us`) instead of dropping it, and the place→book key prefix moves to `place2book:v3:`. The codes are
the backend's `_SUFFIX_COUNTRY` map (`qualified_key`, services#141), plus Spain. A place with no country keys as before.

**Why:** the answer depends on the country. With the country dropped, "Saint Petersburg, USA" and "Saint Petersburg,
Russia" shared one entry, and whichever was asked first answered both. On 2026-12-08 Langfuse shows a model run for the
Russia query at 13:54 UTC and none for the USA query, which was served Russia's books from that entry. The backend's own
caches had kept the country since services#141; this was the last store that merged them.

**Cost:** "Lisbon, Portugal" no longer shares "Lisbon"'s entry, so a qualified query runs once more before it is
cached. The prefix bump empties the cache once; the prompt is unchanged.

## 56. An Answer Says Whether It Was Cached, and a Caller Can Ask for a Cached Answer Only (2026-12-21, ai-private#152)

**Decision:** the gateway limits how many *new* searches a day it pays for, so it has to know which answers cost nothing.

- `POST /itinerary/discover` takes an optional `cache_only` (default false). The `regions` event carries `cached`: true
  when this request searched nothing, false after a run of its own.
- A `cache_only` hit streams the same events as any hit (`started`, `metadata`, `regions`, `done`). A miss streams one
  event, `not_cached`, and ends: no `started`, no `done`, no `job_id`. No session exists, so nothing can be composed.
- `POST /place-to-book` takes `cache_only` too, and its answer carries `cached`. On a miss it answers `cached: false`,
  `found: false` with no candidates, and writes nothing. A cached "no books here" answers `cached: true`, `found: false`.

**What counts as a miss:** no entry, an expired one, an entry that can't be read or holds no regions, the cache switched
off, and a film entry whose landmark search never ran, which no reader is served (ai-private#150). A run in progress for the same book
is a miss as well: `cache_only` neither waits for it nor joins it. An unreadable discovery entry is now a miss for a
normal discover too; before, it failed the request.

**Why `not_cached` is its own event:** an `error` event is a failed search to every existing consumer, and a miss is an
expected answer. The entry is read once, before the session is created, and replayed from that read, so an entry that
expires in between cannot start a paid run.

**A shared run counts as cached.** A reader who joins another reader's run (ADR #53) gets `cached: true`: the first
request already paid for the search.

**Limits:** a `cache_only` request still counts toward `RATE_LIMIT_REQUESTS` and holds an in-flight slot while it reads.
A service older than this change ignores `cache_only` and runs the full search, so the gateway may send it only once this
version is deployed. Such an answer has no `cached` key; a caller treats a missing key as a new search.

## 57. The Place a Reader Types Is Data, in the Prompt and in the Answer (2026-12-21, ai-private#8)

**Decision:** three layers, because none is enough alone.

1. **Clean** (`common/place_text.py::place_for_prompt`): letters, marks and digits of any script plus the punctuation that
   place names use; everything else is removed. The result is one line without braces, quotes, tags, links or hidden
   characters. Braces matter most: ADK fills `{name}` in an instruction from session state.
2. **Quote** (prompt v17): each place→book agent sees the place once, in a `<destination>` block declared as data. No other
   byte of any instruction or message depends on what was typed, and a test holds that through the real runner.
3. **Check the answer** (`core/place_to_book.py::ground_blurbs`): a `description` must pass the same rule as a title, because the
   formatter copies it from the research. A `why_it_fits` line needs half its words in the research, because the formatter
   writes it. The typed words count for neither: the researchers read them, so finding them in the research proves
   nothing. "The research" here is everything the formatter was handed. The title check is stricter and reads only
   researchers that searched, so a description can still come from a researcher's memory. Unbacked text is removed and the
   book stays, since its title passed its own check. A `maps_to`, `pick`, moment
   or kind line may name the place, so it goes only when it repeats seven or more typed words. An official name can be that
   long ("Saint-Rémy-de-Provence, Provence-Alpes-Côte d'Azur, France"), so a `maps_to` is first cut to its part before the
   comma: the place's own name, or a spot inside it. The book is dropped only when that part is other typed text.

**Why instruction-shaped text is not rejected:** no word list separates an attack from "Truth or Consequences" or
"Nothing, Arizona", and refusing real places is worse than the defect.

**Limits:** a researcher that is talked into writing something in its own words puts it into the evidence, so only
layers 1 and 2 stand against that. A repeat of fewer than seven typed words in a location or a guide line passes. An answer is cached under the attacker's own string, so no other reader gets it.

## 58. A Place Also Answers With Films and Series, Searched Beside the Books (2026-12-21, storyland-team-os#78)

**Context.** Readers also come to a place for a film. `POST /place-to-book` should return films and series too, each
marked as set there or filmed there, and its books must not change in any way. "The story takes place here" and "scenes were shot
here" read alike to a model, and a filming place sold as the setting is the mistake a fan notices first.

**Decision.**
1. `PlaceStoryResolver` (`core/place_stories.py`) extends `PlaceToBookResolver` and is what the API serves. Its parent
   answers the books; it adds `stories`. The films have their own graph (`create_place_to_story_workflow`: one researcher, one
   formatter), session and cache entry (`place2story:v2:<prompt version>:<place>`), and run at the same time. Putting films
   into the book researchers was rejected: longer research prompts made the model search less (v14), and every book
   answer would have changed.
2. `screen_claims` lists every proven claim: `set_here`, `filmed_here` or both (Olga, 2026-12-22: a film that is set and
   filmed in a place shows both labels). `screen_claim` is the first of them, `set_here` when it is there, for a reader of one claim.
   `maps_to` belongs to that first claim.
3. The researcher writes one fixed line per confirmed tie. A plain code node (`place_to_story_lines`) numbers those lines,
   and the formatter hands back numbers (`set_line`, `filmed_line`): it names no claim and copies no sentence. Copying long
   lines into JSON made the model loop (4 of 19 eval cases, 2026-12-22), so its answer is also capped at 4,096 tokens. Code
   keeps a claim only when its line names the title and then makes that claim about this place under its whole name
   (`supports_claim`): not "New York" for York, not a place that "stands in" for another, not a sentence with a "not" in it.
   The line must also speak about this very work (`line_works`): the heading above it, or the line itself, names the title
   with the draft's year and not the other kind. *In Cold Blood* is a film of 1967 and a miniseries of 1996, and a line whose
   passage does not say which one it means proves nothing.
   A claim without such a line is left out, never changed to the other one, and a title with neither is dropped.
   A researcher that answers without searching is asked again, up to 8 times in 4 runs, and told why.
4. `stories: null` means that nobody looked or the search could not be completed, and `[]` means that it found none.
   Finished books wait at most 8 s for their films. A slower search gives `null`, goes on for up to 90 s and is saved for the
   next request. A failed one gives `null` and is not paid for again for 10 minutes. `found`, `message` and `cached` stay about the books.
5. `PLACE_FILMS_ENABLED` turns films on; the default is off (2026-12-22). Off, the API serves the plain
   `PlaceToBookResolver`: no film search, no cost, `stories: null`, and films saved earlier are not read. The gateway has its
   own switch of the same name, so either service alone can keep films from readers.
6. When the book researchers that searched say that the place is invented (`says_place_is_invented`), `stories` is `[]`,
   whatever the film search found. An empty book search that says nothing of the kind is inconclusive (Luga, 2026-11-21): it
   touches no film, and it is not saved as "no books here" either.

**Consequences.** A place that is not cached costs one more search agent and one more formatter. An older gateway ignores
`stories`; a newer gateway reads a missing key as `null`. Whether a title exists is not checked here: the gateway checks it against TMDB. In
the eval of 2026-12-22 the claim check kept 44 of 46 titles; one of the two it dropped is a true film. The film search
was completed for only 9 of 19 places, which the numbered lines and the repeated tries are for: not measured live yet.
The check cannot catch a false line that the researcher itself wrote (*Gladiator* "was filmed in the Colosseum"). ADR #61 adds
the outside source that does.

## 59. Composed Text Never Carries a Control Character (2026-12-22, ai-private#99)

**Decision:** `core.extraction`'s `_finalize` removes every C0 control character except tab and newline, and DEL,
from each string of a composed itinerary and its suggestion chips (`common/control_chars.py`). It runs first in
`_finalize`, so the guards after it read clean text, and once more at its end, because later steps add text the first
pass never saw (book places backfilled from discovery, a screen work's `world_name` from research). It runs on every
path: the envelope, the legacy itinerary, the text fallback and a cache replay. A removal logs `composer_control_chars_stripped` once per composition, with the count and
the field paths (no reader text). The Langfuse plugin scores the trace `control_chars_in_output` when the run's raw
answer held any, and the scheduled eval counts such a case as the `composer_control_chars` defect.

**Why:** in one of three live v7 eval runs of *The Girl with the Dragon Tattoo* (2026-11-25, Langfuse trace 3d76dff3),
the composer's raw JSON wrote the escape `\u0006` for ö and å 14 times ("S\u0006dermalm", "G\u0006tgatan",
"Ryssg\u0006rden"); `json.loads` decoded it as written, so our parse did not create it. The composer's prompt gives it
these names as ASCII escapes (`S\u00f6dermalm`), because `core.prompts.build_composition_prompt` builds the prompt with
`json.dumps` and its default `ensure_ascii=True`. In that run the model answered in escapes too, and copied them
wrongly; in the other runs it wrote the letters. The letter can't be recovered (ö and å both became U+0006), so nothing
is guessed: the character goes and the name stays readable.

**Cost:** none. `core.extraction` is outside both cache namespaces on purpose (decision 40), so cached journeys are
cleaned when they are served and nothing is composed again. Sending the composer real letters (`ensure_ascii=False` in
`core.prompts`) would remove the trigger, but `core.prompts` is part of both namespaces: that change re-runs every
book's research and composition, so it waits for a spend decision.

## 60. A Title and an Author Are Cleaned Once (2026-12-23, ai-private#178)

**Context.** A place already has one clean form (ADR #57). A title and an author did not.

**Decision.** `common/label_text.py` cleans the title and the author when the request is read, in the validators of `DiscoverRequest`, `LocalAtmosphereRequest` and `WorkRef`. Every later step uses that text.

- **What goes:** characters that draw nothing, line breaks, curly braces, long piles of accents and long runs of punctuation. An author's name also loses symbols outside ASCII, like its key.
- **What stays:** letters, digits, accents, symbols and punctuation of every script, so an ordinary title or name is unchanged and keeps its cache entry. No cache version changes.
- **A title with nothing readable left** is a 422, like an empty one.

---

## 61. A Film's Place Label Needs Its Wikipedia Article (2026-12-25, storyland-ai-private#185)

**Context.** The researcher writes the SET and FILMED lines that `clean_stories` checks a label against, so that check proves only
that the model wrote the line. In the eval of 2026-12-22 it kept 10 labels of 117 that were false or had no source (*Friends*
filmed in New York). Olga's rule: films go on only when no false label is found.

**Decision.** After `clean_stories`, `confirm_stories` keeps a label only when a sentence of the title's English Wikipedia article says the same.
1. `core/wikipedia.py` reads the articles of all titles of a place in two requests: which of the usual page names exist, then their text.
   Reading page by page was throttled at once (HTTP 429). A page is the title's own only when its categories give that kind and year.
2. "Filmed here" is read in the opening section and in the parts about the making, "set here" in the opening section and in the parts about the
   story. **The rules list the wordings they accept; any other wording is no evidence.** Between "filmed" or "filming took place" and the place only
   place names, dates and a short list of words may stand, so "in Berlin because it could stand in for Moscow" proves Berlin alone. A plan, a denial, another
   work (italics, "a sequel", "the music video"), another town of that name ("Las Vegas, New Mexico") or a longer name ("New York Yankees") is no evidence.
   One "was never shot in" outweighs every other sentence.
3. A mention in a plot is not a setting ("a photograph taken in Rome"). "Set here" needs a sentence that says so, one of the opening section, one that
   opens there ("In Rome, …"), a first sentence of the plot in which somebody lives, works or arrives there, or two that put somebody in the place.
4. When Wikipedia cannot be read (an error, a timeout, an empty or malformed body), `stories` is `null`, "couldn't check", saved for 10 minutes. It is
   never `[]`, "no film here".
5. The key moved to `place2story:v2`, so an answer saved without this check is never read.

**Measured** without spend on 334 labels (`tests/fixtures/place_story_labels.json`): the 117 of the eval, 183 written down from general knowledge before
their articles were read, and 34 false ones from the review below. All 112 false labels are dropped. 117 of the 222 true ones stay, 54 of 107 in the
eval's part. Of its 87 titles, 46 keep at least one label.

**The review of 2026-12-25.** The first version refused a list of wordings and passed 78 of 78 false labels of its own set. Run on 327 other articles
against 82 places it still allowed about 20 false labels (*The Queen's Gambit* "filmed in Moscow"). The accepting rules were then read, sentence by
sentence, on four more sets of new articles: 7 false of 397, 4 of 299, 2 of 290, 2 of 198. Each class found was closed. These are labels that no model had to ask
for, so the rate in use is lower, but it is not proven to be zero: the paid run (storyland-infrastructure#234) is checked by hand.

**Trade-off.** Recall is given up for precision. A true label is lost when the article does not say it (*Sex and the City* filmed in New York), says it in words
that the check does not trust, or cannot be found under a usual name (*Kin*). The gateway's hand-checked titles do not pass through here.
Wikidata's filming locations (P915) could bring some back, but they carry the same kind of error, so they were left out.

---

## 62. The Reader's Location Is Data in the Near-Me Prompts (2026-12-25, ai-private#174)

**Context.** `POST /itinerary/local-atmosphere` put the reader's location label into both near-me agents' instructions (three times) and into the user message, uncleaned. Text after a place name could read as part of the rules, and a `{...}` in it would name an ADK state variable. ADR #57 fixed the same weakness for the typed place of place→book (ai-private#8); this flow was left out.

**Decision.** The label is treated like a typed place.

- **Cleaned once.** `UserLocation.label` goes through `place_for_prompt` (`common/place_text.py`): one line, at most 120 characters, no braces, quotes, tags or hidden characters, with real names in any script unchanged. A label with no name left is a 422. The executor and `create_local_atmosphere_agents` clean it again for callers that skip the API; cleaning twice changes nothing.
- **Quoted as data (prompt v19).** Each of the two `local_atmosphere` agents names the location once, inside a `<location>` block declared as data, and the rest of its text says LOCATION. The `local_atmosphere` user message no longer carries the label. v19 is v18 with only those three texts changed.
- **The saved outing keeps its key.** The label was a key input through the user message; from v19 the executor passes it to `_side_flow_key` directly, so an outing for Boston is never served one saved for New York.

**Tested** (`tests/unit/test_location_label_is_data.py`) with ai-private#8's attack strings on the real executor, graph and runner: outside the block, every byte each agent is sent is the one it is sent for New York.

## Summary: Key Architectural Patterns

| Pattern | Benefit | Trade-off |
|---------|---------|-----------|
| **Two-phase HITL** | User control, practical itineraries | Not fully autonomous |
| **Two-stage pipelines** | Anti-hallucination, type safety | 2x LLM calls |
| **Parallel discovery** | 3x speedup | Rate limit risk |
| **Exponential backoff** | Reliability on rate limits | Potential long waits |
| **Session state** | Cross-workflow data flow | Untyped dict |
| **Dual backends** | Dev speed + prod persistence | Config complexity |
| **Workflow timeout** | Safety net for hangs | Abrupt failures |
| **SSE streaming API** | Real-time progress, HITL preserved | Long-lived connections |
| **Transport-agnostic core SDK** | Library or HTTP consumption, same logic | Interface drift risk between gateway and API layer |
| **Failure status flag** | Terminal failures visible via /status, retryable | State must be persisted via `append_event`, not in-place mutation |
| **Gateway secret (ADR #10)** | Blocks direct access when deployed behind a gateway; fail-closed X-User-ID identity; empty secret is a fatal boot error by default | Health endpoint intentionally excluded; standalone dev needs explicit `REQUIRE_GATEWAY_SECRET=false` |
| **Local-atmosphere mode** | Lets readers feel a book without traveling; reuses pipeline pattern | Separate endpoint to maintain; LLM-side radius enforcement only |
| **Persistent versioned cache (ADR #15)** | Repeat lookups free + instant; deploy-safe self-invalidation | Real-API seam test; bounded disk growth |
| **Cross-job place_key (ADR #16)** | Same real place recognized across book jobs | Missed combine possible (never a wrong one) |
| **Harness-first CI (ADR #17)** | "Done" is mechanical: locks, ratchet, audit, pin | Lock/relock discipline on every dep change |
| **Sentry, no-tracing + scrubbed (ADR #18)** | Prod exceptions/logs visible with PII scrubbed | Logs/metrics are opt-out; no perf tracing (Langfuse owns tracing) |
| **G5-gated single-box deploy (ADR #19)** | Cheap, deliberate, port-22-closed-at-rest deploys | Single box = no horizontal redundancy |
| **Place→book + server-derived grounding (ADR #20)** | Reverse product flow; grounding labels computed, not self-reported | Two LLM hops; separate endpoint |
| **Abuse/ops hardening (ADR #21)** | Token spend protected; bounded stores; honest tone; per-branch traces | More knobs to configure |
| **Shared run harness (ADR #22)** | One ADK-facing scaffold for all flows; explicit per-flow error policy | Flow bodies are nested generators; policy lives in `GuardSpec`, not inline |
| **ADK 2.x, template-first (ADR #23)** | Supported line; CVE ignores retired; public-API plugin; bisectable stages | Deprecation warnings until the graph rewrite; fresh session DB at cutover |
| **Graph workflows + `book_to_place` naming (ADR #24)** | Explicit edges, no deprecated templates; primary flow named; semantics test-pinned | Factory renames; Langfuse trace names change |
| **Per-session lock + merge re-validation (ADR #25)** | No double-billed Gemini calls on overlapping requests, incl. delayed chip replay; a degraded merge never reaches `/status`; lock registry now bounded | Word-boundary city match is a capitalization heuristic, not a gazetteer |
| **Search-grounding receipts + fail-closed discovery (ADR #26)** | A claim the product cannot support is demoted rather than shipped at full confidence; skip rate measurable per researcher; enforcement and the metric give one answer on an unobserved receipt | User-visible downgrade at today's 46% skip rate; a wholesale instrumentation fault demotes everything (loud, by design); one cold-cache window at the `v3` bump |
| **Union eval reads + `eval_id` case key (ADR #27)** | Read side migrates alone and stays total at every step of the Nov 16 cutoff; a run-scoped id can never silently disable the per-case cap; an incomplete read refuses rather than answering short | Calibration depends on a metadata key, not an API field; a missing `eval_id` or a truncated run stops the build rather than degrading it |
| **Composer truncation at the model boundary (ADR #29)** | A cut-off envelope is retried once, then a clean transient error; never half-recovered; counted as an eval defect | Local-atmosphere composer not yet covered; a retry costs one more composer call on that rare path |
| **Persistent place→book cache (ADR #30)** | A restart costs no repeat AI runs; a failed check is never remembered as "no books here" | In-place prompt edits wait out the 30-day TTL unless the version or key prefix is bumped; the gateway still holds a failed check for 1h |
| **Work kind on the AI contract (ADR #31)** | Films and series ride the same pipeline; a book request, its metadata event and its cache key are byte-identical | Book fields and `work` coexist on the wire; film prompts are a later story |
| **Screen claims need evidence (ADR #34)** | A film/series stop is "set here" only with a cited, research-traced source | Unsupported "set here" ships as "filmed here" + vibe: under-claims, never over-claims |
| **Work kind on every trace (ADR #37)** | Screen journeys filter apart from books in Langfuse (`work_kind:<kind>` tag + metadata, overlay hash on films) | Only discovery and composition carry a screen kind; other runs say `book` |
| **Cancellation-safe session DB (ADR #32)** | A dropped SSE stream returns its pooled connection; caller cancellation is unchanged | One wrapper method per ADK DB call to keep in step on upgrades |
| **Shielded cancel cleanup + abandonment count (ADR #39)** | A dropped stream still marks its job failed / clears its in-progress flag; each early close is one countable info line | The dying response waits up to 5 s for the cleanup |
| **Reader-wait latency report (ADR #33)** | First-region and full-journey p50/p95 from Langfuse, never a fake 0 s | Fresh runs only, measured inside the agent service (no be hop or SSE delivery) |
| **Book-identity guard (ADR #35)** | A title the search resolves to a different work stops with BookNotFound ("did you mean …?") instead of a trip for that other book | Runs after the full discovery graph; trusts the model's label (fails open when silent) |
| **Screen prompts as an overlay (ADR #36)** | A film or series journey gets its own instructions on the same graph; a book journey does not move by a byte | Overlay edits re-key film entries only; a book version bump also changes the film text the overlay does not replace |
| **Compose cache (ADR #40)** | A reader who opens a book the site offers gets the first journey without a composer call; every guard still runs on the replayed envelope | The same journey for every reader of that book for the TTL; one more on-disk store |
| **Reading highlights (ADR #41)** | Bolded names are exact and cost nothing; the model adds one checked fact per field | Bolds only names discovery returned; a first name shared with a common word can over-bold |
| **Research store (ADR #52)** | A writing-prompt change searches nothing again; each place is a row linked to its work | Formatter changes no longer trigger fresh research; the file only grows |
| **Shared runs (ADR #53)** | Simultaneous requests for one book cost one run, and a waiting request takes over when that run fails | In memory, so it covers one worker only |
| **Side-flow cache (ADR #54)** | A repeated expansion, local outing or book recommendation costs no model call, and a prompt change empties only its own flow | The same answer for every reader who asks the same thing for 30 days |
| **`cached` + `cache_only` (ADR #56)** | The gateway charges its daily search limit only for new searches | One extra request on a miss |
| **Typed place as data (ADR #57)** | Text typed as a place cannot change an instruction, and cannot reach the reader as a book blurb | Prompt v17 empties the discovery and compose caches once |
| **Films beside the books (ADR #58)** | A place answers with films marked set or filmed there, and its books do not move by a byte | One more search and one more model call for a place that is not cached; a true film whose sentence the check cannot read is dropped |

These patterns work together to create a **reliable, performant, and user-friendly** multi-agent system for generating literary travel itineraries.

## Rewriting a saved journey's text, keeping its stops (2026-12-10, services#378)

### Context
Olga: «Мы все пересчитываем… И текст тоже переписываем.» All 35 Library journeys go to prod with current text. For nine of them, a fresh composition was worse than the old journey: it lost Glenfinnan Viaduct and Loch Shiel, Richmond and Charlottesville, or Hathersage. The old stops are worth keeping; the old text ("This itinerary…", budget lines) is not.

### Decision
`POST /api/v1/itinerary/rewrite-text` (gateway secret, like every internal route) takes a saved itinerary and the work. It returns the same itinerary with new reader-facing text: headline, opening, each town's overview, each stop's reason, hook and tip (`notes`), and the travel note. The opening starts with the work's own first move ("Follow Gaby and his fellow refugees from…"), never "This journey…" (QA 156). `core/journey_rewrite.py` makes one Gemini call (the service's `MODEL_NAME`) with `JOURNEY_CLARITY_BLOCK`. Code then:
- merges the texts back by position;
- checks that towns, stops, order and days are unchanged;
- strips markdown and restores place-name case;
- picks the highlights again;
- refuses the old language ("This itinerary", "Tailored for", "your preference", budget, pace, travel style) anywhere in the journey's prose, the tips included (QA 155: The Keeper kept "moderate budget" five times in its tips); names and addresses are not checked;
- keeps the opening about the story: it may not use the words journey, trip, route, itinerary or tour at all, and no sentence of the headline, a town's overview or the travel note may start with "This journey / The route…"; "You will see…" is refused everywhere (QA 156 and 161: told only "do not start with This journey", the model moved it to the second sentence). The word "trip" is refused in every prose field (QA 162: the site says "journey"). A refusal names the field, and the retry quotes it. Before the first call, the same checks run on the old text, and the prompt lists the banned phrases it found there ("real", "You will see", "reflects"): the model otherwise copies them from the text it rewrites;
- refuses stock travel wording: the clichés of storyland_marketing's ANTI-AI-WRITING-GUIDE §1, §1b ("real", "actual", "genuine", "authentic", "truly") and §1c (rugged, towering, grandeur, lush, bustling, iconic…), and a place said to "reflect / echo / mirror / evoke / represent / symbolize / embody" a theme (QA 167). The work's own title is not checked, so "The Enchanted April" stays;
- refuses a claim of proof ("documented", "confirmed", "proven") in a stop whose `grounding_source` is not a link, and clears a source line that cites nothing a reader can find ("Documented local history regarding…"; a chapter reference or a link stays; QA 168);
- refuses a year the old text does not give (QA 169: "Ayn Rand visited Ouray in 1951" came from the prompt's own example; 1816 and 1985 arrived with no source), an opening made of commands to the reader ("Follow…", "See…"), a model claim stated as fact in the opening, headline, an overview or the travel note when the journey's own stops only attribute it ("served as the physical model for Galt's Gulch" next to a stop's "readers often name…"; a model the stops state plainly, such as Cowan Bridge for Lowood, is left alone), and "in/at the heart of";
- refuses broken characters (`%xx`, U+FFFD, control characters).

**The full composer uses the same rules (QA 186, 2026-12-11).** A fresh journey on prod still opened with "Follow… See…" and said "eerie" and "sinister": the composer prompt already asks for plain words, but nothing enforced it. After extraction and the screen checks, `WorkflowExecutor._clean_journey_text` runs `text_problem()` on the composed itinerary. When a rule is broken, one text-only rewrite runs: same stops, the prompt names the composed text's banned phrases, and each retry quotes the refusal. If the rewrite still fails, the composed journey is kept, so a reader never loses a journey to this check. A clean journey makes no extra call. The composer's rewrite is told the journey has no travel note (`travel_note=None`): it asks for none and drops any the model writes (QA 186 on staging: all three tries of a fresh Jamaica Inn were refused for an invented "This journey…" travel note, so the fallback kept the bad text). A cached composition goes through the same check on replay, so a journey composed before this rule is cleaned when it is served; the compose cache needs no new version. `ExecutorConfig.journey_text_check` is off by default, which keeps unit tests hermetic; `from_config` turns it on for the app. The mood words eerie, sinister, haunting, brooding and ominous joined the stock list with this change.

An unusable answer is tried again, up to three calls in all; each retry tells the model why the last answer was refused. Then the route answers 422 with the reason. storyland-services' regeneration script calls it with `propose --text-only`.

### Trade-offs
The new text is written without new research, from the old text and the model's knowledge of the work. Every rewritten journey goes through the same before/after review as a recomposed one.
