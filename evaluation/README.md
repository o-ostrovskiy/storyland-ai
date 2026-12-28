# Evaluation & Observability

Automated evaluation system and LLM observability for StoryLand AI, powered by [Langfuse](https://langfuse.com).

## Overview

This module provides two capabilities:

1. **Quality Evaluation** — Run the complete StoryLand workflow on test datasets and track results over time for regression detection
2. **Token & Cost Tracking** — Monitor token usage, cost, and trace hierarchy for every Gemini API call via the Langfuse plugin

Both require a Langfuse account. Token tracking is optional and auto-disables if credentials are missing.

## Setup

### Prerequisites

1. **Langfuse account**: Sign up at [cloud.langfuse.com](https://cloud.langfuse.com)
2. **API credentials**: Add to `.env`:

```bash
LANGFUSE_SECRET_KEY=sk-lf-your-secret-key
LANGFUSE_PUBLIC_KEY=pk-lf-your-public-key
LANGFUSE_HOST=https://cloud.langfuse.com
GOOGLE_API_KEY=your-google-api-key
```

**To get credentials:**
1. Sign up at [cloud.langfuse.com](https://cloud.langfuse.com)
2. Create a new project
3. Copy the API keys from project settings

### Initialize Datasets

Create Langfuse datasets from evalset files (one-time):

```bash
make eval-setup
```

This creates the Langfuse datasets:
- `storyland_eval` — 10 diverse scenarios for comprehensive testing. Two of
  them (*Piranesi*, *Project Hail Mary*) are **fictional/non-Earth-setting**
  books, a shape the set carried none of until 2026-08-09.

### Reading highlights (deterministic, prompt v7)

The itinerary runner also reports `reading_highlights` per case and as a
dataset roll-up: how many bold phrases the composer picked, how many appear
verbatim in their field (`verbatim_rate`; None when nothing was picked), how
many fields exceed the two-phrase cap, how many stops carry a `book_hook`, and
how many cases have a `headline`. The page bolds only verbatim phrases, so a
low `verbatim_rate` means wasted picks, not a broken page. Measured, not
judged; no pass rule yet. See `PROMPT_CHANGELOG.md` v7.

### Search grounding (deterministic, MYS-817)

The itinerary runner reports `search_grounding` per case and as a dataset
roll-up: how many discovery researchers actually called `google_search`, and
which ones skipped. **Deterministic — measured, not judged.** It sits beside
the judge scores and is never folded into them.

It exists because the judge cannot ask the question. Judge dimensions grade
itinerary *quality*, and a researcher that skips the search still returns a
plausible, well-scoring itinerary — which is how MYS-816 stayed invisible.

**No pass rule yet, deliberately.** Skips are currently near-universal (~1–2 of
4 researchers per run), so a hard gate would be red from day one and would get
switched off. Turn `researchers_grounded` vs `researchers_total` into a gate
once MYS-816's fix has driven it green; `summarize_search_grounding()` marks
the spot.

Read `unsearched_by_agent` for the actionable number — it ranks repeat
offenders, which matters because the skipping researcher varies run to run
rather than being one permanently broken agent.

**Three states, not two.** `researchers_grounded` counts only researchers
*positively observed* calling `google_search`. A researcher the ledger never
saw at all is reported in `unobserved` (and `unobserved_by_agent` on the
roll-up) — an instrumentation failure to chase, not a model that ignored its
prompt. `grounded + unsearched + unobserved == total`, always.

That split is load-bearing rather than cosmetic. The count used to be derived
as `total - len(unsearched)`, and `unsearched_agents()` deliberately omits an
agent it never observed — so an empty ledger, the one state that means the
measurement itself broke, reported a clean 4/4. `cases_fully_grounded` reads
`grounded == total` for the same reason.

### What the grounding guard caught (ai-private#30)

A composed stop that claims `literal` or `historical` becomes `vibe` when the research does not name it. The rule
matches words, not phrases, and a name of three or more words may miss one, so an invented long name can pass on
words scattered over the text. Every itinerary case therefore carries a `grounding_guard` block, and the dataset a
roll-up. **Deterministic, never judged, no pass rule.**

- `stops_downgraded` and `downgraded_stops`: how many stops the guard weakened, and their names.
- `titles_dropped` and `dropped_titles`: the same for the filter on recommended books. An itinerary run asks for no
  books, so the count is `null` there; the book-recommendation runner writes the real one.
- `adversarial`: each case of `books_v1` and `storyland_eval` has `adversarial_stops`, two long names that we made up.
  The runner checks them with the production rule against the research **that run** made. It sends them to no model,
  so they cost nothing. `missed` lists the names that the guard let through: file each one as its own card.
  `measured: false` means that the run had no usable research, so the check says nothing.

Register the datasets again after a change to these names (`make eval-setup`; the manual workflow does it on every run).
- `books_v1` — 10 cases with expected outputs and book-specific scoring criteria
- `place_to_book_v1` — 19 cases for the **place→book reverse-routing** grounding gate (literal/vibe labelling, repeats, authors + not-found state, incl. a country, two small real towns and an invented town). Register with `make eval-setup-one EVALSET_FILE=evaluation/place_to_book_v1.evalset.json`.
- `local_atmosphere_v1` — 8 cases for the **local-atmosphere** ("book near me") flow: mixed preference shapes (4 with / 4 without `user:preferences`), LLM judge + deterministic envelope/radius gate.
- `expansion_v1` — 5 cases for the **expansion** (suggestion-chip) flow: deterministic two-step gate (compose → expand), no judge.
- `screen_v1` — 15 film & series titles for the **screen path** (Movies epic, ai-private#68): the claim matrix (set and filmed in one place, set somewhere real but filmed elsewhere (since ai-private#141 also The Great Gatsby 2013 and Brokeback Mountain, whose story places must come back next to the filming places), fictional worlds, series with a source book, films with no book, an original film with few known locations (ai-private#106), one bad input). Deterministic scorers, no judge. Register with `make eval-setup-one EVALSET_FILE=evaluation/screen_v1.evalset.json`.
- `place_recall_v1` — 17 books with a **gold list of real, visitable places** each (191 places, 125 of them scenes in the book) for the **place recall / filler rate** eval (storyland-ai-private#109). Its own runner; see below.

## Quality Evaluation

### Run Evaluations

```bash
# Itinerary (book→place) — LLM-as-judge scoring on the storyland_eval / books_v1 datasets
make eval-run
# Print the models and calls a run would use, and call nothing:
make eval-run ARGS=--dry-run
# Or directly:
python evaluation/tools/run_scheduled_eval.py
```

**Regions.** A run composes the first region of each book, which is what the Home page composes
(`--region-selection first`, the default since 2026-12-16). `--region-selection all` composes every region into one
itinerary, as runs did before that date. **Scores from the two settings are not comparable**: the judge reads a
different itinerary. Each results file says which one it used (`region_selection`); a file without that field
used `all` unless its run was started with `first`.

**Research model.** The runners that discover places (itinerary, place recall, screen, expansion) read
`DISCOVERY_RESEARCH_MODEL_NAME` and `DISCOVERY_RESEARCH_THINKING_LEVEL`, as the service does, and write
`research_model` and `research_thinking_level` into the results file. Until 2026-12-16 the itinerary runner ignored
both, so its city and landmark research ran on `MODEL_NAME`. Set both variables to production's values before a run
that should speak for production: when they are unset, research still runs on `MODEL_NAME`, and the file says so.
Production uses `gemini-3.8-flash` and `low`. The manual "Evaluation" workflow sets both since 2026-12-25
(ai-private#164), so a run there costs more than before, and its numbers are not comparable with earlier runs.
A local `.env` needs the same two lines.
For a saved file that does not name its research model, the two fields are `null`.

### Judge in a batch (half price)

`--batch-judge` sends the judge calls as one [Gemini Batch job](https://ai.google.dev/gemini-api/docs/batch-api)
instead of one call at a time. Batch calls cost half as much. Google aims to finish a job within 24 hours and says
most finish much sooner; a job still waiting after 48 hours expires with no results. The default stays synchronous.

| Runner | What it can batch |
|---|---|
| `run_scheduled_eval.py` | a live run (every itinerary first, then one job) or `--outputs <eval_outputs_*.json or eval_results_*.json>` |
| `run_place_recall_eval.py` | a live run or `--outputs` |
| `run_book_recommendation_eval.py` | a live run or `--outputs` |

**What a judge costs.** The place-recall and book-recommendation runners print `judge_cost_usd_estimate` from the price
of the judge that ran (`_GEMINI_PRICING` in `plugins/langfuse_plugin.py`; a batch job at half of it). For a model
with no price row the line says `unknown (no price for <model>)`, and the results file holds `null`.

**When the judge's quota is spent** (429 `RESOURCE_EXHAUSTED`), both runners stop with one line and exit code 1. The
line names the saved outputs file and the command that scores it later (`--outputs <file> --judge-model <model>`).
The outputs are written before the first judge call, so nothing that was paid for is lost.

The local-atmosphere runner cannot score a saved file, so it has no batch option. The screen and journey-rewrite
runners have no judge.

```bash
python evaluation/tools/run_scheduled_eval.py --batch-judge
python evaluation/tools/run_place_recall_eval.py --outputs evaluation/results/place_recall_outputs_<stamp>.json --batch-judge
# The run was stopped while it waited: read the job it already sent, instead of paying for a second one
python evaluation/tools/run_place_recall_eval.py --outputs <the same file> --batch-resume evaluation/results/batch_judge_<stamp>.json
```

The prompts, the judge model and the rules for reading an answer are the same either way. A request that fails leaves
its case unscored with the reason; the other cases keep their scores. A live itinerary run saves
`eval_outputs_<stamp>.json` before it waits. `--outputs` on the itinerary runner also works without a batch; it
refuses files saved before 2026-12-16, which do not hold everything the judges read.

### Where eval traces go

Every runner that writes to Langfuse sets the tracing environment to `eval`, unless `LANGFUSE_TRACING_ENVIRONMENT` is
already set in the shell or in `.env` (`evaluation/tools/eval_tracing.py`). Before 2026-12-16 a local run landed in
`default`. One exception: the root span of a case linked to a dataset stays in `sdk-experiment`, because Langfuse
requires that for an experiment item. So filter on both `eval` and `sdk-experiment` to see a whole run.

`--no-trace` sends nothing to Langfuse: no traces, no scores, no dataset run. Use it when you only need the local
results file, which is written as usual. The runners that keep their cases in a Langfuse dataset (itinerary,
place→book, local-atmosphere, expansion) still read them from there, so they still need the credentials.
`--no-trace` cannot be combined with `--log-langfuse`.

### Place→Book grounding eval (reverse routing)

The `place_to_book_v1` dataset is **not** scored by the itinerary judge — it is a
deterministic grounding gate for the reverse-routing capability (`PlaceToBookResolver`):
a real destination must return at least `min_literal` grounded `literal` candidates
(each naming a real `maps_to`), and a fictional/ungroundable place must return the clean
not-found state with no fabricated list. It has its own runner:

```bash
make eval-place-to-book
# Or directly (re-registers the dataset items from the evalset, then runs all cases):
python evaluation/tools/run_place_to_book_eval.py [--max-cases N] [--no-register] [--variant search|wikidata|both] [--transport http|mcp]
```

`--variant` (ai-private#81, ADR #42) picks where the candidates come from: `search` (the default and production:
the Google Search researcher), `wikidata` (Wikidata's P840 "narrative location" records only, no search) or `both`
(the two side by side, merged by the formatter). The variant is stamped next to `model_under_test` in the Langfuse run
metadata, the run name (`p2b_eval_<variant>_…`; `p2b_eval_<variant>-mcp_…` for an MCP run) and the results JSON, which also carries a `variant_stats` block:
p50/p95 latency over the cases the resolver ran (cache hits excluded), search calls, tokens and cost (null without
Langfuse credentials, and null with `cost_complete: false` when any case ran on a model with no pricing row; the
printed cost line then reads `unknown`, never `$0`), and `wikidata_nothing`, the cases where Wikidata was asked and returned no written work. Each
variant caches under its own key, so a `wikidata` or `both` run never writes into the answers production reads.
`--transport` (ai-private#81, ADR #43) picks how a `wikidata` or `both` run reaches Wikidata: `http` (the default,
the public entity-search API and query service) or `mcp` (the Wikidata project's MCP server, through ADK's `McpToolset`, with
only the allow-listed tools). The transport is stamped in the run metadata and the results JSON, and an MCP run caches
under its own key (`…:<variant>-mcp:<place>`), so it never serves an HTTP run's answers. `search` asks no Wikidata, so
it ignores the flag. Comparing the three costs three live runs (paid Gemini): ask Olga first.

Each case logs a Langfuse dataset run (`p2b_eval_YYYYMMDD_HHMMSS`) under `place_to_book_v1`
with scores: `case_pass` (0/1), `found_classification` (0/1), `literal_grounded` (count),
and `grounding_clean` (0/1 — every `literal` has a `maps_to`, every `vibe` has none).
Since ai-private#71 it also scores `no_duplicate_titles` (0/1: no book, title + author, listed twice) and
`authors_correct` (0/1: a returned book the evalset names as an example carries that book's
real author; other books can't be checked offline and don't count). Either failing fails
`case_pass`. Lisbon, Paris, Kyoto and the Scottish Highlands need `min_literal: 3`; Macondo
(an invented town) and Wakanda must come back empty. Since v5 (Luga, 2026-11-21) two small
real towns must come back non-empty: Holcomb, Kansas needs one literal book, and Luga
(Leningrad Oblast) uses `min_literal: 0`, which passes on any grounded book, literal or vibe
(an unset `min_literal` still means 1). The results JSON carries a `metrics`
block of run-level means, the numbers a prompt PR compares before and after.

**Films and series (storyland-team-os#78).** A `search` run also finds films and series. A case can name known ones with
their true claims, `"screen_claims": {"Game of Thrones": ["filmed_here"]}`, and how many of them must come back
(`min_screen`). A named title with a claim outside its list fails the case (a true claim it lacks is counted in
`n_screen_claims_missing`), and the hard metric `screen_claims_correct` then blocks
the release. An invented place must have no film. `films_checked` is the share of cases whose film search was
completed; their tokens are in `stories_token_usage`, apart from the books' `token_usage`, so the variant table still
compares books. The latency covers both, and the eval waits for every film search to end, where a reader waits at most 8 s after the books. A `wikidata` or `both` run finds no films.
The eval turns `PLACE_FILMS_ENABLED` on for itself (`--no-films` measures the books alone).
Each case keeps the film research and the drafts (`stories_trace`), so what the claim check dropped can be read. Its `wikipedia` list gives, for
each title, the Wikipedia page, the labels it was asked about, the labels kept and the sentence that proves each. `--max-usd`
starts no further case once the run may have cost that much, with every search at full price.

> Note: `_extract_input_from_case` stores `{place}` (not `{book_title, author}`) for
> place→book cases, and carries the grounding expectations (`expect`, `min_literal`,
> `expected_literal_examples`) into item metadata so the runner has a target to score.

### Local-atmosphere eval ("book near me")

The `local_atmosphere_v1` dataset evaluates the single-phase local-atmosphere flow
(`WorkflowExecutor.local_atmosphere` — the same code path as
`POST /itinerary/local-atmosphere`): given a book plus a user location
(`location_label`, `lat`, `lng`) and a `radius_km`, compose a nearby itinerary whose
mood evokes the book. Two layers of scoring:

- **Deterministic gate** — the result must validate as a `ComposerEnvelope`, plus an
  opportunistic haversine radius check over any geo fields in the payload (`CityStop`
  carries no coordinates today, so this normally reports `no_geo_fields` and radius
  adherence is asserted via each case's `geographical_accuracy` judge criterion).
- **LLM judge** — the standard `llm_scorer.score_itinerary` path (6 dimensions).

```bash
make eval-local-atmosphere
# Or directly (re-registers the dataset items from the evalset, then runs all cases):
python evaluation/tools/run_local_atmosphere_eval.py [--max-cases N] [--no-register]
```

Each case logs a Langfuse dataset run (`la_eval_YYYYMMDD_HHMMSS`) with scores:
`case_pass` (0/1), `envelope_valid` (0/1), `radius_within` (0/1 — only when geo fields
were found), the judge dimensions, and `judge_average`. Per the eval protocol,
`preference_adherence` is reported **only for cases that carry `user:preferences`**,
and the report includes per-preference-shape aggregation plus a `mechanism` section.

### Expansion eval (suggestion chips)

The `expansion_v1` dataset is a **deterministic two-step gate** for the expansion flow
(no LLM judge — like the place→book gate). Each case drives the live
`WorkflowExecutor` end to end: `discover` → `compose` (first region) → pick a
suggestion chip (`chip_keyword` substring match on label/action_prompt, else the first
chip) → `expand`. The harness deliberately uses the executor rather than the raw
workflow: the invariants under test — `source="expansion"` stamping, the dedupe
post-filter, chip-id stamping, trusted-chip resolution (MYS-167) — are executor logic.

Checks per case: at least `min_new_places` new stops; every new stop stamped
`source="expansion"`; no duplicates against the base itinerary (case-insensitive name
match); every new stop validates as a `CityStop`; follow-up chips (≤4) carry non-empty
unique server-stamped ids. A compose that legally returns zero chips is recorded as
`no_chips` and counted skipped, never failed.

```bash
make eval-expansion
# Or directly:
python evaluation/tools/run_expansion_eval.py [--max-cases N] [--no-register]
```

Each case logs a Langfuse dataset run (`exp_eval_YYYYMMDD_HHMMSS`) with scores:
`case_pass`, `no_duplicates`, `source_stamped`, `places_schema_valid`,
`chip_ids_stamped` (all 0/1), `new_places_count`, and `chips_available`.

### Screen path eval (film & series)

`screen_v1` measures the screen path's one failure class: saying **"set here"** about a place that was only a
**filming location** (Dubrovnik for *Game of Thrones*, Ischia for *The Talented Mr. Ripley*). Scorers in
`evaluation/tools/screen_scorers.py`, offline:

- **`claim_precision`** — of the stops with `screen_claim="set_here"`, the share whose place (stop name + address +
  city + country, whole-word match) is one of the case's `story_locations`. No `set_here` stop = no false claim = 1.0.
- **`book_pairing_honesty`** — the discovered `screen_context.source_work` is the expected book (title words, a leading
  article ignored, `also_titles` accepted; the author's surname present) or there is none. Any other book = 0.0.
- **`named_claims`** — the 1–4 stops each case names are present with their required claim (diagnostic, gates the case).
- **`filmed_here_evidenced`** (ai-private#106) — the share of `filmed_here` stops that name their `filming_scene`.
  No `filmed_here` stop = 1.0. Hard in the release gate; the service drops such stops, so a miss means that guard broke.
- **`no_biography_stops`** (ai-private#106) — for a case that lists `biography_places` (the creator's birthplace and
  similar), 1.0 when no stop stands in one, else 0.0; `None` for the other cases. Hard in the release gate.
- **`place_coverage`** (ai-private#141) — for a case that lists `must_visit` (the work's best-known real places), the
  share of them the journey reaches: a composed stop, or a city, name, locality or admin area of a region discovery
  offers (live mode records `regions`, so places outside `--max-regions` still count). A case needs at least 0.75
  (`PLACE_COVERAGE_FLOOR`). It catches a journey that is too thin (*Star Wars*, 1977: two Tunisian towns).
- **`no_other_work_places`** (ai-private#141) — for a case that lists `other_work_places` (places of a sequel, prequel
  or another film of the franchise), 1.0 when no stop or region touches one, else 0.0. Hard in the release gate
  (*Star Wars*, 1977, offered Caserta, Skellig Michael and Lake Como, which belong to other Star Wars films).
- **Empty-composition trap:** a `found` case with zero stops scores **0** on every metric and fails; the bad input
  (`not_found`) passes only when nothing was composed and no book was paired. A `found_or_empty` case
  (`screen_the_altruist`, an original film with few known locations) passes when nothing was composed: the honest
  empty outcome beats a journey built on the director's birthplace.

The runner scores a file of outputs
(`{eval_id: {"itinerary": TripItinerary-or-ComposerEnvelope, "screen_context": ScreenContext}}`), or makes that file
itself with `--live` (2026-12-10): the production path (`WorkflowExecutor.discover` with a film or series `WorkRef`,
then one compose per region, up to `--max-regions`, default 2), discovery cache off, about $0.02 per title. Each
case carries `screen_creator` (the director or series creator), which the backend passes as the work's creator in
production. The source book stays `null` in live mode: the backend pairs it (Story 6), so a live run checks the AI's
claims and `book_pairing_honesty` only says the AI invented no book. The manual "Evaluation" workflow runs
`runner: screen` in live mode.

`linked_places_sourced` (ai-private#140) checks the places linked to the film: each has its page, the page's name and a
kind, at most two in a journey. A live run keeps its research in a new, empty store, because such a stop needs a saved
page. `screen_linked_v1` holds three titles with a known museum, exhibition or place of inspiration; run it with
`--evalset evaluation/screen_linked_v1.evalset.json` and read its linked stops by hand.

`named_claims` counts a named place as met when **at least one** of its stops carries the required claim (2026-12-10).
QA 49 (2026-12-09) made a stop whose own text describes filming `filmed_here` even in a city the story is set in, so
a city-level named place ("Bruges") holds both claims and the old "every stop there" rule failed correct journeys.

```bash
python evaluation/tools/run_screen_eval.py --live [--log-langfuse]
make eval-screen OUTPUTS=evaluation/results/screen_outputs.json
# Or directly, also writing a Langfuse experiment on the screen_v1 dataset (experiment attributes, v2 path):
python evaluation/tools/run_screen_eval.py --outputs <file> [--log-langfuse]
```

**Release gate:** `claim_precision` ≥ 0.9 over the set (`metric_floors`), counted **per claim** (correct `set_here`
÷ all `set_here` across the titles; a found title that composed nothing counts as one unsupported claim), never a
mean of per-title ratios; `book_pairing_honesty`, `filmed_here_evidenced`, `no_biography_stops`, `no_other_work_places` and `linked_places_sourced` = 1.0 (hard), every case scored. The per-case pass rate does not
gate the screen runner (`--min-pass-rate` defaults to 0.0 there). A stop is placed by its own name + address first
(a filming-only place there, e.g. Ischia or Big Sur, is never the setting); its city decides only when the stop names
no known place. `--log-langfuse` writes the local results JSON first, so a Langfuse failure never loses a run. ai-private#67 merges only with these numbers quoted in its PR. `make eval-report` adds a
"Screen path" table (claim precision, book-pairing honesty, release) from `evaluation/results/screen_*.json`.

### Place recall and filler rate (gold places per book)

This eval answers one question: **how many of a book's real, visitable places do we return, and how many of our stops are only mood?** It exists because on 2026-12-07 Google AI Mode listed 11 scene-backed places for *The Shadow of the Wind* where we returned 5 (storyland-ai-private#109). The judge dimensions above cannot see that gap: a short itinerary of correct places still scores well on them.

**The gold set.** `place_recall_v1.evalset.json` (`flow: place_recall`) holds 17 books: 11 city novels with many addresses (*The Shadow of the Wind*, *The Master and Margarita*, *Ulysses*, *Crime and Punishment* and others), one route book (*On the Road*), two countryside books (*Wuthering Heights*, *The Hound of the Baskervilles*) and three less famous ones (*Night Train to Lisbon*, *The Island*, *The Glass Room*). Each book's list combines Google AI Mode's answer to "real places in *book* by *author* that I can visit" (read 2026-12-07) with one or two literary walking-tour pages. Every place carries its source URLs, a one-line scene and one of two labels:

- `IN_BOOK`: the novel puts a scene there or names it, possibly under a fictional name (Villa Tugendhat is the book's Landauer House).
- `MODEL`: a documented prototype, a site from the author's life, or a film location.

The gold lists are only as good as their sources. AI Mode can be wrong about a scene, and a few walking-tour entries are thin; the labels were checked against each page, not against the novels.

**The two metrics.** Both are computed twice: on the **discovery** output (the landmark researcher's landmarks plus the author sites) and on the composed **route** (one compose per region, up to `--max-regions`, as the site and the MCP route compose a single region at a time). Comparing the two stages shows where places are lost.

- **Place recall** is the share of gold places our output names. The headline number counts `IN_BOOK` places only (`recall_in_book`); `recall_all` adds the `MODEL` ones. Matching runs in two passes. First, a gold place matches a stop when every word of its name or of one of its aliases appears in the stop's name and address, and the cities do not contradict. Each stop counts for one gold place at most, and the most specific name wins (so a stop on "Avinguda del Tibidabo 32" goes to the Aldaya mansion, not to the mountain). At equal strength, a stop whose own name holds the gold name wins over one that matches through its address (since 2026-12-25: "The Moscow Kremlin" stands on Red Square, and used to be counted as the gold place Red Square, so the Kremlin was reported missing). Second, the pinned judge (`_DEFAULT_JUDGE_MODEL` in `llm_scorer.py`) sees the gold places still unmatched and the stops still free, and pairs aliases the list misses ("Herzen House" is the novel's "Griboyedov House").
- **Filler rate** is the share of our stops that the judge labels `mood`: the stop only shares an atmosphere, period or theme with the book. The other labels are `scene`, `author` and `adaptation`. These are judge labels, not human ones; in the first smoke run the judge called Santa Maria del Mar `mood` for *The Shadow of the Wind*, which AI Mode lists as a scene. Read single-book filler numbers with that in mind and compare pooled numbers.

The report gives pooled numbers (all found places divided by all gold places) and per-book means, split by book shape (`city`, `route`, `countryside`, `less_famous`). It also lists, per book, the places discovery found and the route dropped (`lost_in_compose`).

**Running it.** The live run uses the production path (`WorkflowExecutor.discover` and `compose`) with the discovery cache turned off, because a cached answer may come from an older prompt (card #111). It spends Gemini: about $0.01 of flash-lite and about $0.09 of judge calls per book.

```bash
make eval-place-recall                                    # all 17 books, live
make eval-place-recall ARGS='--books "The Shadow of the Wind" Ulysses'
python evaluation/tools/run_place_recall_eval.py --label "v8 prompt" --max-cases 5
# Re-score a saved run without generating (e.g. after a gold-list edit):
python evaluation/tools/run_place_recall_eval.py --outputs evaluation/results/place_recall_outputs_<stamp>.json
# The same, with the judge calls in one batch job at half the price:
python evaluation/tools/run_place_recall_eval.py --outputs <file> --batch-judge
# No API key: deterministic matching only (a lower bound on recall, no filler rate):
python evaluation/tools/run_place_recall_eval.py --outputs <file> --no-judge
```

A live run writes three files to `evaluation/results/` (gitignored): `place_recall_outputs_<stamp>.json` (the raw discovery and route output per book), `place_recall_<stamp>.json` (scores, stamped with `prompt_version`, `model_under_test`, `research_model`, `research_thinking_level`, `judge_model`, `--label` and both costs) and `place_recall_<stamp>.md` (the table).

**Release gate (2026-12-10).** A book has no pass/fail, so the run ends with a `RELEASE:` line on the pooled route numbers and exits 1 when blocked: route recall of in-book places must reach `--min-route-recall` (default 0.65), and on a judged run the route filler rate must stay at or under `--max-filler-rate` (default 0.15). Every book must be scored. The defaults come from the 17-book run behind ai-private#108 (prompt v9 + route backfill, research on `gemini-3.8-flash` thinking low): 76.5% judged recall, 74.2% name-match recall, 9.7% filler. **A city that was only filmed (ai-private#85).** A case may name `filming_only_cities`: cities where only a screen adaptation was shot (St. Petersburg for *The Master and Margarita*; Marcianise for *My Brilliant Friend*; not Florence, where a later novel of the saga happens). The metric `filming_only_clean` needs no judge, and any value under 1.0 blocks the release: no stop there may claim the book (`literal`, `historical`, or a `book_hook` on a filming location), and the city's overview and the region highlights must say that it was filmed there. A run saved before 2026-12-26 has no highlights, so they are not checked in it. `--judge-model` swaps the judge when the pinned one's daily quota is spent; a different judge's filler labels are not comparable 1:1, so say which judge a number came from. The manual "Evaluation" workflow can run it (`runner: place_recall`). The baseline for the current production prompt is in [`place_recall_baseline.md`](place_recall_baseline.md).

### Book recommendation eval ("Find books like this")

`book_recommendation_v1` (`flow: book_recommendation`) checks the "Find books like this" agent
(`agents/book_recommendation_agent.py`). It holds 10 trips: famous city novels (*The Shadow of the Wind* → Barcelona,
*Mrs Dalloway* → London, *The Sun Also Rises* → Paris, Pamplona, Madrid), non-English originals (*The Master and
Margarita* → Moscow, *My Brilliant Friend* → Naples and Ischia, *The Museum of Innocence*, *Night Train to Lisbon*),
two contemporary books (*Normal People*, *Convenience Store Woman*) and one niche book (*Ali and Nino* → Baku, Tbilisi).
Each case gives the source book, its author, 1 to 3 destination cities and a few themes: the state the agent reads
after compose. The runner seeds a session with that state and calls `WorkflowExecutor.recommend_books`, the
production path, so the grounding filter and the tone guardrail run as they do for a reader.

Deterministic checks per case (`run_book_recommendation_eval.py`):

- 3 to 5 recommendations;
- none is the source book, under its own title or an original-language title in `source_aliases`;
- no book appears twice;
- **every book exists**: Open Library's search API (`openlibrary.org/search.json`) finds the title as a phrase
  (`q=title:"..."`, without the subtitle, punctuation or a leading article). The phrase query searches every
  edition's title, so a translation counts: *My Name Is Red* is found as the work *Benim Adım Kırmızı*. The plain
  `title=` parameter matches only the work's original title: in the first live run it flagged 12 of 50 real books as invented or misattributed.
  A title the phrase search misses gets a **second lookup** (ai-private#166): Open Library's books by that author
  whose title has the same words in any order, then Google Books by title and author. *Caucasus Days* is found this
  way: Open Library lists it as *Days in the Caucasus*. Each book's `confirmed_by` in the results says which lookup found it
  (`open_library_title`, `open_library_author`, `google_books`). Known limit: a one-word title (*Red*) matches any longer title
  that contains it, so a short invented title by a prolific author can pass;
- **the author is right**: Open Library lists the title under that author. Its author index knows alternate names
  (Sayaka Murata is listed as 村田沙耶香), and a title-only fallback accepts transliterations (Erofeev, Yerofeyev).

A title counts as **invented** only when every lookup answered and none has it. A title Open Library lists only under
other authors counts as a **wrong author**. When a lookup fails (a timeout, an error status, a malformed answer) and no
other finds the book, the case is left unscored, which blocks the release: an unchecked book never counts as a real
one, nor as an invented one. Google Books has answered real titles with an empty 200, so its empty answer counts only
while it still finds a control book (*Pride and Prejudice*). It needs `GOOGLE_BOOKS_API_KEY`, a free Google Books API
key; without one, a title that Open Library does not know leaves its case unscored.

The judge (pinned `_DEFAULT_JUDGE_MODEL` in `llm_scorer.py`; `--judge-model` overrides it, `--no-judge` skips it)
reads every reason. A reason is OK when it ties the book to a destination or to the source book's themes
(`ties_to`), names a concrete link (`specific`), and states no plot, setting or character fact the judge knows to be
false (`invents_facts`). It also scores each reason from 1 to 5. A case passes when every deterministic check holds
and every reason is OK.

Metrics: `case_pass`, **`no_invented_book`** (share of cases with no invented book; hard, must be 1.0),
`authors_correct`, `count_in_range`, `no_source_book`, `no_duplicates`, and with the judge `reasons_ok` and
`judge_score`.

```bash
make eval-book-recommendation                         # all 10 cases + judge (live, paid Gemini)
make eval-book-recommendation ARGS='--max-cases 3 --no-judge'
# Also write a Langfuse experiment on the book_recommendation_v1 dataset (experiment attributes, v2 path):
python evaluation/tools/run_book_recommendation_eval.py --log-langfuse [--judge-model <id>]
# Re-score saved agent outputs without running the agent:
python evaluation/tools/run_book_recommendation_eval.py --outputs evaluation/results/book_recommendation_outputs_<stamp>.json
```

A live run writes `book_recommendation_outputs_<stamp>.json` (the agent's answers), `book_recommendation_<stamp>.json`
(scores, `prompt_version`, `model_under_test`, `judge_model`, the agent cost and the judge cost estimate) and
`book_recommendation_<stamp>.md` (the table) to `--output-dir`. The manual "Evaluation" workflow runs it with
`runner: book_recommendation` and always logs to Langfuse.

### Journey text rewrite eval

`journey_rewrite_v1` (`flow: journey_rewrite`) checks the text-only rewrite of a saved journey
(`core/journey_rewrite.py`). The rewrite runs for `POST /api/v1/itinerary/rewrite-text`, and when a fresh composition
breaks a text rule. It must change only the words a reader reads and keep every town, stop, order and day. The
evalset holds 8 hand-made saved journeys, built from the cases in `tests/unit/test_journey_rewrite.py` and the QA
findings named in `core/journey_rewrite.py`:

- a book whose old text has the old prompt language everywhere ("This itinerary", "tailored", a budget tip);
- a film with a "story happens here" stop whose old text says the film used it, and no travel note;
- a series with practical tips, a stock opening and "reflects";
- a book with two towns, a linked source and a source line that cites nothing;
- a book whose old text gives years (the rewrite may keep them and add no other);
- a book with a real-model claim that readers make (the hedge must stay);
- a book with old reading highlights and markdown stars;
- a fresh composition with stock words in every framing text.

Checks per case, all deterministic (`run_journey_rewrite_eval.py`, no judge): `rewritten` (an answer was accepted
within 3 calls), `shape_kept`, `identity_kept` (no non-text field of a town or stop changed), `text_clean`
(`text_problem` finds nothing), `no_new_years`, `highlights_intact` (each highlight is a phrase of its text, and
no markdown is left), and `attempts`. A case passes when it was rewritten and every check holds. Release gate:
pass rate at least 0.875 (one refused rewrite in 8 is tolerated; a refused rewrite leaves the old text on the
page), and the five checks are hard metrics over the rewritten cases.

```bash
make eval-journey-rewrite OUTPUTS=evaluation/results/journey_rewrite_outputs_<stamp>.json  # re-score, free
make eval-journey-rewrite ARGS=--live            # run the rewrite first (paid Gemini, about $0.03-0.08)
python evaluation/tools/run_journey_rewrite_eval.py --live --prompt-version journey_rewrite_v1
```

A live run makes 8 to 24 calls (up to 3 per case) on the configured model (`gemini-3.1-flash-lite`), each about
4k input and 1.5k output tokens. It writes `journey_rewrite_outputs_<stamp>.json` (the answers, with the call count
and a cost estimate from characters / 4) and `journey_rewrite_<stamp>.json` (scores, `prompt_version`,
`prompt_hash`, `release_gate`). The runner does not write to Langfuse.

### Release verdict (place→book, local-atmosphere, expansion, screen, book recommendation, place recall, journey rewrite)

These runners end with one line, `RELEASE: ALLOWED` or `RELEASE: BLOCKED — <reasons>`, write it into the
results JSON as `release_gate`, and **exit 1 when blocked** (`evaluation/tools/release_gate.py`, 2026-11-19). Blocked =
no case evaluated, any case skipped or errored, pass rate below `--min-pass-rate` (default 0.85; the screen runner's
is 0.0), a hard metric below 1.0 (place→book: `grounding_clean`, a fabricated grounding is never allowed; screen:
`book_pairing_honesty`, an invented book; book recommendation: `no_invented_book`, a recommended book that no catalog
has), or a floored metric under its floor (`metric_floors`; screen:
`claim_precision` < 0.9), or, for place recall and screen, research that was not `live` (see below). They stay manual (they spend Gemini); a ship that
depends on an AI change quotes the `RELEASE:` line. The itinerary runner (`run_scheduled_eval.py`) is not gated yet.

### Live or reused research

Every results JSON carries `research`, so a run that reused saved research is never read as a test of research (ADR #52):

| Value | Meaning |
|---|---|
| `live` | Every researcher was asked again in this run |
| `reused` | Every researcher's findings came from the research store |
| `mixed` | Some researchers were reused and some were asked again |
| `unrecorded` | The outputs file does not say (saved before 2026-12-15, when reuse did not exist) |
| `none` | The flow has no research step (journey rewrite) |

The label comes from what the run did, not from the flag. The place recall and screen outputs files also keep it per case, with each researcher's own value in `research_source`.

Live search is the default. The place recall, screen and expansion runners take `--reuse-research`, for a change to a **writing** prompt only (composer, region analyzer, formatters):

```bash
make eval-place-recall ARGS="--reuse-research"   # the first run searches and saves; the next one searches nothing
python evaluation/tools/run_screen_eval.py --live --reuse-research
```

Saved research lives in `evaluation/results/research_store/` (gitignored) and does not expire; delete the folder to start over. A researcher whose prompt, model or thinking level changed is searched again even with the flag. The journey caches stay off, so the current writing prompts always run. **The place recall and screen gates end `RELEASE: BLOCKED` on `reused` or `mixed`,** because both measure what the research finds. The expansion gate only carries the label: its own researcher always searches.

### Which model runs where

Two models participate in every judged eval run — keep them straight when reading results:

| Role | Model | Where it's set |
|------|-------|----------------|
| **System under test** — the agent workflows being evaluated (discovery, composition, local-atmosphere, expansion, place→book) | `MODEL_NAME` env var (repo default `gemini-3.1-flash-lite`, `common/config.py`; the CI eval workflow sets the same) | Stamped as `model_under_test` in each dedicated runner's Langfuse run metadata and results JSON — baselines are model-bound, and a model lift must read as a re-baseline, not a regression. |
| **LLM-as-judge** — scores the outputs | `_DEFAULT_JUDGE_MODEL` in `llm_scorer.py` (pinned; `gemini-3.1-pro-preview` as of 2026-08-09) | 🔴 Read the constant, not this cell. It was `gemini-2.5-flash-lite` until 2026-08-09, when the 2.5 line started returning 404 "no longer available" and every case silently recorded `scores: None` while the run exited 0 (MYS-825). Deliberately decoupled from `MODEL_NAME`: a fixed judge keeps scores comparable across system-model lifts (changing both at once would confound every delta), and it is a different family from the generator so the model does not grade its own work. |

Production reads `MODEL_NAME` from `.env.prod` on the box (deploys never overwrite it), so the prod value can drift from the repo default — check recent `production`-env generations in Langfuse for the authoritative answer (the plugin records the configured model string per generation).

### Eval protocol

Rules that apply to every evalset and eval report in this repo:

1. **`flow` routing.** Every evalset declares a top-level `"flow"` field
   (`itinerary` [default when absent], `place_to_book`, `local_atmosphere`,
   `expansion`, `screen`). The dataset sync records it in `evaluation/langfuse_datasets.json`,
   and `run_scheduled_eval.py`'s auto-discovery only consumes `flow: itinerary`
   datasets — others are logged as routed to their dedicated runner (INFO, not a
   failure). This prevents the scheduled itinerary runner from either skip-failing on
   format-incompatible datasets or silently running them through the wrong flow.
   A new evalset for a non-itinerary flow **must** carry the field (pinned by
   `tests/unit/test_eval_dataset_routing.py`).
2. **Per-shape aggregation.** Wherever preferences are involved, reports aggregate
   judge scores separately for cases with and without `user:preferences`. The
   preference-free aggregate excludes `preference_adherence` (the judge always emits
   all 6 dimensions, but with no preferences it is judged against nothing), and
   preference-free cases must not carry a `preference_adherence` quality criterion
   (the dataset sync warns on violations).
3. **`mechanism` section.** Every eval report (results JSON + printed summary) carries
   a `mechanism` block stating how scores were produced: which checks are
   deterministic, which are LLM-judged and by what model, and the pass rule.

### View Results

```bash
# Show summary
make eval-summary

# Generate trend report
make eval-report

# Export metrics
make eval-export
```

### Quality Metrics

Each evaluation is scored on 6 dimensions (1-5 scale):

1. **Book Relevance** — Are locations connected to the book's settings/themes/author?
2. **Preference Adherence** — Does itinerary respect user preferences (budget, pace, etc.)?
3. **Completeness** — Includes cities, landmarks, and author sites?
4. **Actionability** — Specific places with practical trip-planning details?
5. **Geographical Accuracy** — Real locations correctly associated with countries?
6. **Engagement** — Descriptions capture the book's spirit?

LLM-as-judge scoring is implemented in `evaluation/tools/llm_scorer.py` using Gemini to evaluate itineraries against these criteria.

**What the six dimensions do not cover: whether a claim is true.** None of them checks a fact or a stated reason, so no dimension (`geographical_accuracy` included) is a hallucination watch. One narrow deterministic tripwire exists: `evaluation/tools/invented_reason.py` flags a sentence that gives a judgement of the writing as the cause of a real-world event ("so evocative that the city awarded him its Medal of Honour", storyland-ai-private#75). The scheduled eval prints it as `Invented reasons [deterministic]`, and the unit suite runs it over recorded place→book blurbs.

For books_v1, the dataset's book-specific `quality_criteria` are **not** injected
into the quality judge — they are scored separately as **`criteria_coverage`**
(1–5, compliance with the listed criteria only, never blended into the quality
average). The MYS-586 ablation showed the injection made the judge grade
compliance-with-specifics rather than quality (divergence vs a second model's
reading: −0.95 with injection, +0.07 without). One number carrying two meanings
means a reader can't tell which half moved. The local-atmosphere runner still
injects its criteria into the judge deliberately (radius adherence rides on it).

### Gate status & caveats (post-calibration, 2026-07)

Full evidence: `evaluation/calibration/agreement_report.md` and
`evaluation/calibration/rebaseline_split_2026-07.md` (which replaced
`rebaseline_2026-07.md`). The short version every reader of eval numbers needs:

- **Every number in this section was measured with the previous judge model**
  (`gemini-2.5-flash-lite`). The judge has been `gemini-3.1-pro-preview` since
  2026-08-09, and neither the agreement check nor the gates have been measured
  again with it. Compare a change with a fresh baseline run on `main`, not with
  these constants.

- **Both dataset gates are catastrophe detectors, not quality floors.** The
  interim gates (pooled − 2×historical maxΔ) are storyland_eval ≥ 4.00 against
  a pooled 4.34 and books_v1 ≥ 3.55 against 3.90, below their means by
  construction. Passing a gate means "no catastrophe," nothing more. A person
  applies these two gates: `run_scheduled_eval.py` does not check them.
- **The storyland_eval judge is trustworthy** (±0.3 of a careful independent
  reading; stable across the MYS-586 prompt changes). Trusting the judge and
  trusting the gate are different claims — the gate is still loose.
- **books_v1 quality deltas are believable post-split** (re-baselined
  2026-07-21, pooled 3.90: `rebaseline_split_2026-07.md`). The split-config
  judge matched the second-model reading at +0.07 bias / 0.45 MAD; pre-split
  numbers (≤2.94-era) were similarity-dominated and are not comparable.
  `criteria_coverage` is the separate compliance read (~2.3–2.4 currently) —
  never blend it back into quality when quoting either.
- **The judge cannot fact-check geography.** `geographical_accuracy` scored 5
  on an itinerary placing "Portland Observatory" in Oregon (it's in Maine) and
  1–2 on verifiably correct St. Petersburg addresses. Deterministic checks
  (e.g. the local-atmosphere radius gate) are the instrument for geographic
  claims; never cite this dimension alone as evidence of a geographic error.
- **The 2026-07 calibration labels are model labels** (Claude Fable 5,
  Olga-approved), not human ground truth: agreement numbers are
  judge-vs-second-model divergence. Weekly spot-checks are the channel where
  true human anchors accumulate — a flagged case stays `pending_review` until
  a real `human_*` score lands, so the absence of human anchors stays visible.

### Judge Calibration (human labels)

The judge has never been anchored to human labels, and its run-to-run noise is
large (books_v1 ±0.40, storyland_eval ±0.17 on identical code) — so judge
scores gate only catastrophes until calibrated. `evaluation/tools/judge_calibration.py`
manages the calibration loop against Langfuse annotation queues:

```bash
# 1. Build the labeling queue: pulls ~30 judge-scored itineraries from recent
#    dataset runs, creates human_<dimension> score configs (1-5, exact rubric
#    text from SCORING_CRITERIA), enqueues the traces, writes a manifest to
#    evaluation/calibration/. Needs LANGFUSE_* creds in .env.
python evaluation/tools/judge_calibration.py build-queue          # --dry-run to preview

# 2. Hand-label in Langfuse: Annotation Queues → judge-calibration-2026-07.
#    Score from the trace OUTPUT (itinerary) + INPUT (book, preferences);
#    don't look at the judge's existing scores first.

# 3. Compute judge-vs-human agreement (per-dimension mean absolute difference
#    and direction bias, |Δ|≥2 disagreement list):
python evaluation/tools/judge_calibration.py agreement
```

The manifest (`evaluation/calibration/queue_manifest_*.json`) is the join key
between judge scores and human labels — commit it. Rubric re-anchoring edits
to `SCORING_CRITERIA` and gate-threshold recomputation are driven by the
agreement report.

### Weekly Human Spot-Check

Each scheduled eval run randomly flags up to 2 scored cases for human review
(seeded by run date, so a same-day re-run flags the same cases). The selection
is recorded in the results JSON under `human_spot_check` with
`status: pending_review`, and the trend report renders a "Human spot-checks"
section where unreviewed cases stay listed with their age — skipped reviews
are visible, not silent. A case counts as reviewed once its trace carries any
`human_*` label score in Langfuse (entered via the annotation UI or the API).

Set `LANGFUSE_REVIEW_QUEUE_ID` (e.g. as a GitHub Actions variable) to have
flagged traces auto-enqueued into an annotation queue; enqueue failures are
non-fatal and the JSON record remains the source of truth.

Results JSONs also now carry the full `itinerary` payload, the `preferences`
the judge saw, and the Langfuse `trace_id` per case, so review and calibration
work from artifacts alone.

### Running Evaluations in GitHub Actions

Evaluations run only when a person starts them. The workflow has no schedule,
because each run spends live API quota.

- **Start a run**: Actions tab → Evaluation (manual dispatch) → Run workflow
- **Workflow**: `.github/workflows/scheduled-eval.yml` (the file name is historical)
- **Results**: Uploaded as workflow artifacts

### Online Judges (production traffic)

Two LLM-as-a-judge evaluators score every itinerary the service composes, in
production as well as in staging and local runs. They are set up in Langfuse
(Evaluators), not in this repo, so a search of the code does not find them:

| Evaluator | Answers | What it judges |
|---|---|---|
| `Itinerary feasibility` | `feasible` / `tight` / `infeasible` | logistics only |
| `Itinerary interestingness` | `compelling` / `mixed` / `generic` | substance and specificity of the literary connection |

Read their scores with care: they have not been validated against human labels,
and they run on the same model that writes the itineraries, which the offline
judge avoids on purpose (see the comment above `_DEFAULT_JUDGE_MODEL` in
`evaluation/tools/llm_scorer.py`). Their scores are not comparable with the
offline judge's 1-5 dimensions.

### Prompt Versioning

**Every prompt is versioned (2026-12-13).** No text that a model receives is written in code. Code only chooses
and joins pieces of text from versioned files:

| Prompt | File | Version constant | Eval |
|---|---|---|---|
| Agent instructions, plus the fixed pieces added to them (book identity and book facts headers, same-title rule, book-context reference and search hints, clarity block, tone guardrail) and every flow's user message and the Wikidata records note | `agents/prompts/vN.json` (`agents`, `blocks`, `messages`); v2-v12 read their `blocks`/`messages` from the frozen `legacy_shared.json` | `CURRENT_PROMPT_VERSION` (`agents/prompts.py`) | itinerary, place→book, local atmosphere, expansion, place recall, book recommendation |
| Film and series overlay | `agents/prompts/screen_vN.json` | `SCREEN_PROMPT_VERSION` (`agents/work_prompts.py`) | screen |
| Journey text rewrite | `agents/prompts/journey_rewrite_vN.json` | `JOURNEY_REWRITE_PROMPT_VERSION` (`core/journey_rewrite.py`) | journey rewrite |
| Judges | `evaluation/judges/<name>_vN.json` | `evaluation/tools/judge_prompts.py` | see below |

A published file is never edited. A change is a new file and a bump of the constant, with an entry in
[`PROMPT_CHANGELOG.md`](PROMPT_CHANGELOG.md). `tests/unit/test_prompt_renders_unchanged.py` pins the SHA-256 of 471
rendered prompts (agents for books, films and series, user messages, the rewrite prompt and every judge prompt), so a
change that is meant to move only text between files cannot change a byte a model sees.

**Judge prompts.** Each runner stamps the judges it used into its results JSON and its Langfuse run metadata as
`judge_prompt_versions` (`{"itinerary_quality": "itinerary_quality_v1@<12-char hash>", ...}`). Compare two runs'
judge scores only when their judge versions match.

| Judge | File | Used by | Human-label calibration |
|---|---|---|---|
| `itinerary_quality` (6 dimensions, 1-5) | `itinerary_quality_v1.json` | `run_scheduled_eval.py`, `run_local_atmosphere_eval.py` | partly: `judge_calibration.py` was run in July 2026 against model-written labels and the previous judge model (see Gate status & caveats) |
| `criteria_coverage` (1-5) | `criteria_coverage_v1.json` | `run_scheduled_eval.py` | needs human labels |
| `book_recommendation_reasons` (one verdict per reason) | `book_recommendation_reasons_v1.json` | `run_book_recommendation_eval.py` | needs human labels |
| `place_recall_alias` (same physical place?) | `place_recall_alias_v1.json` | `run_place_recall_eval.py` | needs human labels |
| `place_recall_filler` (scene, author, adaptation or mood) | `place_recall_filler_v1.json` | `run_place_recall_eval.py` | needs human labels |

"Needs human labels" means that no one has yet compared that judge's answers with a person's. Until someone does,
its numbers say how the judge sees the output, not how a reader would. `judge_calibration.py` is built around the
itinerary judge's six Langfuse score dimensions and does not fit these judges without new work. Nothing in the repo
labels them for now.

Use `--prompt-version <label>` to tag a run in Langfuse before merging a prompt change. Compare against previous runs by filtering on `prompt_version` in the Langfuse Runs view. A run with `--prompt-version vN` sends all of vN: its agent instructions, its user messages, and the fixed blocks every agent factory adds (book identity and facts, the book-context reference and search hints, the place-to-book story searches). The loaded prompts carry their version (`AgentPrompts.version`) and each factory reads its blocks from it (storyland-ai-private#153; `tests/unit/test_factory_blocks_follow_version.py`). Before that fix, a candidate that edited `blocks` was evaluated with the current version's blocks. Prompt change history is in [`evaluation/PROMPT_CHANGELOG.md`](PROMPT_CHANGELOG.md).

Production traces carry the prompt identity too: `LangfusePlugin` sets the trace `version` to `CURRENT_PROMPT_VERSION` and adds `prompt_version` + `prompt_hash` (a 12-char hash of the active `agents/prompts/vN.json` content, which tells an in-place edit apart from the published version) to trace metadata. Filter on those in the Langfuse Traces view to compare production behaviour across prompt changes. Prompts themselves stay in git; the app never reads prompts from Langfuse.

Every discovery and composition trace also names the kind of work it ran for (storyland-ai-private#67): `work_kind` (`book`, `film` or `series`) in trace metadata and a `work_kind:<kind>` tag. A film or series trace adds `screen_prompt_hash`, the 12-char hash of the overlay in use (`agents/prompts/screen_v2.json` since 2026-12-09), so an overlay edit is visible apart from the book prompt version it rides on. To compare screen journeys with book ones, filter the Traces view on the tag; to compare two overlay edits, filter on `screen_prompt_hash`. Other runs (local atmosphere, expansion, book recommendations) carry `work_kind: book`.

**Langfuse mirror (playground only).** `evaluation/tools/sync_prompts_to_langfuse.py` pushes each agent's *effective* instruction (tone guardrail included) for the current version to Langfuse as a text prompt named `storyland-ai/<agent>`, labelled `vN` (never `production`), and the journey-rewrite prompt as `storyland-ai/journey_rewrite`, labelled with its own version (`journey_rewrite_v1`; the title, creator, journey JSON and the optional lines are `{{variables}}`). Each is tagged `git-synced`, with `prompt_version` / `prompt_hash` / `git_sha` / `variables` in its config. Python `{field}` placeholders become Langfuse `{{field}}` variables so they're fillable in the playground. Unchanged prompts are skipped, so re-runs create no new versions.

- `make prompts-sync-dry` — show what would change; `make prompts-sync` — write (needs `LANGFUSE_*` in `.env`).
- `.github/workflows/prompt-sync.yml` runs it on every push to `main` that touches `agents/prompts/**`, `agents/prompts.py` or `core/guardrails/**` (plus manual dispatch).
- Edits made in the Langfuse UI are **not** synced back — to change a prompt, edit `vN.json` (or add `vN+1`) in a PR. The next sync makes the git text the `vN` version again.

## Token & Cost Tracking (Langfuse Plugin)

### Features

- **Input/Output Tokens**: Accurate counts from Gemini API responses
- **Per-Agent Metrics**: Token usage per agent call
- **Cost Calculation**: Automatic cost estimation based on Gemini pricing
- **Trace Hierarchy**: Nested spans for agents, generations, and tools
- **Fast Preview**: Enable the "Fast (Preview)" toggle in Langfuse for real-time ingestion (requires Langfuse SDK v4)

### Current Gemini Pricing

Pricing is model-aware (standard non-batch text rates; 3.1 and 2.5 rows re-read from the pricing page 2026-10-22):

| Model | Input / 1M | Output / 1M |
|---|---|---|
| gemini-3.1-flash-lite | $0.25 | $1.50 |
| gemini-2.5-flash | $0.30 | $2.50 |
| gemini-2.5-flash-lite | $0.10 | $0.40 |
| gemini-2.0-flash | $0.10 | $0.40 |
| gemini-1.5-flash | $0.075 | $0.30 |
| gemini-1.5-pro | $1.25 | $5.00 |

Matching is by substring with longest-key-first (so a `-preview` alias bills at its base model's rates). An unknown model is **unpriced**, not given another model's rate: its generation carries no `cost_details`, metadata says `model_pricing: null, cost_unknown: true`, a `langfuse_model_unpriced` warning logs on every call, and `get_session_stats()` returns `cost_unknown: true` (so `cost_usd` is then a lower bound). `tests/unit/test_langfuse_pricing.py` fails CI when a model the service can be configured with has no row. Source: [Google AI Gemini API pricing](https://ai.google.dev/gemini-api/docs/pricing).

### Enabling the Plugin

The plugin is automatically initialized if credentials are provided. It auto-disables if credentials are missing:

```python
from plugins.langfuse_plugin import LangfusePlugin

langfuse_plugin = LangfusePlugin(
    secret_key=config.langfuse_secret_key,
    public_key=config.langfuse_public_key,
    host=config.langfuse_host,
)

# Plugins ride on the App (ADK 2.12+: Runner(plugins=...) is deprecated)
runner = Runner(
    app=App(
        name="storyland",
        root_agent=my_workflow,
        plugins=[LoggingPlugin(), langfuse_plugin],
    ),
    session_service=session_service,
)
```

### Programmatic Access

```python
stats = langfuse_plugin.get_session_stats()
print(f"Total tokens: {stats['total_tokens']}")
print(f"Cost: ${stats['cost_usd']:.6f}")  # lower bound if stats['cost_unknown']

await langfuse_plugin.flush()
```

### Architecture

The plugin uses Google ADK's callback system to hook into the agent lifecycle. It runs alongside the ADK runner and receives events at each stage:

```
ADK Runner (runner.run_async)
    ↓
on_user_message_callback    → opens root span, sets user_id/session_id + prompt
                              version/hash via propagate_attributes() (Langfuse v4
                              OTel context)
before_agent_callback       → opens child span per agent
before_model_callback       → opens generation span (LLM call)
after_model_callback        → records token counts + cost via usage_details/cost_details
after_tool_callback         → closes tool span
after_agent_callback        → closes agent span
after_run_callback          → closes root span, flushes stats
```

Token extraction from Gemini responses:
```python
response.usage_metadata.prompt_token_count      # Input tokens
response.usage_metadata.candidates_token_count  # Output tokens
response.usage_metadata.total_token_count       # Total tokens
```

### Trace Structure in Langfuse

A complete evaluation run produces this span hierarchy:

```
eval_run_YYYYMMDD_v2  (dataset run root — from start_as_current_observation)
├── book_to_place_discovery_invocation  (plugin root span)
│   └── book_to_place_discovery
│       ├── book_context_researcher
│       │   └── gemini-2.5-flash_call  (generation, with token counts)
│       ├── book_context_formatter
│       │   └── gemini-2.5-flash_call
│       ├── city/landmark/author researcher→formatter  (parallel graph branches)
│       │   └── ...
│       └── region_analyzer
│           └── gemini-2.5-flash_call
├── book_to_place_composition_invocation  (plugin root span)
│   └── ...
└── llm_score_itinerary  (generation — from @observe in llm_scorer.py)
    model: <_DEFAULT_JUDGE_MODEL>, input/output tokens, scores as output
```

**Two tracing mechanisms used:**
- **ADK plugin callbacks** — everything inside `runner.run_async()`: agents, model calls, tools. This is the only way to hook into ADK's internal lifecycle.
- **`@observe` decorator** — `score_itinerary()` in `llm_scorer.py`. Used for standalone LLM calls outside the ADK runner. Note: `@observe` is not used on `discover()`/`compose()` because those are async generators — OTel context is lost after each `yield` (Langfuse issue [#8447](https://github.com/langfuse/langfuse/issues/8447)).

### Trace source tags (MCP vs website)

Every plugin root span carries `metadata.prompt_version` / `prompt_hash` (MYS-462).
A job started by a My Storyland MCP tool (storyland-services#266) additionally gets:

- **tags** `mcp`, `tool:<search_book_places|get_literary_route|plan_trip>`, `client:<clientInfo.name>`
  (`client:unknown` when the client did not identify itself);
- **metadata** `source: "mcp"`, `mcp_tool`, `mcp_client`, `mcp_client_version`, `mcp_session` (the MCP
  session id or `none`).

The gateway sends them as `X-Request-Source: mcp` + `X-MCP-Tool` / `X-MCP-Client` / `X-MCP-Client-Version` /
`X-MCP-Session` (`api/dependencies.py:get_request_source`); discover stores them in session state
(`request_source`, `common/request_source.py`), so compose on the same job is tagged too. Values are
re-cleaned to 64 ASCII characters. Website calls send none of the headers, and their traces have no tags
and no `source` key, exactly as before. Filter by tag `mcp` in Langfuse to see MCP traffic; `tool:plan_trip`
splits it by tool.

### Disabling the Plugin

**Option 1:** Omit it from the App's plugins:
```python
runner = Runner(
    app=App(name="storyland", root_agent=my_workflow, plugins=[LoggingPlugin()]),
    session_service=session_service,
)
```

**Option 2:** Remove credentials from `.env`.

**Option 3 (evals):** pass `--no-trace`.

## Viewing Data in Langfuse

1. Log in to [cloud.langfuse.com](https://cloud.langfuse.com)
2. Select your project
3. Enable **"Fast (Preview)"** toggle (top-right) for real-time ingestion — requires Langfuse SDK v4 ✓
4. **Traces** — One trace per eval case; contains the full span tree above
5. **Observations** — Filterable list of all spans and generations across all traces
6. **Datasets** — Open `storyland_eval`, `books_v1`, `place_to_book_v1`, `local_atmosphere_v1`, `expansion_v1`, or `book_recommendation_v1`, select a Run to see per-item scores and trace links
7. **Scores** — Quality scores (book_relevance, completeness, etc.) attached to each trace

## Directory Structure

```
evaluation/
├── README.md                      # This file
├── tools/                         # Evaluation scripts
│   ├── run_scheduled_eval.py      # Itinerary (book→place) eval runner — LLM-as-judge
│   ├── run_place_to_book_eval.py  # Place→book reverse-routing grounding eval runner
│   ├── run_local_atmosphere_eval.py  # Local-atmosphere eval runner (judge + deterministic gate)
│   ├── run_expansion_eval.py      # Expansion (suggestion-chip) deterministic eval runner
│   ├── run_place_recall_eval.py   # Place recall + filler rate vs gold place lists
│   ├── run_book_recommendation_eval.py  # "Find books like this" eval (Open Library + judged reasons)
│   ├── run_journey_rewrite_eval.py  # Journey text rewrite eval (deterministic checks)
│   ├── judge_prompts.py           # Judge prompt versions + loader for evaluation/judges/
│   ├── research_source.py         # live / reused label and the --reuse-research flag
│   ├── batch_judge.py             # --batch-judge: judge calls as one Gemini Batch job
│   ├── eval_tracing.py            # Langfuse environment for evals and --no-trace
│   ├── place_recall_scorers.py    # Matching and scoring for place_recall_v1
│   ├── eval_dashboard.py          # Dashboard and reporting
│   ├── langfuse_eval.py           # Dataset creation pipeline
│   ├── llm_scorer.py              # LLM-as-judge quality scoring
│   └── judge_calibration.py       # Human-label queue + judge-vs-human agreement
├── storyland_eval.evalset.json    # Dataset (10 diverse books, incl. 2 fictional-world)
├── books_v1.evalset.json          # Dataset (10 books with expected output + criteria)
├── place_to_book_v1.evalset.json  # Dataset (19 place→book reverse-routing grounding cases)
├── local_atmosphere_v1.evalset.json  # Dataset (8 local-atmosphere cases, mixed preference shapes)
├── expansion_v1.evalset.json      # Dataset (5 expansion two-step deterministic cases)
├── place_recall_v1.evalset.json   # Dataset (17 books, gold lists of real visitable places)
├── book_recommendation_v1.evalset.json  # Dataset (10 trips for "Find books like this")
├── journey_rewrite_v1.evalset.json  # Dataset (8 saved journeys for the text rewrite)
├── judges/                        # Versioned judge prompts (<name>_vN.json), never edited in place
├── place_recall_baseline.md       # Place recall baseline for the production prompt (tracked)
├── langfuse_datasets.json         # Dataset registry: every evalset with its flow (tracked)
├── calibration/                   # Judge-calibration manifests + agreement reports (tracked)
├── results/                       # Evaluation run results (gitignored)
├── trend_report.md                # Generated trend report (tracked)
└── metrics.json                   # Exported metrics (gitignored)
```

### Result Files

- **`results/eval_results_YYYYMMDD_HHMMSS.json`** — Per-run evaluation results
- **`results/eval_outputs_YYYYMMDD_HHMMSS.json`** — Itineraries of a `--batch-judge` run, saved before the judge's answers arrive
- **`results/batch_judge_YYYYMMDD_HHMMSS.json`** — The batch job a run sent, for `--batch-resume`
- **`trend_report.md`** — Markdown report with recent evaluation status
- **`metrics.json`** — JSON export for external dashboards (Grafana, Datadog, etc.)

## Troubleshooting

### Langfuse authentication failed
```bash
python -c "from langfuse import Langfuse; print(Langfuse().auth_check())"
```

### Dataset not found
```bash
make eval-setup
```

### Plugin not tracking tokens
- Check credentials are set in `.env`
- Look for `langfuse_enabled` or `langfuse_disabled` log messages
- Verify installation: `pip list | grep langfuse`

### Zero cost displayed
Token usage is tracked, but cost may show $0.000000 for very small usage. If the generation has no cost at all and metadata says `cost_unknown: true`, the model has no row in `_GEMINI_PRICING` (`plugins/langfuse_plugin.py`): add one from the pricing page.

## Resources

- [Langfuse Documentation](https://langfuse.com/docs)
- [Langfuse Datasets Guide](https://langfuse.com/docs/datasets)
- [Gemini API Pricing](https://ai.google.dev/pricing)
- [Google ADK Plugins Guide](https://github.com/google/adk-plugins)
