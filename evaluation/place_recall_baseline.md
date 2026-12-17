# Place recall baseline (`place_recall_v1`)

The numbers a change to discovery, the composer or the research model is compared with. Re-run and replace this file after any such change ships.

**Run:** 2026-12-10, `main` at the pre-release check. Prompt `v12`, route backfill on (`core/route_backfill.py`), place research on `gemini-3.8-flash` with thinking `low` (`DISCOVERY_RESEARCH_MODEL_NAME` / `DISCOVERY_RESEARCH_THINKING_LEVEL`), every other agent on `gemini-3.1-flash-lite`. Discovery cache off, up to 3 regions composed per book. **No judge** (name matching only), so recall is a lower bound and there is no filler rate. Generation cost: $0.57 for the 17 books.

**Release floor:** route recall, in book ≥ 65% (`--min-route-recall`); this run is at 71%.

| Book | Gold (in book) | Discovery recall, in book | Route recall, in book | Route recall, all gold | Route stops | Route filler | Lost in compose |
|---|---|---|---|---|---|---|---|
| The Shadow of the Wind | 16 (16) | 69% (11/16) | 75% (12/16) | 75% (12/16) | 20 | – | 0 |
| The Master and Margarita | 17 (10) | 50% (5/10) | 70% (7/10) | 59% (10/17) | 17 | – | 0 |
| A Gentleman in Moscow | 6 (4) | 75% (3/4) | 100% (4/4) | 100% (6/6) | 13 | – | 0 |
| The Name of the Rose | 8 (3) | 33% (1/3) | 33% (1/3) | 75% (6/8) | 11 | – | 0 |
| Ulysses | 15 (13) | 54% (7/13) | 54% (7/13) | 47% (7/15) | 25 | – | 1 |
| Les Misérables | 13 (11) | 64% (7/11) | 73% (8/11) | 69% (9/13) | 22 | – | 0 |
| Norwegian Wood | 11 (9) | 100% (9/9) | 100% (9/9) | 100% (11/11) | 20 | – | 0 |
| Crime and Punishment | 13 (10) | 80% (8/10) | 70% (7/10) | 62% (8/13) | 18 | – | 1 |
| Mrs Dalloway | 15 (15) | 73% (11/15) | 80% (12/15) | 80% (12/15) | 20 | – | 0 |
| The Da Vinci Code | 11 (8) | 88% (7/8) | 88% (7/8) | 64% (7/11) | 18 | – | 0 |
| My Brilliant Friend | 12 (7) | 86% (6/7) | 71% (5/7) | 75% (9/12) | 19 | – | 1 |
| On the Road | 18 (8) | 38% (3/8) | 25% (2/8) | 39% (7/18) | 16 | – | 1 |
| Wuthering Heights | 7 (0) | – (0/0) | – (0/0) | 43% (3/7) | 12 | – | 3 |
| The Hound of the Baskervilles | 13 (6) | 83% (5/6) | 83% (5/6) | 62% (8/13) | 17 | – | 3 |
| Night Train to Lisbon | 8 (6) | 67% (4/6) | 50% (3/6) | 62% (5/8) | 14 | – | 2 |
| The Island | 4 (4) | 100% (4/4) | 75% (3/4) | 75% (3/4) | 10 | – | 1 |
| The Glass Room | 4 (2) | 100% (2/2) | 100% (2/2) | 75% (3/4) | 10 | – | 0 |
| **All books (pooled)** | | **70%** | **71%** | **66%** | 282 | **–** | 13 |

**Weakest books:** *On the Road* (25% route recall, a route book whose places are spread over a continent and only 3 regions are composed), *The Name of the Rose* (33%: discovery finds the abbey's models but not Melk or the film's Eberbach) and *Ulysses* (54%). *Wuthering Heights* has no `IN_BOOK` gold places, so it only counts in "all gold".

For comparison, the same 17 books before this work (prompt v7, flash-lite research, no backfill) reached 54% route recall with a judge, and about 36% on the first 8 books (ai-private#110 round 1).

## Candidate: prompt v16 (2026-12-15, not shipped)

The release check for storyland-ai#378: one search each for book context, cities and author, and about four for landmarks. The v12 numbers above stay the baseline until v16 ships; then this section replaces them.

**Run:** branch `feat/fewer-research-searches` with the landmark limit, same models and settings as the baseline, **with the pinned judge** (`gemini-3.1-pro-preview`), one run. Result: `RELEASE: ALLOWED`. The judge pairs aliases that name matching misses, so its recall is higher by design. Compare the name-matching columns with the table above, not the judged ones. "Step 1" is the same prompt without the landmark limit, run earlier the same day.

| All books (pooled) | v12 baseline, name matching | v16 step 1, name matching | v16, name matching | v16 step 1, judged | v16, judged |
|---|---|---|---|---|---|
| Discovery recall, in book | 70% (93/132) | 74% (98/132) | 71% (94/132) | 79% (104/132) | 74% (98/132) |
| Route recall, in book | 71% (94/132) | 73% (96/132) | 73% (96/132) | 76% (101/132) | 74% (98/132) |
| Route recall, all gold | 66% (126/191) | 64% (123/191) | 66% (126/191) | 70% (134/191) | 70% (133/191) |
| Route stops | 282 | 299 | 265 | 299 | 265 |
| Route filler | not measured | not measured | not measured | 11% (33/299) | 10% (27/265) |
| Lost in compose | 13 | 12 | 11 | 6 | 9 |

Per book, judged:

| Book | Gold (in book) | Discovery recall, in book | Route recall, in book | Route recall, all gold | Route stops | Route filler | Lost in compose |
|---|---|---|---|---|---|---|---|
| The Shadow of the Wind | 16 (16) | 75% (12/16) | 81% (13/16) | 81% (13/16) | 22 | 32% | 0 |
| The Master and Margarita | 17 (10) | 70% (7/10) | 70% (7/10) | 65% (11/17) | 16 | 0% | 0 |
| A Gentleman in Moscow | 6 (4) | 100% (4/4) | 75% (3/4) | 83% (5/6) | 14 | 14% | 1 |
| The Name of the Rose | 8 (3) | 33% (1/3) | 33% (1/3) | 62% (5/8) | 8 | 0% | 1 |
| Ulysses | 15 (13) | 69% (9/13) | 69% (9/13) | 60% (9/15) | 22 | 4% | 0 |
| Les Misérables | 13 (11) | 91% (10/11) | 91% (10/11) | 85% (11/13) | 23 | 4% | 1 |
| Norwegian Wood | 11 (9) | 78% (7/9) | 78% (7/9) | 82% (9/11) | 13 | 0% | 0 |
| Crime and Punishment | 13 (10) | 80% (8/10) | 80% (8/10) | 69% (9/13) | 17 | 0% | 1 |
| Mrs Dalloway | 15 (15) | 60% (9/15) | 67% (10/15) | 67% (10/15) | 21 | 14% | 0 |
| The Da Vinci Code | 11 (8) | 100% (8/8) | 100% (8/8) | 73% (8/11) | 17 | 0% | 0 |
| My Brilliant Friend | 12 (7) | 86% (6/7) | 86% (6/7) | 92% (11/12) | 16 | 19% | 0 |
| On the Road | 18 (8) | 25% (2/8) | 12% (1/8) | 39% (7/18) | 14 | 0% | 1 |
| Wuthering Heights | 7 (0) | – (0/0) | – (0/0) | 57% (4/7) | 12 | 0% | 2 |
| The Hound of the Baskervilles | 13 (6) | 83% (5/6) | 67% (4/6) | 62% (8/13) | 10 | 10% | 2 |
| Night Train to Lisbon | 8 (6) | 100% (6/6) | 100% (6/6) | 88% (7/8) | 14 | 0% | 0 |
| The Island | 4 (4) | 75% (3/4) | 100% (4/4) | 100% (4/4) | 11 | 0% | 0 |
| The Glass Room | 4 (2) | 50% (1/2) | 50% (1/2) | 50% (2/4) | 15 | 60% | 0 |
| **All books (pooled)** | | **74%** | **74%** | **70%** | 265 | **10%** | 9 |

Queries per book: 16.9 on v15, 11.8 on step 1 and 6.9 on v16, on the same 17 books. *A Gentleman in Moscow* is undercounted by one: the Kremlin is in its route, but the matcher gave that stop to "Red Square". The counts per researcher, the books that lost places, the wider limit that was tried and not adopted, and the limits of a single run are in the v16 entry of [`PROMPT_CHANGELOG.md`](PROMPT_CHANGELOG.md).
