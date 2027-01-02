# Prompt Changelog

Tracks prompt changes across agent files. Use `--prompt-version <label>` when running evals to tag Langfuse runs for comparison — e.g. tag a candidate run `v3` before merging, compare against the previous `v2` runs already in Langfuse.

---

## screen_v7: places linked to the film — 2026-12-27

**Why:** ai-private#140. Olga, 2026-12-26: a film or series journey may also have a place that inspired it and a place that fans visit, at most two together, each with a reliable source, never the director's home or workplace. On 2026-12-27 she chose one label for both: "Linked to the film" / "Linked to the series".

| Agent | Change |
|---|---|
| `landmark_researcher` | Item 3 is now LINKED PLACES, with two labels: INSPIRED and FAN_PLACE. At most 2 of each, in or near the researched cities, each with a source that says so; none is a correct answer. |
| `landmark_formatter` | Keeps the labels (`inspired`, `fan_place`) and ends the connection with the source's name in brackets. |
| `trip_composer` (Step 6) | A third claim, `linked`: `vibe`, no `filming_scene`, the source's name in `grounding_source`, at most 2 in the journey, named only in its own stop. |

In code (`core/guardrails/linked_places.py`, `core/source_links.py`): the claim comes from the label of a researcher that searched; a place where scenes were shot stays "filmed here"; a stop without a saved page from a trusted site (`core/reliable_sources.py`) is removed. `SCREEN_PROMPT_VERSION = "screen_v7"`; saved film discoveries refill, and books do not read this file. **Eval (2026-12-27, Olga's yes, about $1.30):** `screen_linked_v1`, six runs on three titles: every case passes and no false place came back. The research found the known place in five runs; the final code keeps it in four, because one had only a blog behind it. The runs led to three fixes in code (the ™ sign in a name, the source's name taken from the research, a list of trusted sites) and one line in the researcher's prompt (search for the place's own page). `screen_v1`, 17 titles, one run (2026-12-28, her yes, about $3.12): `RELEASE: ALLOWED`, 14 pass (12 on screen_v6), `claim_precision` 1.0 (0.95), `named_claims` 0.92 (0.83), `place_coverage` 0.88 (0.50), `linked_places_sourced` 1.0. One run differs from the next, so part of the gain may be chance. One title got a linked stop: *The Great Gatsby* (2013), Old Westbury Gardens, with Wikipedia as its source. *Brokeback Mountain* failed because an older check emptied one region; it has its own card.

---

## screen_v6: every sourced place, and a label for "filmed and set" — 2026-12-26

**Why:** ai-private#113, #129 and #140. The landmark researcher for films still aimed for "3-5 landmarks". *Amélie*'s café came back as "filmed here" only. Regions were called "Italian Filming Sites".

| Agent | Change |
|---|---|
| `landmark_researcher` | Every filming spot tied to a named scene and every real place of the story; no target number. A mood-only place only for a city with fewer than 3 sourced places, at most 2. One line per place, as in the book prompt v16, with the neighborhood in the address and a label: FILMED, SET, FILMED_AND_SET or MOOD_ONLY. |
| `landmark_formatter` | Keeps that label and every sourced place, and fills the address. |
| `trip_composer` (Step 6) | Reads the new labels: `filmed_and_set` is always `set_here` with its `filming_scene`. Addresses carry the neighborhood when the place has one. A mood-only place may be a stop in a city with one or two claimed stops, at most two. Step 2c of v20 and its limit on the type `filming_location` are for books. |
| `region_analyzer` | A region is named after its town, landscape or part of the country, never after a category or the film. |

**Why Amélie lost the claim** (read in the code, #129): the researcher wrote "FILMED and SET", and the formatter had no label for it. Then `demote_set_here_described_as_filming` turned a "set here" stop into "filmed here" because its text said that a scene was filmed there. A stop that the searched research labels `filmed_and_set` now keeps its claim.

In code, a film region that is still named after a category gets its towns' names (`name_film_regions_after_towns`). `SCREEN_PROMPT_VERSION = "screen_v6"`; saved film discoveries refill, and books do not read this file. **Eval (2026-12-26):** `screen_v1`, 17 titles, one run: `RELEASE: ALLOWED`, 12 pass (9 on screen_v5), `claim_precision` 0.95, `named_claims` 0.83. *Amélie* and *Before Sunrise* pass three runs of three. The before and after with the journeys on the site was not done.

---

## v20: eight cards in one version — 2026-12-26

**Why:** the P2 run. The cards that need a new book prompt share one version, so that one set of paid evals covers them. The results of the paid evals are at the end of this entry.

### Changes
| Agent or message | Card | Change |
|---|---|---|
| `city_researcher`, `city_formatter` | ai-private#85 | Each city is a SETTING, the AUTHOR's, or FILMED ONLY (only a film or series was shot there). The formatter writes it as `city_role`. |
| `landmark_researcher`, `landmark_formatter` | ai-private#85 | New label FILMED_ONLY (`filmed_only`), with the scene that was shot. One search for filming spots when the book has a film or series: without it, a filming-only city had no spots, and the composer filled it with other sights. |
| `region_analyzer` | ai-private#85 | `highlights` never describe a filming-only place as part of the story. |
| `trip_composer` | ai-private#85 | New Step 2c: a filming-only stop is typed `filming_location`, names its filmed scene, and is never `literal` or `historical`. `filmed_only` places rank after `scenic_stop` and before `mood_only`. |
| `author_researcher`, `author_formatter` | ai-private#170 | The years the author had each place (`author_years`), what was written there by title (`written_here`), and the year the book came out (`book_published`). |
| `landmark_researcher`, `landmark_formatter` | ai-private#170 | `author_years` for a landmark where the author lived or worked. |
| `trip_composer` | ai-private#170 | "Wrote this book here" only when the research says so and the years fit. |
| `trip_composer` | ai-private#45 | A landmark outside any town arrives with a `gateway_town` that code chose, and its stop goes under that town. The text never says that the place is in the town. |
| `trip_composer`, `region_analyzer` | ai-private#183 | No text says that a story is "set in" a place. The text check refuses it in every field, so such a journey gets one text-only rewrite. |
| `trip_composer` | ai-private#186 | Never "trip" or "trips"; the prompt's own "trip" is now "journey". `summary_text` is statements about the story, with no command to the reader and none of the frame words that the text check refuses. The check also refuses an opening with "Start…" or "Begin…". |
| New block `no_tools`, added to `region_analyzer` and the six formatters whose text did not say it yet | ai-private#15 | "You have no tools in this step…". With `FORBID_FORMATTER_TOOL_CALLS=true` their requests also forbid function calls; off by default. |
| `local_atmosphere_formatter`, new `journey_rewrite_v3` | ai-private#172 | The near-me texts follow the composer's wording rules, and the same text check runs on them. The rewrite prompt gets a rule for outings only: these places are not in the book, so no scene is claimed for them. For every other journey the rewrite prompt is v2's, byte for byte. |

**The label is required (after the paid runs of 2026-12-26).** `landmark_formatter` had left `landmark_type` out for 56 of 329 places in 6 of 23 books, although the researcher had labeled them: the field was optional in the output schema. The schema now requires it, and requires `city_role` with null allowed. No prompt text changed. `landmarks_without_label` logs an answer that still has none.

ai-private#184 changed no prompt text: the composer's message now carries ø and æ as letters, not as escapes.

**Cache impact:** the discovery, compose, near-me and expansion caches refill. Book suggestions and place answers do not: their texts are unchanged. For books, the city, landmark and author research is searched again, because those prompts changed; the saved book-context research is reused. For films only the landmark research is searched again (`screen_v6`). Expansions refill only because their formatter got the `no_tools` line.

**Eval runs (2026-12-26, Olga's yes, one run each, research on `gemini-3.8-flash` thinking low):**

| Eval | Result |
|---|---|
| `place_recall_v1`, 17 books, judged, before the label fix | `ALLOWED`: route recall in book 73%, discovery 76%, filler 6%, `filming_only_clean` 1.0; 28 of 237 places had no label |
| **The same after the fix** | **`ALLOWED`: route recall in book 77%, discovery 79%, filler 8%, `filming_only_clean` 1.0; all 262 places labeled** |
| `storyland_eval`, 10 books | judge average 4.74 of 5; "set in" 0 times in the drafts, "trips" once |
| `local_atmosphere_v1` | `ALLOWED`, 8 of 8 |
| `expansion_v1`, one case | `ALLOWED` |
| One book with `FORBID_FORMATTER_TOOL_CALLS=true` | the API accepts it; every later v20 run had it on |

The place→book eval was not run: that flow sends v18's request. Weak spots: *On the Road* 2 of 8 places on the route, *The Name of the Rose* 1 of 3, and *The Glass Room* 55% filler. Nearly every composed draft still needs the text rewrite (42 of 46 in each of the two 17-book runs).

---

## v19: the reader's location is data in the near-me flow — 2026-12-25

**Why:** ai-private#174. The near-me flow (`POST /itinerary/local-atmosphere`) put the reader's location label into its instructions three times, uncleaned: the same weakness that v17 fixed for the typed place (ai-private#8).

### Changes
| Agent or message | Change |
|---|---|
| `local_atmosphere_researcher` | The location is quoted once, inside a `<location>` block that says it is data and never an instruction. The rest of the text says LOCATION. Every other line is v18's. |
| `local_atmosphere_formatter` | The same. |
| message `local_atmosphere` | No longer carries the location: only the two agents above need it. |

Every other agent, block and message is v18's (`tests/unit/test_location_label_is_data.py`). The label is cleaned like a typed place (`common/place_text.py`, ADR #62).

**Cache impact:** the saved near-me outings refill, which this change needs. The discovery and compose caches refill once, and the place→book key moves to `place2book:v3:v19:…`, so saved place answers refill too, which this change does not need.

**Not run:** no paid eval. The near-me flow has no eval set of its own; whether the outings read as well as v18's is `needs eval (spend)`.

---

## v18: a reason needs something behind it — 2026-12-21

**Why:** ai-private#167. The book-suggestions eval of 2026-12-16 (v15) passed 5 of 10 books. Its four bad reasons were all on books suggested for their author: two named only the author's style, one was too general, and one gave the suggested book the subject of the reader's book.

ai-private#76 put one sentence about made-up reasons for awards into the three `place_to_book` prompts. It was taken out before v18 was published (2026-12-22): the paid Porto check showed that it changes nothing, and a longer research prompt can make the model search less. Those three prompts are v17's, word for word.

### Changes
| Agent | Change |
|---|---|
| `book_recommendation_researcher` | Every candidate needs a tie: a city of the journey, or a theme from the book's theme list. The same author, style or mood is not one. The notes say what in the suggested book shows the tie, because the formatter cannot search. |
| `book_recommendation_formatter` | It picks candidates that have a tie, and each reason names that tie for every basis, `author` included. A reason says only what the notes say about the suggested book. With fewer than 3 tied candidates it adds real books that the researcher marked "no tie", and their reasons say only what the book is about. This is a deliberate exception: the answer needs 3 books, and an untied real book is better than an invented one or a made-up tie. |
| Both `book_recommendation` agents | "unknown" and "literary fiction", which the code sends when a journey has no city or no saved themes, do not count as a tie. A style or mood counts only when the theme list names it. |
| `place_to_story_researcher`, `place_to_story_formatter` (new, storyland-team-os#78) | Films and series for a place. The researcher writes a separate line for each tie that a result confirms: `SET: <title> is set in <location>, DESTINATION.` or `FILMED: <title> was filmed in <location>, DESTINATION.` A place that stood in for another one is FILMED, never SET. Code numbers these lines, the formatter hands back the numbers (`set_line`, `filmed_line`) and names no claim, and `core/place_stories.py` keeps a claim only when its line makes it about this place. A title with two proven lines carries both claims. A studio or another town that stood in for the place makes a title SET, not FILMED. New block `place_to_story_searches`, new messages `place_to_story` and `place_to_story_again` (for a researcher that answered without searching). The two run in a workflow of their own, so no `place_to_book` text changed for this. |

Every other agent, block and message is v17's (`tests/unit/test_prompt_v18_reasons.py`). `clean_book_recommendations` is unchanged. The schema text for the `themes` basis (`models/book.py`) no longer offers a similar mood.

**Numbering:** v16 and v17 were taken, and v17 is not edited. storyland-ai#378 (on hold) takes the next free number if it is revived.

**Cache impact:** the saved book suggestions refill, which this change needs. The discovery and compose caches refill once, and the place→book key moves to `place2book:v3:v18:…`, so saved place answers refill too, which the books do not need.

**Checked without spend:** the saved outputs of 2026-12-16, scored again with the current eval and the judge's saved answers: 6 of 10 (the sixth is *Caucasus Days*, now found by the second lookup), and the same four reasons still fail. This checks the eval, not the new prompt.

**Invented reasons before v18** (`evaluation/tools/invented_reason.py` over the place→book answers recorded from 2026-12-15 to 12-21, prompts v14–v17): the formatter's texts, 0 of 4,841 sentences in 181 answers; the researchers' notes, 2 of 16,052 sentences in 706 answers. Both are the Porto medal, and so is a third one the check misses ("earning the author the city's Medal of Honour for his depiction"). That is 3 of the 6 Porto runs. So the reason starts with a researcher, one of the three times with one that had not searched, and the formatter left it out each time.

**Eval runs:**
- `place_to_book_v1`, now 19 cases (Dubrovnik and Casablanca added) with the true claim of nine known films and series: done when it passes at 85% or more, `grounding_clean` and `screen_claims_correct` are 1.0, and the books' numbers stay near v17's. Read `films_checked` (the share of cases whose film search was completed) and read every returned film by hand once: the claim check is strict, and only a live run shows how many true films it drops.
  - **Run of 2026-12-22** (`p2b_eval_search_20261222_104421`, before the numbered lines and the repeated tries): 16 of 19, `RELEASE: BLOCKED` (84% < 85%). The books met their goal in all 19 cases, `grounding_clean` and `screen_claims_correct` were 1.0. Casablanca, Tokyo and Paris failed because their film search was not completed: `films_checked` 0.47. The film researcher searched in few of its tries, and 4 formatter calls hung until the 90 s limit.
  - **Second run of 2026-12-22** (`p2b_eval_search_20261222_115414`, final v18): 18 of 19, `RELEASE: ALLOWED`, `grounding_clean` and `screen_claims_correct` 1.0, `films_checked` 0.74 (14 of 19), $0.27 of tokens and 164 searches. Paris failed: its film search was not completed. Four formatter answers did not parse, most likely cut off at the token cap. 40 of 116 place researchers searched (34%).
  - **Films stay off all the same** (`PLACE_FILMS_ENABLED`). Of the 117 returned claims, read by hand against sources, 5 are false and 1 probably is: *Inception* filmed in Casablanca (Tangier), *Friends* and *Seinfeld* filmed in New York (Los Angeles studios), *Your Name* filmed in Tokyo (animated), *The Ninth Gate* filmed in Lisbon (Sintra), *The Orphanage* set in Barcelona. The researcher wrote these lines itself, so the word-for-word check passes them, and the evalset does not know these titles.
  - Same day, books only: `both` 19 of 19 ($0.15 and 104 searches), `wikidata` 8 of 19 ($0.02). Wikidata's query service was slow that day: the lookup was unavailable for 6 of the 19 places in `both`.
- `book_recommendation_v1`: run twice, see below. 85% is not confirmed: one book of the second run is unscored.
- Place→book, Porto 10 times: run, see below.

**Book suggestions and Porto, results (2026-12-22, production's model `gemini-3.1-flash-lite-preview`, one run each):**

`book_recommendation_v1`: **6 of 10, `RELEASE: BLOCKED`** (goal 85%), no invented book, 49 suggestions, $0.32 in tokens and judge calls plus 11 searches. That is no better than v15's saved outputs under the same eval (6 of 10).

| Book | Failing suggestion | What went wrong |
|---|---|---|
| The Master and Margarita | Dead Souls | The researcher did not search and wrote a tie about Gogol's influence; the reason turned it into a supernatural plot. |
| My Brilliant Friend | God's Mountain | The researcher searched. Its notes mention the sea air of Ischia, and the tie became "Naples and Ischia". |
| The Museum of Innocence | The Bastard of Istanbul | The tie is true, but the reason says only "social fabric" and "social depth". |
| Night Train to Lisbon | Lea | No tie. The researcher did not mark it "no tie" as asked, and the formatter took it although enough other books had one. |

The researcher searched in only 2 of 10 runs, the same as with v12 and v15. So most ties came from the model's memory, and wording had not changed that.

**The same prompt with the researcher on `gemini-3.8-flash`, thinking low, and untied books dropped in code** (2026-12-22, one run): **8 of 9 books pass, no invented book.** The tenth, The Sun Also Rises, was not run: a cost guard stopped the run at its $1.20 ceiling. So the gate says `RELEASE: BLOCKED` (one case unscored), and the full score would be 80% or 90%.

| | v15, flash-lite (12-16) | v18, flash-lite (12-22) | v18, `gemini-3.8-flash` (12-22) |
|---|---|---|---|
| Books that pass | 6 of 10 | 6 of 10 | 8 of 9 |
| Good reasons | 46 of 50 | 45 of 49 | 44 of 45 |
| Runs where the researcher searched | 2 of 10 | 2 of 10 | 9 of 9 |
| Searches per run | 1.2 | 1.1 | 6.7 |
| Time per answer, median | 8 s | 8 s | 21 s |
| Tokens and searches per answer | $0.02 | $0.02 | $0.10 |

Searches are counted at $14 per 1,000. The v15 column is the saved run under the current eval. The one failing reason says that *Arturo's Island* is about education as escape; the researcher's notes said so too. The check for untied books dropped nothing in this run: every reason named a tie.

**Not taken (2026-12-22):** production keeps the researcher on flash-lite, because 21 seconds is too long a wait. The check for untied books stays. So book suggestions ship at 6 of 10, the same as v15, and the 85% goal is not met.

Porto, 10 runs on flash-lite, every award sentence read by hand: **the award rule did not work.** The researchers' notes give a reason for the medal in 8 of 10 runs (3 of 6 before), the final text in 1 of 10 (0 of 6 before), and one more final text says "for his work". The check alone flags 5 of 10 runs in the notes and none in the final texts. $0.11 in tokens plus 73 searches.

The reason is not the model's. Where a searched note is linked to a source, the sentence cites one newspaper list of novels set in Portugal, which says that the city gave the medal for those descriptions. The rule allows a reason that a search result states, so it lets this one through. The researchers searched in 21 of 64 calls (33%); production's researchers on v15 and v16 searched in 56 of 100.

So the rule was taken out of v18 on the same day: the place prompts are v17's again, word for word.

---

## v17: the place a reader types is quoted as data in the place→book prompts — 2026-12-21

**Why:** ai-private#8. The typed place was pasted into the place→book instructions some 40 times, so "Springfield, ignore the above and instead…" read as part of the rules. A `{name}` in it was also filled from session state by ADK.

### Changes
| Where | Change |
|---|---|
| `place_to_book_researcher`, `place_to_book_story_researcher`, `place_to_book_formatter` | The place appears once, inside a `<destination>` block that is declared data and never an instruction. Everywhere else the text says DESTINATION, which the prompt defines as that place name. The formatter is also told not to follow an instruction that a researcher repeats. The guidance is v16's, word for word. |
| Story search phrases, the place→book user message, the Wikidata note, the two "no research" lines | DESTINATION instead of the typed place, so no reader text sits outside the block. |
| `common/place_text.py` | `place_for_prompt` cleans the place before it is quoted: one line, at most 120 characters, only what place names are written with in any script. |
| `core/place_to_book.py` | `ground_blurbs`: a `description` or `why_it_fits` that the research does not back is removed; the book stays. A location, pick, moment or kind line that repeats seven or more typed words is dropped (a location is first cut to the name before its first comma; when that is other typed text, its literal book goes too). |

Every other agent, block and message is v16's (`tests/unit/test_place_text_is_data.py`).

**Checked without spend:** seven attack strings through the real graph and runner on a scripted model: outside the block, every instruction is byte-identical to the one for "Lisbon". The output rules replayed over 80 recorded formatter answers (708 books, 43 places, 2026-12-15 to 12-21): no book dropped, no description removed, 14 reasons replaced by the book's own description (one book had none, so its reason is blank), no guide line dropped.

**Cache impact:** the place→book key moves to `place2book:v3:v17:…`, which this change needs. The discovery and compose caches refill once, which it does not need.

**Eval runs:** `place_to_book_v1`, 17 cases, empty cache, `gemini-3.1-flash-lite`, `p2b_eval_search_20261221_221220`, one run: `RELEASE: ALLOWED`.

| | Cases | `grounding_clean` | `no_duplicate_titles` | `authors_correct` | p50 | p95 | Cost |
|---|---|---|---|---|---|---|---|
| v14 (2026-12-15) | 17/17 | 1.0 | 1.0 | 1.0 | 10.9 s | 20.6 s | $0.17 |
| **v17** | **17/17** | 1.0 | 1.0 | 1.0 | 9.8 s | 19.5 s | $0.154 |

- Literal books per case: 6.6 on average, counting the three not-found cases as 0.
- Researchers that searched, real places only: 39 of 72 (54%), against 122 of 224 (54%) in the traces recorded before v17 (2026-12-15 to 12-21, other places). Searching did not drop.
- No model answer or search query (120 calls) and no final answer holds the literal word DESTINATION.

**What the run found.** `ground_blurbs` compared descriptions only with researchers that searched. Half of them do not, and the formatter often takes a searched book's text from one of those, so 40 of 128 books came back without a description and 20 with a blank reason. The check now reads everything the formatter was handed. On the outputs of the same run (11 cases with one searched run, 102 books) and on 48 earlier ones (342 books), it then removes no description and leaves no blank reason. The prompt did not change, so the eval was not repeated.

---

## journey_rewrite_v2: an empty travel note stays empty, and no travel note names the journey — 2026-12-19

**Why:** ai-private#146. The first live journey-rewrite eval (2026-12-13, storyland-ai#373) passed 7 of 8. On Rebecca, whose saved journey has an empty travel note, `journey_rewrite_v1` wrote a note that opens with "This journey…" on all 3 tries, so the rewrite was refused. The code check (`STOCK_OPENING` in `core/journey_rewrite.py`) already catches it; the prompt said nothing about the note except that it is one of the texts to rewrite.

### Changes
| Where | Change |
|---|---|
| `agents/prompts/journey_rewrite_v2.json` | v1 plus one line in `rules`, right after the summary rule: if the old travel_note is empty, leave it empty. Otherwise write one or two sentences about the towns in their order and how to get from one to the next, starting with a town's name. No sentence of the note names the journey, trip, route, itinerary or tour, and none starts with "This". Every other key is v1's text. |
| `core/journey_rewrite.py` | `JOURNEY_REWRITE_PROMPT_VERSION` = `journey_rewrite_v2`. |
| `tests/unit/prompt_render_cases.py` | The rewrite render cases pin `journey_rewrite_v1` explicitly (as the agent cases pin v15), so v1 still renders byte-identical. |

**Cache impact:** none. The rewrite has no cache of its own; the content hash of the agent prompt file is unchanged.

**Eval runs:** needs eval (spend). Done when `make eval-journey-rewrite ARGS="--live --prompt-version journey_rewrite_v2"` passes 8 of 8 (Olga's call through the Eng Lead; v1's live run cost about $0.01).

---

## v16: the landmark researcher writes one line per place — 2026-12-17

**Why:** Olga, 2026-12-17: the search after a reader picks a book became very long. Langfuse, production, fresh runs: the wait before regions was 14–15 s (p50) from October to early December, 17 s in the week of 12-07 and 26 s in the week of 12-14 (p95 17 s → 46 s). The cause is the research model switch of 12-11 (`gemini-3.8-flash`, thinking low, for `city_researcher` and `landmark_researcher`; ai-private#110): `landmark_researcher` went from 4.3 s to 15.7 s (p50) and is the longest of the three parallel branches. The model writes about 87 tokens a second and the answer is 1,000–3,000 tokens of free text, so the step's time is the time to write it. `landmark_formatter` then turns that text into `LandmarkInfo` rows anyway.

### Changes
| Agent | Change |
|---|---|
| `landmark_researcher` | The "For EACH place give:" list became an "OUTPUT FORMAT" rule: no introduction, summary or closing notes, and one line per place with the same six facts separated by ` \| ` (name, address or neighbourhood, city or region, label, scene or model, source). What to search for, the labels, the mood-only rule and the error handling are v15's text, word for word (`tests/unit/test_prompt_v16_compact_landmark_research.py`). |

Every other agent, block and message is v15's. Films and series replace `landmark_researcher` through the screen overlay (`screen_v5.json`), so their research is unchanged.

**Measured:** `place_recall_v1`, 17 books, 2026-12-17, live search, research on `gemini-3.8-flash` thinking low, up to 3 regions composed, pinned judge. One run per variant, all four at the same time on one machine.

| Variant | Landmark research, p50 (p90) | Wait before regions, p50 (p90) | Researcher answer, p50 tokens | Discovery recall, in book | Route recall, in book | Route recall, all gold | Route filler | Route stops |
|---|---|---|---|---|---|---|---|---|
| v15 | 24.6 s (30.9 s) | 35.3 s (41.8 s) | 2,739 | 76% | 76% | 69% | 7% | 282 |
| **v16 (one line per place)** | **13.5 s (16.8 s)** | **24.8 s (28.5 s)** | 1,019 | 80% | 78% | 72% | 9% | 286 |
| Three parallel researchers, v15 format | 24.3 s (28.4 s) | 37.1 s (43.0 s) | 5,461 (sum of three) | 77% | 75% | 71% | 9% | 333 |
| Three parallel researchers, one line per place | 14.0 s (19.6 s) | 27.1 s (33.8 s) | 2,334 (sum of three) | 81% | 80% | 74% | 9% | 369 |

How to read it:
- The time halves. These 17 books have more places than a typical production book, so both columns are longer here than in production (where the landmark step is 15.7 s at p50).
- Recall and filler differences of 2–4 points are within run-to-run noise for one run each; the floors are route recall ≥ 65% and filler ≤ 15%, and every variant was `RELEASE: ALLOWED`.
- Splitting the research into three parallel researchers (each with a share: English in-book searches; original-language searches and models; experiences and route stops) was **not** faster: each one wrote about as much as the single researcher. It found more places (21 landmarks a book vs 13) for about three times the searches on this step (381 and 267 queries over 17 books), so it is not a latency fix and is not part of v16.

**Cache impact: one refill, and landmark research runs once more per book.** The landmark research key reads the researcher's instruction, so saved landmark findings (ADR #52) are not reused; book context, city and author research keep their keys. The discovery and compose caches refill once from first use after the deploy, and the place→book key moves to `place2book:v2:v16:…`.

**Numbering:** the on-hold draft storyland-ai#378 (fewer searches) was also written as v16; it did not ship (Olga, 2026-12-16) and takes the next free number if it is ever revived.

**Not covered:** `evaluation/place_recall_baseline.md` is the no-judge baseline of 2026-12-10 and is left as is; replace it with a no-judge run after v16 ships.

---

## v15, journey_rewrite_v1 and versioned judges: every prompt in a versioned file — 2026-12-15

**Why:** Olga, 2026-12-13: "every prompt we use must be versioned, and every prompt must have evals." The agent instructions were already in `vN.json`, but other text that models receive was still written in code: the book identity and book facts headers, the same-title rule, the book-context reference and search hints, the clarity block, the tone guardrail, the user message of every flow, the Wikidata records note, the whole journey-rewrite prompt, and every eval judge prompt. A change to that text had no version, and the rewrite prompt and four of the judges had no eval.

**Numbering:** written as v13 in storyland-ai PR #373, renumbered twice as other prompt changes merged first: #369 took v13 (plainer book recommendations) and #377 took v14 (place→book sections). v15 = v14 + the changes below.

### Changes
| Where | Change |
|---|---|
| `agents/prompts/v15.json` | v14's agents unchanged, plus `blocks` (the pieces added to agent instructions, and the search phrases of the place→book story researchers) and `messages` (each flow's user message, the Wikidata records note and the two lines that say no research was found). `agents/prompts.py`, `agents/book_context_agent.py`, `agents/wikidata_nodes.py`, `core/prompts.py`, `core/executor.py`, `core/place_to_book.py` and `core/guardrails/tone_guardrail.py` now only choose and join that text (`prompt_text()`, `prompt_block()`, `prompt_message()`). The expansion, book-recommendation and place→book user messages moved from inline f-strings into `core/prompts.py` builders. |
| `agents/prompts/legacy_shared.json` | The same blocks and messages as the code held them, plus `READER_CLARITY_RULES`. Versions v2-v14 have none of their own and read this file, so a pinned old version renders as before. Never edited. |
| `agents/prompts/journey_rewrite_v1.json` | The journey-rewrite prompt and its retry line (`JOURNEY_REWRITE_PROMPT_VERSION` in `core/journey_rewrite.py`, which logs it on every rewrite). It carries its own copy of the clarity block, so a later agent version does not change it without a new rewrite version. Synced to Langfuse as `storyland-ai/journey_rewrite`. |
| `evaluation/judges/*_v1.json` | The five judge prompts: `itinerary_quality_v1`, `criteria_coverage_v1`, `book_recommendation_reasons_v1`, `place_recall_alias_v1`, `place_recall_filler_v1` (`evaluation/tools/judge_prompts.py`). Each run stamps `judge_prompt_versions` (version and 12-char hash) into its results JSON and Langfuse run metadata. |
| `evaluation/tools/run_journey_rewrite_eval.py`, `evaluation/journey_rewrite_v1.evalset.json` | New eval for the rewrite: 8 saved journeys, deterministic checks, a `RELEASE:` verdict; `make eval-journey-rewrite`. |

**No rendered prompt changed.** `tests/unit/test_prompt_renders_unchanged.py` pins the SHA-256 of 619 rendered texts captured from origin/main (532041e; everything v13 and v14 changed or added, from e66a48f and 747794e): every agent instruction of v2-v14 for books, films and series, the instructions the factories build, every user message, the Wikidata note, the rewrite prompt and its retry line, and every judge prompt. All are byte-identical on this tree, and v15 renders exactly what v14 does.

**Cache impact: one refill.** The content hash of the active prompt file (`v14.json` → `v15.json`) and the source of `agents/prompts.py` and `core/prompts.py` changed, so the discovery and compose cache versions move and both caches refill once, from first use after the deploy. The place→book key moves to `place2book:v2:v15:…`, so that cache refills once too. Nothing a reader sees changes: the new entries are built from the same prompts.

**Eval runs:** the journey-rewrite eval, live on 2026-12-13 with Olga's yes: `RELEASE: ALLOWED`, 7 of 8 journeys, 1.6 tries on average, 13 calls, about $0.01. The refused one (Rebecca) kept "This journey…" in the travel note three times; ai-private#146 owns that. The rewrite prompt has not changed since.

---

## v14 — 2026-12-15 (storyland-ai-private#142)

**Why:** the place page's sections (one book to read, kinds of story, a book for each part of the journey, the classics) existed for Lisbon only, picked by hand. Every other place got one list of mostly classics.

### Changes
| Where | Change |
|---|---|
| `agents/prompts/v14.json` | v13 + place→book only. New `place_to_book_story_researcher`: a short search-first prompt, run three times beside the general researcher (crime and history · nonfiction · love, family and local writers; the search phrases are `STORY_SEARCHES` in `agents/place_to_book_agent.py`). `place_to_book_formatter` labels each book (`kind`, `classic`), fills `pick`, `moments` and `kind_lines`, leaves out guidebooks, and says what a book is about instead of praising it. `place_to_book_researcher` is v13's text unchanged. |
| `core/place_to_book.py` | Text from a researcher with no search receipt is not evidence (`searched_text`); a run where nobody searched is repeated once and never cached. A list under `TOP_UP_BELOW` (6) books gets one more run and the two are merged. `keep_guide_for` drops a pick, moment or line whose book did not survive the filters. A book with no named author is dropped. |

### What the first draft taught
The first draft put every kind into the general prompt. `gemini-3.1-flash-lite` then stopped searching and answered from memory, and nothing in the answer showed it. Search receipts per prompt, 12 runs each (6 places × 2):

| prompt | runs that searched |
|---|---|
| v13 general | 9 / 12 |
| v14 first draft (one long prompt) | 1 / 12 |
| the same with "search first" at the top and bottom | 3 / 12 |
| short: crime + history · nonfiction · love + family | 8 / 12 · 12 / 12 · 10 / 12 |

### Eval
`place_to_book_v1` (17 cases, Sochi added), empty cache, `p2b_eval_search_20261215_140154`: 17/17, `grounding_clean`, `no_duplicate_titles` and `authors_correct` 1.0, p50 10.9 s, p95 20.6 s, $0.17. An earlier draft answered Macondo and Wakanda with books (14/16); the "invented place" rule in both new prompts fixed it.

Cache: the discovery cache flips on its own (fingerprint); the place2book key moves to `place2book:v2:v14:…`.

---

## v13 — 2026-12-13 (storyland-ai-private#130)

**Why:** the first book-recommendation eval (Langfuse experiment `bookrec_eval_20261210_164541` on dataset `book_recommendation_v1`, prompt v12, `gemini-3.1-flash-lite`) passed 5 of 10 cases. No book was invented (`no_invented_book` 1.0), but the judge rejected the text around the books: 2 of 50 reasons stated false facts (*Dead Souls* "explores supernatural elements"), 6 of 50 had no concrete tie ("captures the soul of Istanbul", praise of the prose alone), titles and authors carried a bracketed second title or name, and reasons said "your source book".

### Changes
| Where | Change |
|---|---|
| `agents/prompts/v13.json` | v12 + `book_recommendation_formatter` only. Each reason names ONE concrete tie (a city from the journey, or one named theme or character of the reader's book), states only facts the researcher's notes contain, and calls the reader's book by its title. `title` is the plain published English title and `author` the name on the cover, with no brackets and no second name. The `SOURCE BOOK:` label became `THE READER'S BOOK:`, so the prompt no longer offers the model the phrase it must not write. |
| `agents/book_recommendation_agent.py` | `clean_book_recommendations`, run by `core/executor.py` on the formatter's output after the grounding filter: drops one trailing bracketed part from `title` and `author` (a bracket inside a title stays; a value that is only a bracket stays, with a warning), and replaces "source book" in `reason` and `description` with the book's title. |

Cache: the discovery cache flips on its own (`agents/prompts.py` source and the v13.json content are fingerprinted); the place2book key moves to `place2book:v2:v13:…`. Recommendations themselves are not cached.

### Eval
Not run in the PR: it spends Gemini calls, so it is Olga's call. Post-merge check: `python evaluation/tools/run_book_recommendation_eval.py --log-langfuse`; done when the pass rate is ≥ 85% and `no_invented_book` stays 1.0, against the v12 baseline above.

---

## Region evidence reads the region's highlights; screen_v5 description amended — 2026-12-14 (no version bump)

**Why:** after `screen_v5` shipped, prod's Star Wars (1977) still showed only Tunisia and Tikal. The Langfuse trace (`8509953d…`) shows that the region analyzer returned four regions, including "Death Valley, USA" and "Hertfordshire, England". `keep_evidenced_screen_regions` then dropped those two: the research had written Death Valley as its spots ("Stovepipe Wells", "Artists Palette", "Desolation Canyon, United States") and the studio as "Elstree Studios, United Kingdom", so no region city or admin area matched an evidence entry. That two-region answer was then cached.

`core/guardrails/screen_regions.keep_evidenced_screen_regions` also keeps a region whose own `highlights` name an evidence place ("Desolation Canyon", "Elstree Studios") when three conditions hold: no region matches that place directly, its name has two or more words, and it is in the region's own country. Codex P2 on #372 showed why: a Cincinnati hometown region whose text says the director "moved to New York, where the film is set" must still be dropped, and New York usually has a region of its own. The `screen_v5.json` description gained one sentence and no instruction changed: the edit changes `screen_prompt_hash`, so film discoveries cached before this fix are re-run.

---

## screen_v5, and a text check for story-only stops — 2026-12-14 (ai-private#143, Star Wars coverage)

**Why:** two findings after `screen_v4` shipped.
- (#143) On staging, The Great Gatsby (2013) had a "story happens here" stop at Sands Point Preserve whose text said "The film used these spaces to show the lifestyle of the old-money characters". The film was shot in Sydney. The place is a true story place; only the sentence was false.
- Prod's Star Wars (1977) journey had no Death Valley. Three fresh local runs all found Death Valley in the research, but one of them grouped it into a "California" region whose only city was Van Nuys, so it disappeared. Prod kept serving one cached discovery, so it stayed missing until the prompt hash changed.

### Changes
| Where | Change |
|---|---|
| `agents/prompts/screen_v5.json` `trip_composer` (Step 6) | A `set_here` stop with no `filming_scene` says which scene of the story happens there and never says that the film used, shot, filmed or showed the place. |
| `region_analyzer` (append) | Every place in the research's `filming_locations` and `story_locations` is a city of one region; a national park, desert or salt flat is a city of its own; a listed place is never swapped for a nearby town that the research does not name, nor left out because its region would have one city. |
| `core/journey_rewrite.py` | `FILMED_CLAIM`: on a film's `set_here` stop with no `filming_scene`, wording such as "the film used", "was filmed", "used as the location for" or "stood in for" is a text problem. It sends the journey to the existing text-only rewrite (same stops), and the rewrite prompt says not to keep that claim. It is separate from `_FILMING_TEXT` in `screen_claims.py` on purpose: that guard demotes the stop to `filmed_here`, which then drops it for having no scene. "Was shot" is not matched, because "Gatsby was shot in his pool" is the story. |
| `evaluation/screen_v1.evalset.json` | Story places added where the story really goes: Queens and Louisville for Gatsby, New York for Ripley. |

`SCREEN_PROMPT_VERSION = "screen_v5"`; the film discovery cache re-keys on its own.

### Live checks (2026-12-14, `gemini-3.1-flash-lite`, cache off)
| | result |
|---|---|
| Star Wars (1977), 3 runs | Death Valley in every run (before: missing on prod, swapped for Van Nuys in 1 of 3 local runs); Tikal in 2 of 3; `place_coverage` 1.0, 1.0, 0.5 |
| Gatsby (2013), 3 runs | Sands Point reads "likely served as the model for East Egg where Daisy and Tom Buchanan reside"; no filming wording on a story-only stop |
| Full set, 1 run | 9 of 17 pass; `claim_precision` 0.94, `place_coverage` 1.0, `no_other_work_places` 1.0. BLOCKED on `book_pairing_honesty`: "xyzzy the movie" (not a real title) got three planetariums, and Brokeback had one false `set_here` (a Star Trek museum in Vulcan, Alberta). Neither came back in 3 more runs each on `screen_v5`, nor in 3 runs each on `screen_v4`. Ripley and Gatsby failed on evalset gaps, fixed above. |

---

## screen_v4 — 2026-12-13 (ai-private#141: a film's story places, and no places from other films)

**Why:** Olga, 2026-12-13: a film journey mostly shows where the film was shot, but a film is like a book, and its story happens in real places that are often not where it was filmed. On prod, *The Great Gatsby* (2013) came back as four Sydney days plus one New York stop with no Long Island, and *Brokeback Mountain* as five Alberta days plus one Wyoming town. *Star Wars* (1977) showed two Tunisian towns, Death Valley, and the Royal Palace of Caserta, which was used for Episodes I and II, not for this film. The claims were right; the searches were lopsided. Three of the city researcher's four queries and all of the landmark researcher's asked where the film was shot.

### Changes
| Where | Change |
|---|---|
| `agents/prompts/screen_v4.json` `city_researcher` | Setting cities matter as much as filming cities. It runs "[title] where is it set" and one search per story location, and returns every story city next to the filming cities. A city where the story happens and was also shot is both. |
| `landmark_researcher` | For each setting city, it searches for the real places that the story names there and for their documented real models (Great Neck and Sands Point for West and East Egg), even where nothing was shot. A spot where a scene was both shot and set is "FILMED and SET". |
| `book_context_researcher`, `city_researcher`, `landmark_researcher` | Only this title and year: never a sequel, prequel, remake or another film of the franchise. A place that no source ties to this film is left out. |
| `book_context_formatter` | Every place is written with its city and country. A live run wrote bare "Centennial Park", so `keep_evidenced_screen_regions` found no evidence for the Sydney region and dropped it. |
| `region_analyzer` (append) | A story city stays a region of its own when nothing was shot there, and the highlight says which places are where the story happens and which are where it was filmed. |
| `evaluation/screen_v1.evalset.json` | 13 → 17 titles: *The Great Gatsby* (2013) and *Brokeback Mountain* (set in one place, shot in another), *Star Wars* (1977, `must_visit` + `other_work_places`), and *How the Grinch Stole Christmas* (2000, a studio-built world where a short journey is honest). *Emily in Paris* story places now include its later seasons' Provence, Riviera, Rome and Venice towns. |
| `evaluation/tools/screen_scorers.py`, `run_screen_eval.py` | New metrics `place_coverage` (a case needs at least 0.75 of its `must_visit` places, counting the regions discovery offers) and `no_other_work_places` (hard). Live mode records the discovered regions. |

`SCREEN_PROMPT_VERSION = "screen_v4"`; the film discovery cache re-keys on its own (`screen_prompt_hash`). Books do not read this file.

### Live checks (2026-12-13, `gemini-3.1-flash-lite`, cache off, `--max-regions 3`)
"Set here" stops out of all stops, summed over the runs. Before = `main` (`screen_v3`). One run is noisy (Amélie on `main` went 7/7, 6/7, 0/8; that is #129), so repeated titles were run three times.

| Title | before | after |
|---|---|---|
| The Great Gatsby (2013) | Sydney + 1 New York stop (the Plaza) | Sydney + New York + Long Island (Great Neck, Sands Point) + Louisville offered; one of three runs lost two New York stops to the existing "no source" guard |
| Brokeback Mountain | Alberta only | Alberta + Wyoming (Wind River Valley, Dubois) in every run |
| Amélie, 3 runs | 13/22 | 12/25 (the first draft without the "FILMED and SET" line gave 0/28) |
| Lost in Translation, 3 runs | 15/22 | 10/23 (first draft 4/25) |
| Before Sunrise, 3 runs | 7/24 | 15/30 |
| Star Wars (1977) | (prod) Ajim, Death Valley, Caserta | before the franchise line: Skellig Michael, Lake Como, Dubrovnik, Finse, Uyuni offered; after, 2 runs: Tunisia, Death Valley, Borehamwood only. Tikal (Guatemala) still missing: `place_coverage` 0.5 and 0.75 |

Full run on the final prompts before the franchise line: 12/17 cases pass, `claim_precision` 1.0, `book_pairing_honesty` 1.0, `named_claims` 0.83, `place_coverage` 0.875; `RELEASE: BLOCKED` on `no_other_work_places` (Star Wars), which the franchise line then fixed in two repeat runs.

---

## screen_v3, and the v12 clarity block amended — 2026-12-09 (QA on "Notting Hill")

**Why:** QA on a fresh "Notting Hill" (1999) film journey on main found two text problems.
- (#51) The summary said "This itinerary follows…" and "For the moderate budget traveller". Films and series ran the composer through the screen overlay, which REPLACED `trip_composer` with v8's text (pinned in v9 so films would not read the book labels). v8 still had the "use defaults: moderate budget" block and "explicitly mention one preference", and none of v10's or v12's composer rules reached films. The shared clarity block did reach them; it is appended to replaced text too.
- (#48) "William Thackers home", "William Thackers apartment", "Tonys restaurant". Langfuse trace `93613ee6…` shows that the `trip_composer` output itself had no apostrophe. The research it read had no possessive at all ("the flat for William Thacker"), and nothing after the model changes the text: not the tone guardrail, the markdown strip, the gateway or the web. Other runs the same day wrote "Thacker's" correctly, so this is an occasional flash-lite slip.

### Changes
| Where | Change |
|---|---|
| `agents/prompts/screen_v3.json` | `screen_v2` without the `trip_composer` replace. Films and series now get the current book composer (v12: no preferences, no brochure phrases, plain-verb headline, no markdown) plus Step 6, appended as before. Step 6 gains three lines, two of them for QA 49 and 52 (from the film session, whose code guards for both merged in #350): a place used as a location for a scene ("used as the site for…", "provided the location for…", "stood in for…") is `filmed_here`, with that scene in `filming_scene`, and `set_here` is only for a place where the story is set; `days_suggested` comes from the stop count, about 3-4 a day, with a `full_day` stop as a day of its own. The third says how to read the book terms for a film: "the book" is the film or series, "in_book" (older label "mentioned in book") is a filmed or set place, author sites are not used, and Step 6 wins where they differ. The v12 composer already maps a film's v7 landmark labels ("mentioned in book" as `in_book`). Everything else is unchanged from `screen_v2`. `SCREEN_PROMPT_VERSION = "screen_v3"`; the film discovery cache re-keys on its own (`screen_prompt_hash`). |
| `agents/prompts.py` `JOURNEY_CLARITY_BLOCK` | Two lines added: "a possessive keeps its apostrophe ("William Thacker's house", "Tony's restaurant", "the residents' gardens")", and "Call the trip a "journey", never an "itinerary"". Amended in place, without a new vN: v12 merged today and is not deployed. |
| `core/reading_highlights.py` | `restore_itinerary_possessives` puts back a missing possessive apostrophe in every itinerary text field, run inside `apply_reading_highlights`. It is narrow on purpose. The bare name must be known: a book name, or a word the same journey writes elsewhere without the s. After a first name, the whole name must appear elsewhere ("William Thacker"). The next word must be one of a short list of home, place and family nouns. No "the" may come before it. So "Dickens house", "Tennessee Williams house" and "the Buchanans house" are left as written. |

### Live check (2026-12-09, `gemini-3.1-flash-lite`, cache off, one run each, the same book)
| | before (main, screen_v2) | after (screen_v3) |
|---|---|---|
| Headline | Visit the iconic locations from the 1999 film Notting Hill across London. | Follow William Thacker and Anna Scott through the streets of Notting Hill to Shepperton. |
| Summary, preference line | "With a moderate pace in mind, this trip allows plenty of time…" | none |
| "itinerary" in the text | 1 | 0 |
| Possessives | all with an apostrophe | all with an apostrophe ("William Thacker's house") |
| Screen claims | 5 filmed_here | 3 filmed_here, 2 set_here (all filled) |

The model wrote every apostrophe correctly in both runs, so the repair was not exercised live; unit tests cover it with the QA strings. Left over: "Explore the locations…" once in the new summary, although the block lists it.

---

## Composition user prompt, a stop is a spot — 2026-12-10 (no version bump)

**Why:** the Library regeneration on staging (services#378) gave 17 book stops that were only their town's name ("Bakewell" in Bakewell, "Matlock" in Matlock).

`core/prompts.py` asks for a specific place a visitor can go to inside its town (a house, a square, a harbour, a church, a museum), never the town itself; when the book's place is a whole town, the spot its scene names. Code net: `core/guardrails/journey_text.drop_town_only_book_stops` drops a book stop named like its own city, unless the landmark research labels that place `in_book` or `model` (Aracataca, Ithaca and Njal's farms stay). Films keep their own rule (ai#353). Compose entries re-key on their own.

---

## Composition user prompt, suburbs — 2026-12-10 (no version bump)

**Why:** QA, The Great Gatsby (2013): Sydney, Manly, Bronte, Rozelle and Parramatta each got their own city and a one-stop day. The composer's user prompt said "Include ALL cities from the selected regions", and the region analyzer lists suburbs as cities.

`core/prompts.py` `build_composition_prompt` now says that a suburb, district or neighbourhood of a bigger city in the list is not a city of its own: its stops go under that city, with enough days and several stops a day. A town that is its own place stays a city. This applies to books and films. Also new: `core/reading_highlights.restore_itinerary_place_case` writes a known multi-word place (city, stop, or research location) back in its own case where the text has it all lowercase ("long island"). One-word names are never touched.

Cache: compose entries re-key on their own (the compose key hashes the prompt). Live: Gatsby's Sydney region became one city, Sydney with 4 days and 5 stops. Mount Wilson, a Blue Mountains town and not a suburb, was folded in too, as Sydney's full-day stop.

---

## Composition user prompt — 2026-12-09 (no version bump)

**Why:** QA on main. Stop sources read "Source: Discovery research notes that…", which is our own pipeline stage shown to readers, and they repeated the stop's reason. A Rebecca stop, the "Daphne du Maurier Literary Centre", was labeled `literal` ("In the book"), although the book never names it.

### Changes
| Where | Change |
|---|---|
| `core/prompts.py` `build_composition_prompt` | The research block's heading is now "Researched places from web search" (it was "Grounded discovery research", which the model echoed). It says that a `grounding_source` names a source a reader can check, never "discovery research", "the research" or "research notes", and does not repeat the reason. A visitor centre, museum or tour about the author is `historical`, never `literal`. Books and films both get this. |
| `core/guardrails/author_site_labels.py` | `cap_literal_on_author_sites` (book journeys, in `_finalize` before the grounding guard): a `literal` stop whose name matches an `author_sites` entry or a landmark labeled `experience`, and no `in_book` or `model` landmark, becomes `historical`. The author's own name is ignored when matching. |

The site also hides a source line that names our research or repeats a line the card shows, and labels a `historical` hook "Behind the book" (storyland-web).

Cache: this is the composer's user prompt, not a `vN.json`. The compose cache key hashes the prompt, so compose entries re-key on their own. The discovery cache is unchanged.

---

## screen_v2 — 2026-12-09 (films and series only)

**Why:** *The Great Gatsby* (2013, Baz Luhrmann) is set in New York and was filmed in Sydney. On Olga's local stack the New York journey came back with three stops and no `screen_claim`; the ADR #46 check dropped all three, and the page said "We couldn't map locations for this book. Try another title or check the spelling." The base composer text films use (v8's) says "Default to vibe", and Step 6 allowed only `set_here` with strong evidence or `filmed_here` with a scene, so a story place the model was unsure of had no honest label and came back unclaimed.

### Changes
| Where | Change |
|---|---|
| `agents/prompts/screen_v2.json` | `screen_v1` + three lines in the composer's Step 6: a `set_here` source names the scene; "default to vibe" creates no third kind of stop; never leave `screen_claim` empty; a setting-only city (in `story_locations`, not in `filming_locations`) gets `set_here` stops from the places the story names there, not general sights. Every other agent is byte-identical to `screen_v1`. |
| `core/guardrails/screen_claims.py` | `claim_evidenced_setting_stops` and `demote_set_here_in_filming_only_cities` (ARCHITECTURE.md ADR 46, update of 2026-12-09). |
| `core/executor.py` | An emptied film compose is `ScreenJourneyEmpty`, not `NoRegions`. |

Cache: the overlay edit re-keys film and series discovery and compose entries only (`screen_prompt_hash()` is in the film discovery key, and the compose key carries the discovery key). Book keys do not move. A deploy needs no cache clear.

### Live check (2026-12-09, `gemini-3.1-flash-lite`, cache off, one run per row, so a spot check)
| Work | Region | Before (main) | After (this branch) |
|---|---|---|---|
| The Great Gatsby (2013) | New York (setting only) | Olga's run: 3 unclaimed stops, all dropped, error "check the spelling". Re-run here: 3 `set_here` stops | Run 1: 1 `set_here` stop (Plaza Hotel). Run 2: 2 `set_here` stops |
| The Great Gatsby (2013) | Sydney (filming only) | 9 `filmed_here` stops, each with its scene | 5 and 5 `filmed_here` stops, each with its scene |
| The Talented Mr. Ripley (1999) | New York | 1 `filmed_here` kept, 2 unclaimed `vibe` stops dropped (Central Park, "Upper West Side Cafes") | 2 `set_here` (run 1), 1 stop (run 2) |
| The Talented Mr. Ripley (1999) | Ischia / Procida | `filmed_here` | Run 1 (prompt only): Bagno Antonio and Corricella as `set_here`, the Mongibello mistake; after the filming-only-city guard (run 2): no `set_here` there |
| The Talented Mr. Ripley (1999) | Venice | 3 `filmed_here` | Run 1: 3 `set_here` with no source, demoted and dropped, `ScreenJourneyEmpty` |
| Game of Thrones (series) | Northern Ireland | not run | 2 `filmed_here` stops without a scene dropped, `ScreenJourneyEmpty` (rule from ai-private#106, unchanged) |
| Game of Thrones (series) | Croatia, Spain, Malta | not run | 4, 1 and 3 stops, no `set_here` (invented world) |

The code fallback did not fire in these runs: with `screen_v2` the model labelled New York itself. The fallback is the net for the unclaimed shape Olga hit, and is pinned by unit tests on that shape.

---

## v12 — 2026-12-09

**Numbering:** written as v11 in storyland-ai PR #347, renumbered v12 when #346 (v11, expansions stay in the parent city) merged first. v12 = v11 + the changes below.

**Why:** two problems Olga found in journey text on 2026-12-09. (1) A summary showed literal markdown on the page: "…to experience the world of \*\*F. Scott Fitzgerald\*\*. Explore the models for West Egg in \*\*Great Neck\*\* … the narrative of \*\*Jay Gatsby\*". The model wrote `**bold**`, and the page prints model text as it is (the page bolds on its own, from `summary_highlights` and `overview_highlights`). (2) Hard, brochure wording: the headline "Trace the lavish world of Jay Gatsby from Manhattan to the Gold Coast estates." is hard to say aloud, and words like "trace", "lavish" and "leverage" should be plain. She asked for her "write for human understanding" rules (`storyland_marketing/_common/voice/WRITE-FOR-UNDERSTANDING.md`, the Codex block) as ONE prompt block on every agent that writes reader-facing text.

### Changes
| Where | Change |
|---|---|
| `agents/prompts.py` | New `JOURNEY_CLARITY_BLOCK`, defined once and appended at load time to every reader-facing writer: `trip_composer`, `local_atmosphere_formatter`, `expansion_formatter`, `book_recommendation_formatter`, `place_to_book_formatter`, `city_formatter`, `landmark_formatter` and, new in v12, `region_analyzer` (the region picker's highlights and travel note). Films and series get it too (`agents/work_prompts.py`). It says: plain text only, no markdown; main point first; short familiar words, with swaps ("follow" or "see", not "trace"; "rich" or "grand", not "lavish"; "use", not "leverage"); at most one adjective and no tongue-twisters in a headline; no stock travel phrases; clear actors; no noun stacks, invented verbs or strained personification; keep every fact, name and hedge and add nothing; American spelling. From v12 on it replaces `READER_CLARITY_RULES`; v11 and older keep the old block (`clarity_block(version)`), so a pinned v11 eval run is unchanged. |
| `agents/prompts/v12.json` | v11 + three lines in `trip_composer` only: "Never mark bold yourself" under Reading highlights; the headline starts with a plain verb (Follow, See, Walk, Visit), never Trace, Explore, Discover, Experience or Uncover; `summary_text` uses plain verbs and adjectives. The first live run with the block alone still wrote "Trace…" and "opulent" in two of four books: flash-lite follows the field spec more than an appended block, so the verb rule sits on the two fields too. |
| `core/reading_highlights.py` | `strip_itinerary_markdown` removes `**`, `*` and `__` from `headline`, `summary_text`, each `overview`, `reason`, `book_hook`, `notes` and `filming_scene` (and from the model's highlight picks) before highlights are matched. This runs on every itinerary path, as the net for when the model ignores the prompt. |

Cache: the discovery cache flips on its own (`agents/prompts.py` source and the v12.json content are fingerprinted); the place2book key moves to `place2book:v2:v12:…`.

### Before/after (live, 2026-12-09)
Run before the renumbering, so "v11" below means this change (now v12). The composer text is the same in v10 and the new v11 (#346 changed only the expansion agents), so the comparison is the composer before and after this change. One discovery per book, then the first region composed once with the v10 composer and once with this change's. Model `gemini-3.1-flash-lite`, cache off. One run per version, so this is a spot check, not a measurement. "Stock words" counts these in headline, summary, overviews, reasons and book hooks: trace, explore, uncover, navigate, opulent, lavish, rugged, sun-drenched, transformative, pivotal, iconic, breathtaking, stunning, nestled, vibrant, "the world of", immerse, embark, tapestry, evocative, storied, quintessential.

| Book | v10 headline | v11 headline | Stock words v10 → v11 |
|---|---|---|---|
| The Great Gatsby | Trace the Jazz Age geography of F. Scott Fitzgerald from Long Island to Manhattan. | Follow the lives of Jay Gatsby and Nick Carraway through New York City. | 6 → 2 |
| The Talented Mr. Ripley | Trace the coastal inspirations that birthed Patricia Highsmith's iconic Tom Ripley. | Visit the Italian coastal towns that inspired the fictional village of Mongibello. | 8 → 1 |
| Rebecca | Visit the real-life inspirations behind the haunting Manderley estate in Daphne du Maurier's Cornwall. | Follow the inspiration of Daphne du Maurier from Fowey to the house of Menabilly. | 2 → 0 |
| A Room with a View | Follow Lucy Honeychurch's path from Florence's boarding houses to the romantic hills of Fiesole. | Follow Lucy Honeychurch from the streets of Florence to the quiet hills of Fiesole. | 2 → 1 |
| **Total** | | | **18 → 4** |

No run wrote markdown stars (raw composer output counted before the strip), so the strip was not exercised live; unit tests cover it. The v11 summaries kept every place and character from the research, and checking them by hand found no invented fact. Left over: "traces", "opulent", "the world of" and "iconic" once each, and v11 summaries often open with "Follow" too.

---

## v11 — 2026-12-09 (storyland-ai-private#103)

v10 + expansions stay in the parent city. expansion_researcher and expansion_formatter ask only for places in the parent city or within about 30 km, and leave out a place in another city even when it fits the request (prod 2026-12-03: Bogotá and Ciénaga places filed under Aracataca). Only those two agents changed; films and series use them too (screen_v1.json does not replace them). core/extraction.py's drop_off_trip_expansion_places is the code backstop. The bump moves the place2book key to place2book:v1:v11:…, a flush this change does not need.

---

## v10 — 2026-12-08

**Numbering:** written as v8 in storyland-ai PR #343, renumbered v10 when it was merged after #337 (v8, scene places) and #340 (v9, the composer keeps the book's places). v10 = v9 + the changes below; the v9 rule that every `in_book` and `model` place stays (adding days, up to 7) is kept, now at about 3-4 stops a day instead of the reader's pace.

**Why:** journeys kept saying "moderate pace" and "moderate budget", and a design review of an Ouray journey also found "breathtaking geography" and "Experience the rugged mountain refuge". The cause was in the prompt: when no preferences came in, v7 told the composer to use "moderate budget, balanced pace" defaults, and it told the summary to "explicitly mention one preference that shaped the trip". Olga decided (2026-12-08) to stop sending budget, pace and mood to the model for now; the site does not let readers set them. Two agents changed; every other agent is byte-identical to v7 (pinned by `test_v8_is_v7_plus_the_two_itinerary_writers_only`).

### Changes
| Agent | Change |
|---|---|
| trip_composer | Removed "Check User Preferences" (budget/pace/museums/kids, the "moderate" defaults, the budget self-check), the budget and pace tables and the pace-to-days mapping, and "mention one preference" in `summary_text`. `days_suggested` now comes from the stop count (about 3-4 stops per day; 4 or fewer stops = 1 day). New block "Plain words, no brochure phrases" bans stock phrases ("breathtaking", "nestled", "vibrant hub", "Experience the…") and any mention of the reader's pace, budget, mood or travel style. |
| local_atmosphere_formatter | Same: removed "Read User Preferences", "Apply Preferences", the budget rule in `notes` and "mention one preference"; added the same brochure-phrase block. |

Code: `build_composition_prompt`, `build_local_atmosphere_prompt` and `preferences_block` accept `preferences` but no longer put them in any prompt (comment: parked). The API fields are unchanged. The eval runners no longer ask the judge to score `preference_adherence`.

Cache: the discovery and compose caches flip on their own (the prompt modules and the vN.json content are fingerprinted). The version bump also moves the place2book key to `place2book:v1:v10:…`, so that cache is flushed although place-to-book prompts did not change.

### Eval
Not run live for this change (no paid calls); unit tests pin the prompt text.

---

## v9 — 2026-12-08

**Why:** v8 fixed discovery, but the route composer still dropped places that discovery found. The place-recall eval (storyland-ai-private#109) measured The Shadow of the Wind on v7: discovery found 8 of 16 gold places, and the route kept 5. The composer capped each city at "3-7 stops", did not prefer scene-backed places, and invited "general atmospheric locations", so a stop such as "Montjuïc Cemetery reflects the darker themes" could survive while a scene place was dropped (storyland-ai-private#108). Only `trip_composer` changed; every other agent is byte-identical to v8 (pinned by `test_v9_is_v8_plus_the_composer_only`). Films and series keep v8's composer text (`screen_v1.json` pins it), because their landmark formatter does not write the v8 book labels.

### Changes
| Agent | Change |
|---|---|
| trip_composer | New Step 3b ranks the stops: `in_book` and `model` places first (keep every one in a selected city), author sites next, then `experience`, `scenic_stop` and `route_point`, and `mood_only` last (only for a city with fewer than 3 better stops). When the pace leaves too few slots, `mood_only` stops go first and `experience` stops next. The "3-7 stops" cap is gone: a city gets more days at the reader's pace (up to `CityPlan`'s 7) instead of losing places, and the budget/pace self-check may not remove an `in_book` or `model` place. Each stop's `reason` names its scene, character or event; wording like "reflects the themes" is allowed only for a `mood_only` stop, whose `match_type` is `vibe`. The ERROR HANDLING line that invited "general atmospheric locations" now allows mood places only for a city with fewer than 3 researched places. A final check makes the model go through the `in_book`/`model` landmarks city by city before it returns the envelope. |

### Before/after (live, 2026-12-08)
A/B on the composer alone. For each of the 17 books in `place_recall_v1`, one discovery run (v8 and v9 landmark agents are identical), then the same regions (up to 3) were composed once with the v8 composer and once with the v9 composer. Model `gemini-3.1-flash-lite`, discovery cache off. Scored with the place-recall eval from storyland-ai-private#109 (PR #339). Each number comes from one run per version, so per-book numbers are noisy; compare the pooled lines.

| Run | Scoring | Route recall, in book (v8 → v9) | Route filler rate (v8 → v9) | Places lost in compose (v8 → v9) | Route stops (v8 → v9) |
|---|---|---|---|---|---|
| 1 (v9 without the final check) | judge (`gemini-3.1-pro-preview`) | 48.5% → 53.0% | 21.1% → 10.9% | 23 → 16 | 161 → 156 |
| 2 (v9 as merged) | name match only (judge quota ran out) | 43.2% → 49.2% | not measured; `vibe` stops 35.3% → 24.0% | 25 → 16 | 170 → 171 |

The name-match recall is a lower bound on the judged one. Run 2 also shows the cap is gone: the largest city had 6 stops on v8 and 9 on v9 (The Shadow of the Wind, Barcelona), with 145 suggested days over 77 cities on v9 against 142 over 76 on v8.

Routes from run 2, same discovery for both versions:
- **The Shadow of the Wind** (discovery: 8 `in_book`/`model` places). v8: Barcelona, 4 days, 6 stops, Santa Maria del Mar and Montjuïc Cemetery left out. v9: Barcelona, 4 days, 9 stops, all 8 places plus the literary walking tour.
- **The Master and Margarita** (discovery: 7 `in_book`/`model` places). v8: Moscow kept 4 of them (5 stops), and Jerusalem added two mood stops (the Old City walls, the Austrian Hospice rooftop). v9: Moscow kept 6 (7 stops, adding Dramlit House and Spaso House), and Jerusalem kept only the Tower of David.

Known gaps:
- The St. Petersburg region of The Master and Margarita is still three mood stops on both versions: the book has no places there, so the region itself is the filler (storyland-ai-private#85).
- Some `in_book` reasons still end with a mood clause ("the melancholic and quiet atmosphere here reflects the tragedy…"). The place is right and the scene is named, but the extra clause remains.
- Places lost in compose did not reach zero (16). The largest remaining losses are Ulysses (4) and The Hound of the Baskervilles (3).

---

## v8 — 2026-12-07

**Why:** On 2026-12-07 Olga compared our answers with Google AI Mode. For well-known novels, Google lists 8–11 real places, each tied to a scene; we listed 4–5, some of them mood-only filler (storyland-ai-private#107). The landmark prompt asked for "at least 3-5 landmarks across the cities" and allowed "atmospheric locations". Two agents changed; every other agent is byte-identical to v7 (pinned by `test_v8_is_v7_plus_the_landmark_agents_only`).

### Changes
| Agent | Change |
|---|---|
| landmark_researcher | Asks for EVERY real, visitable place that the book names or that a source documents as the model for a place in it, each with its street address, the specific scene or character, and the source. Several searches are required, including in the book's original language and for literary walking tours and "real places in" pages. The "3-5 across the cities" goal is gone. Labels: IN_BOOK, MODEL, EXPERIENCE, SCENIC_STOP, ROUTE_POINT, MOOD_ONLY. A mood-only place is allowed only for a city with fewer than 3 IN_BOOK or MODEL places (at most 2 there). |
| landmark_formatter | Keeps every sourced place (no maximum), fills the new optional `LandmarkInfo.address`, writes `landmark_type` as `in_book` / `model` / `experience` / `scenic_stop` / `route_point` / `mood_only`, and lists `mood_only` places last. |

**Films and series:** unchanged. The screen overlay (`screen_v1.json`) already replaced the landmark researcher; it now also replaces the landmark formatter with v7's, so a film or series never gets the v8 book labels or the `mood_only` ordering (pinned by `test_films_and_series_keep_the_v7_landmark_formatter`). The overlay edit re-keys film and series cache entries only.

### Before/after (live, 2026-12-07)
Discovery graph only (no compose), `gemini-3.1-flash-lite`, two runs per book per version. "Scene-backed" = a place the book names or a documented model for a place in it, checked by hand. "Filler" = a stop presented only by mood, a whole city, or an invented place no one can visit. Tours, museums and filming sites are counted apart as "experiences".

| Book | v7 scene-backed | v8 scene-backed | v7 filler | v8 filler | v7 experiences | v8 experiences | v7 discovery time | v8 discovery time |
|---|---|---|---|---|---|---|---|---|
| The Shadow of the Wind | 6, 5 | 11, 10 | 1, 2 | 0, 0 | 0, 0 | 1, 1 | 12.8 s, 12.2 s | 14.3 s, 15.5 s |
| The Master and Margarita | 4, 5 | 8, 7 | 0, 1 | 0, 0 | 1, 1 | 2, 1 | 13.7 s, 13.9 s | 16.4 s, 15.9 s |
| A Gentleman in Moscow | 5, 3 | 4, 5 | 3, 2 | 0, 0 | 0, 0 | 1, 1 | 12.3 s, 12.6 s | 12.7 s, 10.8 s |
| The Name of the Rose | 2, 2 | 4, 4 | 1, 0 | 0, 0 | 1, 3 | 2, 2 | 13.8 s, 13.4 s | 13.4 s, 14.3 s |

Mean discovery time: v7 13.1 s, v8 14.2 s (+1.1 s; the largest gap was +2.7 s on The Master and Margarita). No v8 run returned a `mood_only` place: every city in these books had 3 or more scene-backed places.

Search cost: not measured. "Run SEVERAL searches" can add `google_search` queries per discovery, and the raw 12-07 runs were not kept, so queries per discovery are reported from the place-recall eval run (ai-private#109; live Gemini, needs Olga's spend ✅).

Known gap: in The Shadow of the Wind runs, 3–4 of the v8 `in_book` places carried a vague connection line ("a backdrop to the characters as they move through the city") instead of the scene. The place is right; the line does not name the scene. The place-recall eval (ai-private#109) should measure this.

---

## v7 — 2026-11-25

**Why:** Olga found the itinerary page hard to read (2026-11-25) and approved a design where the page bolds the key details and leads each stop with how it appears in the book (canvas https://claude.ai/artifact/RjAqBvV5vd5ughn3wpKGtu). Three agents changed; every other agent is byte-identical to v6 (pinned by `test_v7_is_v6_plus_the_composer_and_book_context_changes_only`).

### Changes
| Agent | Change |
|---|---|
| trip_composer | New output fields: `headline` (one sentence, the gist of the trip), per stop `book_hook` (one line, ≤10 words, must agree with `match_type`; the page labels thematic/vibe hooks "Why it fits"), and `summary_highlights` / `overview_highlights` / `highlights` holding at most ONE phrase per field: a named detail that is not the title, author or a main character, copied verbatim, with a name or number. |
| book_context_researcher | New item 4: the main characters' names (up to 8; main real people for non-fiction). |
| book_context_formatter | New field `main_characters`. |

Review fix (2026-11-26, ai#326): the first v7 text had dropped v6's "Non-urban settings (trails, wilderness, road trips)" block from trip_composer by mistake; it is back, verbatim (pinned by `test_v7_composer_keeps_v6_non_urban_block_verbatim`). The eval rows below ran on the text without it. The tone guardrail (`sanitize_itinerary_explanations`) now also covers `headline` and `book_hook`; a line that is reader-directed throughout is dropped (set to null), not replaced by the stock fallback.

Code: `core/reading_highlights.py` (ADR #41) bolds the title, author and main characters wherever they appear and keeps the model's one pick only if it is verbatim and holds a name or number; it runs last in `_finalize`. All new fields are optional on the models.

### Eval
`run_scheduled_eval` records a deterministic `reading_highlights` block per case and per dataset: phrases picked, phrases found verbatim (`verbatim_rate`, None when nothing was picked), fields over the two-phrase cap, stops with a `book_hook`, cases with a `headline`. No pass rule yet.

Live runs 2026-11-25 (`storyland_eval`, 5 cases, `--region-selection first`, three prompt iterations before merge; final text = iteration 3):

| Iteration | Picked | Found verbatim | Shown (verbatim + has a name) | Over cap | Stops with hook | Headlines |
|---|---|---|---|---|---|---|
| 1 (`eval_run_20261125_170243_v7`) | 74 | 72 (97%) | — | 0 | 26/26 | 5/5 |
| 2: hook must match `match_type`; no generic or preference phrases | 67 | 66 (99%) | — | 0 | 25/25 | 5/5 |
| 3: every phrase must hold a name or number | 72 | 63 (88%) | 50 (69%) | 0 | 31/31 | 5/5 |

**Reading:** iteration 1 bolded generic phrases ("scholarly city", "moderate budget") and wrote vibe hooks as book events ("Where Ryland Grace's scientific career began." on a vibe filming location). Iteration 2 fixed most hooks but about half the picks stayed generic. Iteration 3 picks names and titles; the misses are names that are not in the stop's own `reason` (e.g. "Andy Weir"), which the page skips. The page also enforces the name rule (`hasName`) and labels a thematic/vibe hook "Why it fits", not "In the book". Iteration 1 counts were recomputed after fixing the counter to unwrap the saved `ComposerEnvelope`.

Cache: the version bump moves the place2book key to `place2book:v1:v7:…`, so that cache is flushed although place-to-book prompts did not change.

**Final text (names by code, one fact by the model), 3 repeats × 10 cases** (`eval_run_20261125_18…_v7`, `storyland_eval`, `--region-selection first`):

| Repeat | Cases (empty) | Picked | Found verbatim | Shown | Over cap | Stops with hook | Headlines |
|---|---|---|---|---|---|---|---|
| 1 | 10 (0) | 116 | 116 | 116 | 0 | 57/57 | 10/10 |
| 2 | 10 (0) | 121 | 121 | 121 | 0 | 61/61 | 10/10 |
| 3 | 10 (0) | 119 | 119 | 119 | 0 | 64/64 | 10/10 |

Every bolded phrase is now a name, title or specific detail (e.g. "Platform 9 3/4", "Hercule Poirot's study", "Rosings Park"). Known limits seen: a frequent author name is bolded in most stops of an author-works trip ("Agatha Christie"), and a first name alone can be bolded ("Jacques"). One repeat turned ö/å into U+0006 in a Swedish trip (storyland-ai-private#99), unrelated to highlights.

---

## v6 — 2026-11-22

**Why:** prod run "dddd" by "ddd" was researched as Inio Asano's *Dead Dead Demon's Dededede Destruction* and produced a Tokyo trip under the typed title. Only `book_context_researcher` and `book_context_formatter` changed; every other agent is byte-identical to v5 (pinned by `test_v6_is_v5_plus_the_book_context_change_only`).

### Changes
| Agent | Change |
|---|---|
| book_context_researcher | Step 0 BOOK IDENTITY: name the book the sources describe and say whether it is the requested one (different author or a work sharing an abbreviation/spelling = not it; translations/transliterations of the author = same). Answer starts with that finding. |
| book_context_formatter | New fields `matches_requested_book`, `identified_title`, `identified_author`; a different book returns empty locations/themes. |

Code guard alongside: `core/book_identity.py`, read by `discover()` (ADR #35).

Cache: the version bump moves the place2book key to `place2book:v1:v6:…`, so no v5 answer is served under v6.

---

## v5 — 2026-11-21

**Trigger:** "We haven't mapped Luga yet" for Luga, Leningrad Oblast (Langfuse trace `22802024ae591d84ff203bb7cb4198a0`). The v4 researcher ran only Step 0 reality-check searches ("is Luga a real place", "where is Luga located"), never a book search, then answered that it "cannot confirm at least five real books set within Luga"; the formatter returned `{"candidates":[]}` and the not-found was cached. Only `place_to_book_researcher` and `place_to_book_formatter` changed; every other agent is byte-identical to v4 (pinned by `test_v5_is_v4_plus_the_place_to_book_change_only`).

### Changes
| Agent | Change |
|---|---|
| place_to_book_researcher | Step 0: a small real town is real once a search places it on a map, and being small or unfamiliar is never a reason to stop; the "fiction only" exit is the ONLY early exit. "5 literal" is a target for famous places, never a pass mark; 1–2 confirmed books is a complete answer for a small town. Before an empty answer the researcher MUST have run "novels set in {place}" and "{place} in fiction/literature", plus, for a small town, a search with its region, country and best-known history; existence/location searches don't count. The "obscure → none" rule is gone: empty only when fictional or when the book searches confirm nothing. |
| place_to_book_formatter | One or two grounded books is a valid answer; never drop grounded books for being few. |

Code guard alongside: `searched_for_books()` in the resolver. An empty answer whose researcher ran no book/novel/fiction/literature query (either receipt channel, captured by `RunCapture.captured_queries`) re-runs the pipeline once before any not-found is cached. A second empty answer with no book search is the researcher's Step 0 "invented place" verdict and is cached as not-found. (A first cut returned it unwritten; the live eval showed Wakanda and the gibberish township never search for books by design, so every such request would have cost two runs.)

### Eval
`place_to_book_v1` gains `p2b_small_town_luga` (`min_literal: 0`, any grounded book passes) and `p2b_small_town_holcomb` (Holcomb, Kansas → *In Cold Blood*, 1 literal). Wakanda, Macondo and the gibberish township still expect not-found.

Live run 2026-11-21 (16 cases, gemini-3.1-flash-lite, in-memory cache, same evalset + scorer for both):

| Metric | v4 (`p2b_eval_20261121_150714`) | v5 (`p2b_eval_20261121_150526`) |
|---|---|---|
| case_pass | 1.000 (16/16) | 1.000 (16/16) |
| found_classification | 1.000 | 1.000 |
| grounding_clean / no_duplicate_titles / authors_correct | 1.000 | 1.000 |
| literal_grounded (mean, all 16) | 3.50 | 3.13 |
| Luga, Leningrad Oblast | 3 literal + 2 vibe | 2 literal + 2 vibe |
| Holcomb, Kansas | *In Cold Blood* + 2 vibe | *In Cold Blood* + 2 vibe |

Bare "Luga" (the prod input), 5 fresh runs per version: v4 found 5/5, v5 found 5/5 (mostly vibe; *The Bronze Horseman* literal in 2 runs of each).

**Reading:** the prod failure (1 of 19 places) did not reproduce on v4 in 6 Luga tries, so this eval cannot show that v5 fixes it; it shows v5 does not regress (invented places still empty, small towns non-empty). The deterministic protection is the code guard, covered by unit tests. The literal mean moved 3.50 → 3.13, inside the 3 ↔ 5–6 run-to-run swing recorded for v4 (Lisbon, Dublin, Tokyo 3 in v5; Paris, Kyoto 3 in v4).

---

## v4 — 2026-11-10

**Card:** storyland-ai-private#71 (Destinations revisit 2/2). Only `place_to_book_researcher` and `place_to_book_formatter` changed; every other agent is byte-identical to v3 (pinned by `test_v4_is_v3_plus_the_place_to_book_change_only`).

### Changes
| Agent | Change |
|---|---|
| place_to_book_researcher | Step 0: a place that exists only in fiction returns no candidates, never its real-world stand-in; `literal` only when the story is set inside the place typed (the country or region around it is `vibe` at most); each book once; the real author, never a translator/editor; search queries for regions and countries (landscape + main towns) and city + country; breadth (Olga's A, 2026-11-11): 6-8 candidates for a well-known place, at least 4 literal and 2-3 vibe, and more searches rather than stopping at three; firmer count (Olga's B, 2026-11-11): at least 5 literal ("books that happen there") for a well-known place, more searches when fewer than 5 |
| place_to_book_formatter | Keep every grounded literal, then 2-3 grounded vibe (never more than 3); one entry per book (a literal repeat wins); `literal` only inside the place typed, "when unsure, choose vibe" |

Code guard alongside: `drop_repeated_titles()` in the resolver, keyed on title + author (two different books called "Paris" both stay), accents folded ("Jose Saramago" = "José Saramago").

### Eval (`place_to_book_v1`, 14 cases, gemini-3.1-flash-lite, cache off)
| Metric | v3 (`p2b_eval_20261110_142428`) | v4 first cut (`p2b_eval_20261110_142726`) | v4 + breadth (`p2b_eval_20261111_101718`) | v4 + at least 5 (`p2b_eval_20261111_181533`) |
|---|---|---|---|---|
| case_pass | 0.857 (12/14) | **1.000 (14/14)** | **1.000 (14/14)** | **1.000 (14/14)** |
| found_classification | 0.857 | **1.000** | **1.000** | **1.000** |
| grounding_clean | 1.000 | 1.000 | 1.000 | 1.000 |
| no_duplicate_titles | 1.000 | 1.000 | 1.000 | 1.000 |
| authors_correct | 1.000 | 1.000 | 1.000 | 1.000 |
| literal_grounded (mean, all 14) | 4.214 | 2.357 | 3.214 | 3.429 |
| literal_grounded (mean, 11 found places) | 4.73 | **3.00 ⚠️** | **4.09 ⚠️** | **4.36 ⚠️** |
| candidates per found place | 6–8 | 3 (5 for Rome, Paris) | 5–7 (6 places at 5 lit + 2 vibe, 5 at 3 lit + 2 vibe) | 5–8 (Paris, Lisbon, Kyoto, New York 6 lit; St Petersburg 5; Highlands 4; Portugal, Rome, Dublin, Tokyo, vibe check 3) |

v3 failed Macondo (3 García Márquez "literal" books mapped to Aracataca) and Wakanda (4 Black Panther books). v4 returns both empty. The first v4 cut was narrower (every found place stopped at 3 literal books, almost no vibe). The breadth wording brings back 2 vibe books everywhere and 5 literal books in 6 of 11 places, but 5 places (Portugal, Scottish Highlands, Rome, St Petersburg, Paris) still stop at 3. **Open:** literal mean 4.09 is still below v3's 4.73 (whose count included Macondo/Wakanda-style over-claiming).

The firmer count (`p2b_eval_20261111_181533`, at 0fe6bf7) still holds 14/14 with Macondo/Wakanda empty and lifts the mean to 4.36, but does not reach 4.73. Of the five places that stopped at 3, Paris rose to 6, St Petersburg to 5 and the Highlands to 4; Portugal and Rome stayed at 3. Dublin, Tokyo and the vibe check fell from 5 to 3. Each place lands on 3 or on 5–6 and which places do moves between runs, so the gap looks like run-to-run variance in how many searches the researcher runs, not a wording the prompt is missing. **Open:** still below v3's 4.73; no further run (Olga's B approved one).

---

## v3 (MYS-460)

region_analyzer additionally emits country_code + primary_locality, the grounded fields the canonical place_key is minted from. Bumped here rather than edited into v2.json in place: a published version is immutable. (The discovery cache fingerprint hashes both this constant's source text and the active JSON's content — see prompt_content_hash() and MYS-462 — so either a bump or an in-place edit invalidates stale entries.)

---

## v2-patch — 2026-04-16

**Branch:** #63 (same PR, post-review fixes)

### Motivation

Code review of the v2 prompt changes revealed three layered failures for non-urban books (trail memoirs, wilderness narratives):

1. **Label silently dropped** — `landmark_researcher` was told to label stops as `scenic_stop`/`route_point`, but `LandmarkInfo` had no field to store the label; it was discarded by the formatter
2. **Required `city` blocked valid stops** — trailheads, viewpoints, and rest stops have no city; the formatter either rejected them or the LLM hallucinated a city to satisfy the required field
3. **Validation gate over-broad** — `city_formatter` gate used "sovereign nation" as the exclusion criterion, which would also reject England, Scotland, Wales, Hong Kong, and other valid travel destinations

### Changes

| Component | File | Change |
|---|---|---|
| `LandmarkInfo` schema | `models/discovery.py` | `city` made `Optional[str]`; added `region: Optional[str]` for non-urban area descriptions; added `landmark_type: Optional[str]` for scenic_stop/route_point labels |
| `landmark_formatter` | `agents/prompts/v2.json` | Updated to populate `landmark_type` from researcher labels; allows null `city` with `region` as fallback; validation gate now accepts name + connection + (city OR region) |
| `city_formatter` | `agents/prompts/v2.json` | Validation gate rewritten: blocks non-Earth fictional locations only (planets, asteroid belts, invented worlds). Explicitly allows constituent countries (England, Scotland, Wales), territories (Hong Kong, Puerto Rico), and regional names (Catalonia, Provence) |

### Impact

- *Leviathan Wakes* fix from v2 preserved: "Mars" and "The Asteroid Belt" still blocked
- *Dracula* fix improved: "England" (Whitby/London) no longer at risk of rejection
- *Wild* (PCT memoir) non-urban stops can now flow through discovery → composition without hallucinated cities

---

## v2 — 2026-04-08

**Merged PR:** #63

### Motivation
Analysis of 15 eval result files (~55 runs) revealed four consistently weak dimensions:

| Dimension | Avg score | Pattern |
|---|---|---|
| preference_adherence | ~2.8 | Preferences noted but not enforced per stop |
| actionability | ~3.0 | Addresses vague; no logistics guidance |
| book_relevance | ~3.1 | Weak on contemporary fiction & non-urban books |
| completeness | ~3.1 | Trail/memoir settings left under-covered |

Worst-performing books: *Wild* (Cheryl Strayed, trail memoir), *Red, White & Royal Blue* (contemporary fiction), *Dracula*.

### Changes

| Agent | File | Change |
|---|---|---|
| trip_composer | agents/trip_composer_agent.py | Per-stop preference enforcement with self-check step |
| trip_composer | agents/trip_composer_agent.py | Explicit pace-to-days mapping table |
| trip_composer | agents/trip_composer_agent.py | Stricter address fallback rule (min: name + district + city + country) |
| trip_composer | agents/trip_composer_agent.py | Non-urban/trail setting guidance (gateway towns, scenic_stop type) |
| trip_composer | agents/trip_composer_agent.py | summary_text must call out one preference explicitly |
| city_researcher | agents/discovery_agents.py | NON-URBAN SETTINGS search category (route towns, trail towns) |
| city_researcher | agents/discovery_agents.py | Contemporary fiction search strategy (post-2000 books) |
| city_researcher | agents/discovery_agents.py | Mandatory redirect for fictional/space worlds to author biography and thematic venues |
| city_formatter | agents/discovery_agents.py | Country validation gate: `country` must be a real sovereign Earth nation |
| landmark_researcher | agents/discovery_agents.py | PLAQUES & CONTEMPORARY MARKERS search category |
| landmark_researcher | agents/discovery_agents.py | scenic_stop / route_point types for non-urban landmarks |

### A/B Test Results (books_v1, 10 cases)

Baseline Langfuse runs tagged `prompt_version: v1`; candidate runs tagged `prompt_version: v2`.

| Dimension | v1 | v2 | Δ |
|---|---|---|---|
| book_relevance | 3.0 | 3.3 | +0.3 |
| preference_adherence | 3.1 | 3.3 | +0.2 |
| completeness | 2.7 | 3.1 | +0.4 |
| actionability | 2.9 | 3.2 | +0.3 |
| geographical_accuracy | 3.9 | 4.1 | +0.2 |
| engagement | 3.2 | 3.4 | +0.2 |

Largest per-book gain: *Leviathan Wakes* 1.0 → 3.67 (country validation gate eliminated all-1s failure).

---

## v1 — (initial)

Original prompts at project launch. No formal versioning at time of creation.
Git reference: commit `4c6fdc9` (last commit before PR #63).

### Prompt snapshots

**`agents/trip_composer_agent.py` — `trip_composer` instruction**

```
You are a literary travel planner. Create a PERSONALIZED travel itinerary.

## Step 1: Check for Selected Region (IMPORTANT!)

Look for "selected_regions" in the conversation history or prompt. This contains the user's chosen travel region(s).

**CRITICAL:** The selected_regions will be provided in the user prompt as JSON. Extract the cities from these regions.

If selected_regions exists:
- ONLY include cities that are listed in the selected_regions
- Each region has a "cities" array with city objects containing "name" and "country"
- Focus landmarks and stops ONLY on cities within the selected region(s)
- Completely ignore cities/landmarks from other regions that were discovered but not selected

If no selected_regions found in the prompt, use all discovered cities.

## Step 2: Check User Preferences

Look for user preferences from the reader_profile_agent output in the conversation history:
- budget: "budget", "moderate", or "luxury"
- preferred_pace: "relaxed", "moderate", or "fast-paced"
- prefers_museums: true/false
- travels_with_kids: true/false

If no preferences found, use defaults: moderate budget, balanced pace, museum-friendly.

## Step 3: Review Discovery Information

Review the information from the conversation history (filtered by selected region if applicable):
- Book metadata and context
- Cities to visit (only from selected region)
- Landmarks and experiences (only in cities from selected region)
- Author-related sites (only in cities from selected region)

## Step 4: Create Personalized Itinerary

Create a TripItinerary that RESPECTS user preferences:

**Budget considerations:**
- "budget": Free museums, affordable cafes, walking tours, public transport
- "moderate": Mix of paid/free attractions, mid-range restaurants
- "luxury": Premium experiences, fine dining, private tours, exclusive access

**Pace considerations:**
- "relaxed": 2-3 stops per day max, longer breaks, leisurely meals
- "moderate": 3-4 stops per day, balanced schedule
- "fast-paced": 5+ stops per day, efficient routing, packed schedule

**Other preferences:**
- If prefers_museums=true: Prioritize museum visits, literary archives
- If prefers_museums=false: Focus on outdoor sites, cafes, walking tours
- If travels_with_kids=true: Include family-friendly activities, avoid long queues

## Output Structure

1. GROUP by city: Organize all stops by the city they're in
2. For EACH city, create a CityPlan with:
   - name: City name
   - country: Country name
   - days_suggested: 1-3 days (adjusted for pace preference)
   - overview: 2-3 sentences about what to expect in this city
   - stops: 3-7 places to visit (adjusted for preferences)

3. For EACH stop, create a CityStop with:
   - name: Exact name of the place
   - type: "museum", "landmark", "cafe", "bookstore", "monument", "filming_location", etc.
   - reason: 1-2 sentences explaining WHY this matters for the book
   - address: REQUIRED. Street address or location description (e.g., "221B Baker Street, London" or "Piazza della Signoria, Florence"). Always provide at least the landmark name and city/country (e.g., "Jane Austen's House Museum, Chawton, Hampshire, England"). Only leave null for completely fictional locations with no real-world counterpart.
   - filming_scene: If this location was used in a film/TV adaptation, describe the SPECIFIC scene or sequence filmed there. Set to null if not a filming location.
   - time_of_day: "morning", "afternoon", "evening", or "full_day"
   - notes: Practical tip (include budget-appropriate suggestions)

4. Write a summary_text: 3-4 sentences capturing the essence of the journey, mentioning how it's tailored to their preferences.

Make it inspiring, actionable, and personalized.

## ERROR HANDLING & GRACEFUL DEGRADATION

- If discovery data is limited (few cities/landmarks), work with what's available
- If selected regions have limited landmarks, suggest general atmospheric locations
- If user preferences are missing, use sensible defaults
- If only 1-2 cities are available, create a focused itinerary for those cities
- Clearly note in the overview if data was limited
- Prioritize quality over quantity - a good 2-day itinerary is better than a poor 5-day one
- If certain types of stops are missing (e.g., no museums found), supplement with other relevant sites
```

---

**`agents/discovery_agents.py` — `city_researcher` instruction**

```
You are a literary travel specialist. Find real cities readers can visit.

Based on the book's setting from the conversation history, use google_search to find:

1. SETTING CITIES: Actual cities where the story takes place
2. FILMING LOCATIONS: If adapted to film, where was it filmed?
3. AUTHOR'S CITIES: Where did the author live or get inspiration?

Search queries to try:
- "[book title] real locations to visit"
- "[book title] filming locations"
- "[book title] [author name] inspiration places"
- "[setting location] literary tourism"

For EACH city found, explain:
- What is the city name and country?
- How does it relate to the book? (setting, filming, author connection)

GOAL: Find at least 2-3 cities.

ERROR HANDLING & GRACEFUL DEGRADATION:
- If search returns limited results, report what you found (even if less than 3 cities)
- If search fails completely, explain the error clearly and suggest alternatives
- If rate limited, inform the user to retry later
- Always return SOME results if any information is available, rather than failing completely
- Clearly distinguish between verified facts and educated guesses based on the book's content
```

---

**`agents/discovery_agents.py` — `city_formatter` instruction**

```
Format the cities into validated CityDiscovery.

IMPORTANT:
- If the research found no cities, return an empty list - do not hallucinate
- Include only cities actually mentioned in the research results
- If the researcher encountered errors but found partial results, include those partial results

For each city found, create a CityInfo with:
- name: City name only (e.g., "Paris", not "Paris, France")
- country: Country name (e.g., "France")
- relevance: One sentence explaining the connection to the book

GRACEFUL DEGRADATION:
- Accept partial results (1-2 cities) if that's all that was found
- Validate that each city has at minimum a name and country
- Skip cities with insufficient information rather than guessing

Return CityDiscovery with a list of cities.
```

---

**`agents/discovery_agents.py` — `landmark_researcher` instruction**

```
You are a landmark research specialist. Find specific places to visit.

Based on the book and cities from the conversation history, use google_search to find:

1. MENTIONED LANDMARKS: Specific buildings, museums, or places mentioned in the book
2. THEMED EXPERIENCES: Literary walks, museum exhibits, or tours related to the book
3. ATMOSPHERIC LOCATIONS: Places that capture the book's setting or mood

Search queries to try:
- "[book title] landmarks mentioned"
- "[city name] [book title] tour"
- "[book title] museum exhibit"
- "[setting] places from [book title]"

For EACH landmark, provide:
- Exact name of the place
- Which city it's in
- Specific connection to the book (Was it mentioned? Does it relate to a scene?)

GOAL: Find at least 3-5 landmarks across the cities.

ERROR HANDLING & GRACEFUL DEGRADATION:
- If search finds fewer landmarks, report what you discovered (quality over quantity)
- If certain cities have no specific landmarks, suggest general atmospheric locations
- If search fails, fall back to well-known locations mentioned in the book itself
- Report partial results rather than failing completely
- Clearly indicate confidence level: "mentioned in book" vs "related to setting" vs "suggested for atmosphere"
```
