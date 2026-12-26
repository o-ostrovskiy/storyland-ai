# The region options are checked against the discovery before a reader sees them

Date: 2026-12-25. Cards: storyland-ai-private#47, #171.

## Context

The region analyzer groups the discovered cities into regions with its own knowledge of the world. The grounding
check protects a journey's stops, but nothing checked the regions, which are what a reader chooses from. A city that
no researcher named could be offered, saved, and replayed to every later reader.

## Decision

1. **A region keeps only the cities that the discovery named** (`core/guardrails/region_cities.py`): in the city list,
   a landmark, an author site or the book's context. Names are compared as whole words, without case and accents, and a
   longer or shorter form of a name counts.
2. **A city goes only when the check is sure, and a region is never dropped.** A city that no output names can be a found
   one under another name (Firenze for Florence, Kyiv for Kiev), and we hold no list of such pairs. So it is taken out
   only when every found city of its country already has its place in a region, and only when another city of its region
   stays. The town next to a place outside any town stays too. Each city kept without a match is logged
   (`region_city_unmatched_kept`, `region_gateway_city_kept`).
3. **The check runs on a fresh discovery and on every saved one**, in `WorkflowExecutor._guard_regions`. An entry saved
   before the check existed is corrected when it is served.
4. **It can only take away.** It adds no city and marks none as found. A region with nothing to correct is passed on as
   the same object, so the composer is sent the same text as before. A corrected region does change what the composer is
   sent: it gets the shorter list, because it must not compose a city that the reader was not offered.
5. **A fault in the check lets the regions through** and is logged (`region_guard_failed`). It never costs a reader the
   journey.

6. **A region's name must be true of every town in it** (`core/guardrails/region_names.py`, #171). A name that holds a
   state or a province is false when a town in the region is known to be in another one. Where a town is comes from this
   discovery's own research ("Geelong, Victoria") and, for Australia, from a short list of towns in the module. A town
   that neither places is no evidence. A state's name inside the name of a river, a valley or a lake ("Mississippi River
   Valley", "Lake Michigan Shore") claims nothing about the state. A name that holds a First Nations country ("Wiradjuri Country") stays only when a
   text of the research names that people and the town together, for every town: silence is not enough there. Only a listed people's name counts, so
   "Kelly Country" is left alone.
7. **A false name is replaced by the names of the region's own towns**, up to three, with the country: "Hay and Maldon,
   Australia". That claims less and invents nothing. No town moves to another region and none is dropped, because both
   would need a new region's text, or would cost the reader a place. `REGION_NAME_CHECK=false` keeps the model's names.
   `scripts/check_region_names.py` lists the same mismatches over the saved discoveries or a file of journeys.

## Consequences

A region whose only city was invented is still offered, with a log line. `region_cities_dropped` names each city that was
taken out, so both rates can be read after the deploy.

The name check knows Australian towns by a hand-written list, so a small town outside it is caught only when the
research names its state. For the United States and Canada there is no list, only the research. Other countries' names
are not checked.

Both checks read the whole research, so they run in a worker thread, never on the event loop.
