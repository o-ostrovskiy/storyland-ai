# The region options are checked against the discovery before a reader sees them

Date: 2026-12-25. Cards: storyland-ai-private#47, #171.

## Context

The region analyzer groups the discovered cities into regions with its own knowledge of the world. The grounding
check protects a journey's stops, but nothing checked the regions, which are what a reader chooses from. A city that
no researcher named could be offered, saved, and replayed to every later reader.

## Decision

1. **A region keeps only the cities that the discovery named** (`core/guardrails/region_cities.py`): in the city list,
   a landmark, an author site or the book's context. Names are compared as whole words, without case and accents, and a
   longer or shorter form of a name counts. A region left with no city is not offered.
2. **Two cases are kept.** The town next to a place that lies outside any town stays when the region holds such a place,
   and it is logged (`region_gateway_city_kept`). When every city would go, the list stays as it is and a warning is
   logged (`region_cities_all_unfound`): then the names differ in form, or the research is broken.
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
   that neither places is no evidence. A name that holds a First Nations country ("Wiradjuri Country") stays only when a
   text of the research names that people and the town together, for every town: silence is not enough there.
7. **A false name is replaced by the names of the region's own towns**, up to three, with the country: "Hay and Maldon,
   Australia". That claims less and invents nothing. No town moves to another region and none is dropped, because both
   would need a new region's text, or would cost the reader a place. `REGION_NAME_CHECK=false` keeps the model's names.
   `scripts/check_region_names.py` lists the same mismatches over the saved discoveries or a file of journeys.

## Consequences

A real city whose name the analyzer translated beyond recognition ("Firenze" for "Florence") is taken out, unless it is
the only one. The log line `region_cities_dropped` names each city, so the rate can be read after the deploy.

The name check knows Australian towns by a hand-written list, so a small town outside it is caught only when the
research names its state. For the United States and Canada there is no list, only the research. Other countries' names
are not checked.
