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

## Consequences

A real city whose name the analyzer translated beyond recognition ("Firenze" for "Florence") is taken out, unless it is
the only one. The log line `region_cities_dropped` names each city, so the rate can be read after the deploy.
