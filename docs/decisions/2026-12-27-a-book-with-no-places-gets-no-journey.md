# A book with no places of its own gets no journey

Date: 2026-12-27. Card: storyland-ai-private#119.

## Context

A fantasy novel or a collection of essays may name no place that a reader can visit. The research then found only the
author's life, and the journey was built from it: one stop called "Birthplace" for *Threshing Day*, and the offices of an
essay collection's editor. Journeys of other books held a shop that sells the book and places of author talks.

Olga decided on 2026-12-26: tell the reader plainly that the book has no such places. A journey is still built for a place
that a reliable source calls the book's inspiration, and for the author's house museum. The author's workplaces, shops that
sell the book and places of author talks are never stops.

## Decision

`core/guardrails/own_places.py`, in code and without a new prompt:

- **Region options.** When every city that the research found is there for the author alone, no landmark is a place of the
  book, and the book's own locations name none of those cities, only a region with the author's house museum stays. With no
  region left, the search ends as `NoRegions`, and the site shows its "No places found" card.
- **What counts as a place of the book:** a landmark labeled `in_book`, `model` (a source calls it the model or the
  inspiration), `filmed_only`, `scenic_stop` or `route_point`; a city whose role is `setting` or `filmed_only`.
  `experience` and `mood_only` do not count.
- **Stops of any book.** An author site whose type is a workplace, a university, an office, a shop or a talk is dropped,
  unless the book itself names the place or the research says that something was written there. So is a stop whose own text
  says that it sells the book or held an author talk. A journey that this leaves empty ends as `NoRegions`.
- **When the research is not clear, nothing is dropped:** a city without a role, a landmark without a label, or a
  researcher that never searched.

## Consequences

A fantasy whose film was shot in real places keeps its journey, because those stops are labeled as filming places
(storyland-ai-private#85). A museum about the author that is not a house does not keep a journey by itself.

The rule depends on the labels of prompt v20. On the saved answers of the paid runs of 2026-12-26 (1,294 stops) it drops
four, all of them places where the author worked or studied. Those runs hold no book without places, so how often the
researchers label such a book as this rule expects is known only after a live search. "More stops" on a finished journey
is not checked.
