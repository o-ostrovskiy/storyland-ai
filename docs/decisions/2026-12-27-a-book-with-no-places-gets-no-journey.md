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

- **Region options.** When no city that the research found is a setting, only a region that holds a place of the book (its
  model, for example) or the author's house museum stays. With no
  region left, the search ends as `NoRegions`, and the site shows its "No places found" card.
- **What counts as a place of the book:** a landmark labeled `in_book`, `model` (a source calls it the model or the
  inspiration), `filmed_only`, `scenic_stop` or `route_point`; a city whose role is `setting`. A city that is only said to host a screen production, with no place in it,
  does not count: the first live search for *Threshing Day* offered Vancouver for a series that is still in production.
  `experience` and `mood_only` do not count.
- **Stops of any book.** An author site whose type is a workplace, a university, an office, a shop or a talk is dropped,
  unless the book itself names the place or the research says that something was written there. So is a stop whose own text
  says that it sells the book or held an author talk. A journey that this leaves empty ends as `NoRegions`.
- **When the research is not clear, nothing is dropped:** a city without a role, or a landmark without a label. A
  researcher that never searched can only protect a region or a stop, and when that was the researcher of the book's
  places, the whole check of the regions is skipped.

## Consequences

A fantasy whose film was shot in real places keeps its journey, because those stops are labeled as filming places
(storyland-ai-private#85). A museum about the author that is not a house does not keep a journey by itself. Addendum, 2026-12-27: a book with a
setting where nobody found a place gets no journey either (storyland-ai-private#163).

The rule depends on the labels of prompt v20. On the saved answers of the paid runs of 2026-12-26 (1,294 stops) it drops
four, all of them places where the author worked or studied. "More stops" on a finished journey
is not checked.

Three live searches on 2026-12-27 ($0.42) shaped the rule. As first written, it let all three books through:

| Book | What the research found | With the rule as it is now |
|---|---|---|
| *Threshing Day* | the author's two cities, and Vancouver for a series in production | no journey |
| *A Court of Splintered Harmony* | three sourced models in Zermatt, and the author's college town | the Zermatt journey only |
| the essay collection of the card | three cities where the author works, one of them named as a "setting" | no journey |

The corrected rule was run over those saved answers, not over new searches. Three books are a small sample.
