# A place that was only filmed is labeled in code, not only in the prompt

Date: 2026-12-26. Card: storyland-ai-private#85 (P2 run, prompt v20).

## Context

A book journey mixed places where a screen adaptation was shot into the book's own places. *The Master and Margarita*
offered St. Petersburg, where only the 2005 series was filmed. Olga decided on 2026-11-17 (the design of
storyland-web#726) that such stops stay and are labeled "Filmed here".

## Decision

The research now says it (`city_role` and `landmark_type`: `filmed_only`), and `core/guardrails/filming_places.py`
enforces it on every book journey, expansion and set of region options, fresh and saved:

- The marker is the stop's `type`, `filming_location`. The site reads that field. `screen_claim` stays empty on a book
  journey, because it marks a film journey.
- A stop is filming-only when the research labels that very place, or when the composer itself typed it so and nothing
  ties it to the book or the author. It loses a `literal` or `historical` claim, its source and its `book_hook`.
- A city that the research knows only from filming may also hold other stops that claim nothing for the book. They lose a
  `literal` or `historical` claim and keep their type. Its overview says that it was filmed; when it does not, the
  research's own sentence follows. The prompt, the guard and the eval share this rule (`claims_the_book`).
- A place of the book or the author that arrives typed `filming_location` gets the type `landmark`, because the site prints
  "Filmed here" by the type alone. `filming_scene` still says what was shot there.
- A region highlight that names such a city and does not say "filmed" gets the research's own sentence about the city.
  A sentence about that city alone is replaced; a sentence that also names another place stays, and the fact follows it.

The check asks for the same place under the same name in the same town before it weakens a stop (London and Manchester
both have a Victoria Station), and takes a looser match when it protects
one. No stop, city or region is removed.

## Consequences

When the research does not label a place, the guard does not know that it was only filmed, and the stop stays as composed.
How often the researchers use the label is known only after a live run. The place recall eval blocks a release when one of
its two filming-only cities is shown as a place of the story.

**Addendum, 2026-12-26 (storyland-ai-private#170): the stop's own text can say it too.** A journey through *The Stand*
offered Liberty Park in Salt Lake City. The research knew the city as a filming city and did not have the park, so no
label could mark it, and the park stayed an ordinary stop. Now a stop is also filming-only when every sentence of its
`reason` says that the place was used to shoot a film or series, none says anything about the book, the author or a
museum, and no research ties the place to the book. A researched place with no label, whose line does not speak of
filming, counts as unclear and stays as composed. On 51 real compositions (336 stops, December 2026) the rule typed five
stops, all of them described only as filming locations.
