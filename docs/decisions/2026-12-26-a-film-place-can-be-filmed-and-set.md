# A film place can be filmed and set, and the research says which

Date: 2026-12-26. Cards: storyland-ai-private#113, #129, #140 (P2 run, overlay `screen_v6`).

## Context

A film stop carries one of two claims: the story happens here, or a scene was shot here. For *Amélie* both are true of the
Café des Deux Moulins, and the page showed only the second. The researcher said both; the formatter had no word for it, and
a guard then read "filmed here" in the stop's text as evidence against the first claim.

## Decision

- The landmark label of a film or series is `filmed`, `set`, `filmed_and_set` or `mood_only`. The composer gives
  `filmed_and_set` the claim `set_here` and names the scene in `filming_scene`.
- `demote_set_here_described_as_filming` leaves such a stop alone. It needs the label from a researcher that searched, on
  the same place. Every other stop is treated as before.
- The researcher has no target number of places. Atmosphere follows the book prompt's rule in the prompt and in code: a
  place labeled `mood_only` may be a stop only in a city with one or two claimed stops, at most two of them. It carries no
  claim. ADR #46 dropped every unclaimed stop of a film; this is the one exception, and it needs the label from a
  researcher that searched, so a place from the creator's life still goes.
- An address carries the neighborhood only when the place has one: a village or a park has none.
- A film region named after a category ("Tunisia Desert Sites") gets its towns' names. Books keep theirs.

## Consequences

Longer research for films with many locations; one line per place keeps it short, as it did for books (prompt v16). How
often the model uses the new label is known only after the paid screen eval. Two ideas of #140 are not built and wait for
Olga: places that fans visit, and places that inspired the film.
