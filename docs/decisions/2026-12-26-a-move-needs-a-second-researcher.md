# A town that only one researcher knows is flagged, not removed

Date: 2026-12-26. Card: storyland-ai-private#170, point 2.

## Context

A stop of *Unaccustomed Earth* said that Usha moved from Berlin. Nobody in the book does. The card expected the sentence
to be missing from the research. The saved traces show the opposite: the landmark researcher wrote it itself, about that
very place, with a search citation. The same is true of the four Boulder stops of *The Stand*: the research makes each
claim that the text makes. So comparing a stop's text with the research on its place finds none of these.

## Decision

`core/guardrails/unconfirmed_moves.py` reads sentences in which somebody moves, arrives or flees from or to a town. The town
must be known to another part of the research: the book's locations, the researched cities, the author's places, the
towns and addresses of the researched places, or the journey itself. The landmark's own `connection` does not count, because the stop's text was
written from it. A town that nothing else names is logged (`moves_unconfirmed`, with the stop and the town).

**It only flags.** The text stays, because a true detail can be missing from the other steps too, and there is too
little data to say how often: 51 real compositions with 336 stops held one such sentence, and it was confirmed. Countries
are not checked. It runs on fresh and saved compositions of a book, not on films, near-me outings or expansions.

## Consequences

- The Berlin sentence would be logged and still shown. Taking such words out is a later decision, once the log line has
  real examples.
- A wrong fact about a town that the research knows, or about anything other than a move, is not found.
- A claim that the research itself gets wrong needs a second source, not a comparison. The options are on the card.
