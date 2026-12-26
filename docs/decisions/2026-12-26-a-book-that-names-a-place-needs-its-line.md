# A book that only names a place comes back with the line that proves it

Date: 2026-12-26. Card: storyland-ai-private#86 (P2 run, prompt v20). Design approved by Olga on 2026-11-26.

## Context

A place search had two kinds of match: the story happens there (`literal`), or the book shares the mood (`vibe`). A book
that names the place while its story happens elsewhere fitted neither.

## Decision

- The third match type is `mentioned`, with a `mention` sentence. The order of an answer is literal, mentioned, vibe.
- The general researcher writes one line per mention: `MENTIONED: title by author | what the book says | source`. Code keeps
  the book only when a researcher that searched wrote such a line for this title, the line names the place and a source,
  and at least half of the words of the `mention` sentence stand in it. `maps_to` stays only when the line names that
  location. A mention is never the one book to read, and never one of the books for a part of the journey.
- Only the general researcher looks for mentions, and only with fewer than 5 books that happen in the place. A longer
  prompt made the story researchers search less (prompt v14), so their text is unchanged.
- `PLACE_MENTIONS_ENABLED` is off by default. The gateway turns a match type that it does not know into `vibe`, which the
  site shows as "Read for the mood", and that would be false. Off, the request, its cost and its saved answers are those of
  prompt v18: the rules for mentions are two prompt blocks, and the model's schema has a class of its own for them. On,
  the answers are saved under their own key, so turning it on searches each place once more.

## Consequences

Mentions may be rare: the general researcher searched in about a third of its runs, and a mention from memory is dropped.
If the live eval shows that, the next step is a short researcher of its own, which costs one more call per new place.
