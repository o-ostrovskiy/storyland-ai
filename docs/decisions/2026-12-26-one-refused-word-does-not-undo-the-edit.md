# One refused word does not undo the edit of a journey's text

Date: 2026-12-26. Cards: storyland-ai-private#190 and #161. Changes the text check of a fresh composition (QA 186).

## Context

When a fresh journey fails the word check, a second model call edits all its texts. In the paid checks of 2026-12-26 that
happened to nearly every draft. 13 of 158 edits were thrown away after three tries, because one refused word was left or
because the model lost a stop, and the reader got the first draft. A saved journey was edited again for every reader.

We first replaced the edit with a fix of the bad sentences only. A paid run of 17 books showed that the edit does more
than remove words: without it the reasons were a third longer and the tone was closer to a brochure.

## Decision

1. The edit of the whole text stays, with the same prompt. It is kept also when a refused word is left. An answer that
   loses a stop or adds a year is asked for once more and then left out.
2. Then `core/journey_sentences.py` sends only the sentences that still break a rule, in at most three calls. A sentence
   that passes stays, also when another one is refused.
3. The check's word list has one source, `_STOCK` and `_MIRROR` in `core/journey_rewrite.py`. A test fails when a writer's
   prompt does not name one of the words.
4. Code takes out "real" where it adds nothing before a place. It leaves it where the sentence compares two things.
5. The edited texts are saved in the compose cache for every journey that is cached itself. The key holds both requests,
   the model and the source of both modules, so a new rule or another draft gives another key. Saved texts are checked
   again before they are used. A result with a refused sentence is not saved.
6. The bold phrases that the composer picked stay when the edited text still has them. The edit used to drop them all.

`POST /api/v1/itinerary/rewrite-text` works as before.

## Consequences

The first reader of a journey still waits for the edit (about 3 seconds), and up to about a second more when a word is
left. At most five calls are made; before, it was three. The next readers wait for neither.

Log lines keep their names. `compose_text_rewrite_failed` means that some sentences stayed bad, not that the edit was
lost. New: `journey_edited` (how many sentences were still bad after the edit) and `compose_text_fix_hit`. In the paid
run of the final version (17 books) the edit left refused words in 12 of 33 journeys, and the sentence fix cleared all.
