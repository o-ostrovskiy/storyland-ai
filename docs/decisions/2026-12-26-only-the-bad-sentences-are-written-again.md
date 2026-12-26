# Only the sentences that break a wording rule are written again

Date: 2026-12-26. Cards: storyland-ai-private#190 and #161. Changes the text check of a fresh composition (QA 186).

## Context

A fresh journey goes through the word check in `core/journey_rewrite.py`. When one word failed, a second model call wrote
every text of the journey again. In the paid checks of 2026-12-26 that happened to nearly every draft: 158 rewrites, about
4 seconds each. 13 of them failed after three tries, and the reader got the first draft with all its refused words. Four of
the 13 failed only because the model lost a stop or a town.

The composer's prompt did not have the whole list of refused words, and two of its own lines used them. A saved journey
was written again for every reader, because only the raw draft was saved.

## Decision

1. The check's word list has one source: `_STOCK` and `_MIRROR` in `core/journey_rewrite.py`. A test fails when a writer's
   prompt does not name one of the words.
2. `core/journey_sentences.py` sends the model only the sentences that break a rule and puts the answers back in place. It
   never handles a stop's name, order or days. A sentence that passes stays, also when another one is refused three times.
3. Code takes out "real" where it adds nothing before a place. It leaves it where the sentence compares two things.
4. The fixed texts are saved in the compose cache for every journey that is cached itself. The key holds the first request,
   the model and the source of both modules, so a new rule or another draft gives another key. Saved texts are checked
   again before they are used, and a fix with a refused sentence is not saved.
5. The check stays. Without it readers would see lines such as "reflects the melancholic and intellectual environment".

`POST /api/v1/itinerary/rewrite-text` still writes a whole saved journey again: that is its purpose.

## Consequences

The log lines keep their names. `compose_text_rewrite` now has the number of bad `sentences`; `compose_text_rewrite_failed`
means that some sentences stayed bad, not that nothing was fixed; `compose_text_fix_hit` is new. Texts that the fix cannot
change no longer cause a call. A sentence is fixed with only its own text around it, so a repeated idea elsewhere in the
journey is not seen. The effect on real drafts is not measured: that needs a paid run.
