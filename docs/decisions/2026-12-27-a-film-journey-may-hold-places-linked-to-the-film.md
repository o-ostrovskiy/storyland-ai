# A film journey may hold two places linked to the film

Date: 2026-12-27. Card: storyland-ai-private#140 (overlay `screen_v7`).

## Context

A film stop said one of two things: a scene was shot here, or the story happens here (ADR #46). A museum that shows a
bench from *Forrest Gump*, or the hotel that the makers of *The Grand Budapest Hotel* took as a model, fits neither, so
the code removed it. Olga wants both kinds of places, at most two in a journey, each with a reliable source, and never the
director's home or workplace. She chose one label on the page for both (2026-12-27).

## Decision

- `screen_claim` has a third value, `linked`. The stop also carries `link_kind` (`inspired` or `fan_place`), `link_work`
  (`film` or `series`, for the words of the label), `source_name` and, in `grounding_source`, the page's address. The page draws one label; the kind is kept so that two labels would
  need no new research. These three fields are written in code, so the composer's schema has no slot for them.
- The claim comes from the landmark research, from a researcher that searched, never from the composer alone
  (`settle_linked_stops`). A place that the research also calls filmed, or a studio of the work, stays `filmed_here`.
- A linked stop stays only with a page that Gemini ties to the line naming the place (`keep_sourced_linked_stops`), and
  only when its site is one we trust (`core/reliable_sources.py`): a known publisher or tourist board, a public body,
  or the place's own site. The first version listed the bad sites instead, and a live run printed a personal blog as the
  source. The printed name is the site's own, never the one that the composer wrote.
- `match_type` is `vibe`. A page or an app that does not know the new claim then shows the stop with no label, and
  nothing reads it as a place of the story.

## Consequences

- The research store must be on. Without it, or with links turned off (`SOURCE_LINK_MAX_AGE_DAYS=0`), no journey has such
  a stop. A link is Google's redirect address, as for every other stop; how long it works is unknown.
- An expansion and an outing near the reader never get the claim: no landmark research stands behind their places.
- Journeys that are already saved do not change.
- A good place whose only page is on a site that we do not know is left out. The log line `linked_stop_without_proof`
  names the sites, so the list can grow.
- Six live runs on three titles (2026-12-27): the research found the known place in five of them. Under the final rules
  (the saved research replayed) four keep it: one *Friends* run had only a blog behind the exhibition, and one run of
  *The Grand Budapest Hotel* did not find the Grandhotel Pupp. The 17-title gate allows the release (2026-12-28): 14 pass,
  against 12 before, and no false label.
