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
- A linked stop stays only with a page that Gemini ties to the line naming the place (`keep_sourced_linked_stops`). Pages
  that anyone can write (forums, social networks, fan wikis, travel reviews) do not count. The printed name is the
  journey's own only when the page's site bears it; otherwise it is the site's address. So the page never prints
  "National Geographic" over a link to another site.
- `match_type` is `vibe`. A page or an app that does not know the new claim then shows the stop with no label, and
  nothing reads it as a place of the story.

## Consequences

- The research store must be on. Without it, or with links turned off (`SOURCE_LINK_MAX_AGE_DAYS=0`), no journey has such
  a stop. A link is Google's redirect address, as for every other stop; how long it works is unknown.
- An expansion and an outing near the reader never get the claim: no landmark research stands behind their places.
- Journeys that are already saved do not change.
- How often the research finds such a place, and how good the sources are, is known only after the paid eval.
