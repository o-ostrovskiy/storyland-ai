# A film's place outside any town is a stop

Date: 2026-12-28. Card: storyland-ai-private#193.

## Context

The region step lists a mountain or a lake as a "city" of its own, and the composer gives it a heading with the same name.
`drop_town_only_screen_stops`, made for a whole town given as a stop (Goulburn, QA 2026-12-10), then removed it.
*Brokeback Mountain*'s Kananaskis Country lost all seven of its filming places in the live eval of 2026-12-28, and a reader
of that region would have got an error.

## Decision

- Such a stop stays on a film or series journey when a landmark researcher that searched gives the place a region and no
  city, its name says what it is (a lake, a falls, a park), and the city research does not list it as a town. The name is
  needed because villages also come with a region only: Great Neck and Sands Point for *The Great Gatsby*.
- Two or more of them in the region that the reader chose share one heading, the region's name, with the region's own
  highlight as its text (`core/guardrails/places_outside_towns.py`).

## Consequences

- Places of a wider area keep a heading each: "Wyoming" alone does not put Grand Teton and the Wind River Range together.
- A place whose name does not say what it is ("Sidi Bouhlel", a canyon) is still taken for a town when it stands under a
  heading of its own name.
- No prompt changed. Books are not touched.
