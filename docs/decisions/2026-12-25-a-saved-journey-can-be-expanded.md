# A saved journey can be expanded without a discovery

Date: 2026-12-25. Card: storyland-ai-private#176 (part 1 of 3: the AI service).

## Context

"Add new places" worked only while the journey's discovery session was alive. A journey opened from the Library has no
session, so a reader had to pay the wait, and we the price, of a full discovery first.

## Decision

1. `POST /api/v1/itinerary/expand-stored` takes the work, the stored itinerary and the chosen chip. It makes a new
   session from them and then runs the normal `expand()`, so every guard, the answer cache and the SSE events are the
   same.
2. The Discovery cache fills the session when it still holds the work. That costs nothing, and the wrong-city and
   grounding checks can then use the research.
3. **Without a cache entry no other step runs.** The card asked for "the book-context step expand needs". An expand
   needs none: its agents get the title, the author, the town, the chip and the names of the stops. The context would
   be paid for (two model calls and a search) and read by nobody.
4. Added places come from the journey's own cities. The off-trip check has no city list to compare with when there is no
   discovery, so on a stored journey a place whose address ends in a country that no city of the journey is in is
   dropped too. A two-letter region code is not a country: "Adelaide, SA" and "Firenze, FI" stay.
5. The stored stops are not sent back. The session works on a copy that fills in fields an old journey lacks and leaves
   out the gateway's own (photos, coordinates). The caller adds the new places to its own journey.
6. The chip's text reaches an agent, so the gateway must send the chip it stored, never what the browser sent (MYS-167).
   A journey with no named city, more than 30 cities, more than 150 stops or a name over 200 characters is refused
   with 422 before anything is spent.

## Consequences

The limit of 20 expansions counts per session, so it does not limit repeated calls of this route. The gateway's daily
limits have to do that.
