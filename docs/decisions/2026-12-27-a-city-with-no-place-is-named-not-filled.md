# A city where nobody found a place is named, not filled

Date: 2026-12-27. Card: storyland-ai-private#163.

## Context

*The Glass Room* passes through Paris, Geneva and Zurich. The research found no place of the book there, and the composer
filled them with Café de Flore and the Jet d'Eau: 9 of the 15 stops of that route.

Olga decided on 2026-12-26: take such a city off the route and name it plainly in one line, "The story also passes through
Paris, but we found no exact places there."

## Decision

`core/guardrails/cities_without_places.py`, in code and without a new prompt. Books only.

- **Region options.** A region is not offered when each of its cities is a setting or a filming city and none of them holds
  a researched place. A researched place is any landmark except a mood-only one, or an author site.
- **The journey.** A city leaves the route when nothing ties it to the research: no researched place, no stop with the name
  of one, no `literal` or `historical` claim that passed the grounding check, no filming location.
- **The line** ends the opening (`summary_text`). It names the cities that the research calls a setting and that hold no
  researched place, also when their whole region was not offered. It is added after the text check, so no model rewrites it.
  With more than four such cities there is no line.
- **A book with no place in any city** follows storyland-ai-private#119: "No places found". This widens the rule of that
  card, which first needed a book with no setting. A setting where the author lived or wrote has a place.
- **Saved searches** are checked on every replay, as the other region checks are.
- **When the research is not clear, nothing goes and nothing is said:** the researcher of the places did not search, a city
  has no known role, a place may lie in it under another name (München for Munich), or a place outside towns lies in no known region. A journey is never emptied by this rule.

## Consequences

A region of the author's own towns is still offered (Joyce's Trieste, but also Geneva, where Amor Towles had the idea for
*A Gentleman in Moscow*). Inside a journey, a town of the author's life goes like any other when no stop is tied to it.

The saved answers of the paid runs of 2026-12-26 do not hold the role of a city, so they can only show which cities have no
tie to the research: 11 of 393, such as Prague for *The Glass Room*, whose one stop was the Old Town Square.

Two live searches on 2026-12-27 ($0.45):

| Book | What the research found | What the reader gets |
|---|---|---|
| *The Shadow of the Wind* | sixteen places in Barcelona, none in Paris, where Julián Carax lives | no Paris region, and the line in the Barcelona journey |
| *The Glass Room* | places in Brno, Vienna, Venice, Vevey and Geneva | every region stays, and there is no line, because nothing is empty |

The second one also showed that the city list often leaves out towns that do have places. A place in such a town now protects
only a city whose name is close to it, not every city.
