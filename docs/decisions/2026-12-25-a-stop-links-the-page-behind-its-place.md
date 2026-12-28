# A stop links the page behind its place, and the link is attached in code

Date: 2026-12-25. Card: storyland-ai-private#9.

## Context

The page shows a stop's source line as a link only when it holds a web address. The composer fills it with its own words
("Chapter 4"), so the link almost never appeared. Since ADR #52 the research store keeps, for each place of a work, the
web pages that Gemini ties to the passage naming the place.

## Decision

1. After composition, `core/source_links.py` matches each `literal` or `historical` stop with the saved place of the
   same work, and writes that place's best-supported page into `grounding_source`. No prompt changes and no model call
   is added.
2. The match is strict: the same name (case, accents, a leading article and a bracketed second name aside), and towns
   and countries that do not differ. A stop with no such place, or whose place has no page of its own, keeps the line it
   has. Many saved places have no country, so a missing country is not a difference. The exception is a town that the
   research names in two countries (London in the United Kingdom and in Canada): then a link needs both countries
   known. Two towns that the research names separately, such as York and New York, are never taken for one.
3. `thematic` and `vibe` stops get no link. They do not claim that the place is in the book.
4. It runs after the grounding and screen checks, which read a source line as evidence. A link added earlier would hold
   up a claim that nothing had checked.
5. A link is used only when its search is at most 30 days old (`SOURCE_LINK_MAX_AGE_DAYS`, `0` turns links off).

## How long the links live: unknown

The saved addresses are Google's redirect links, not the publishers' own. On 2026-12-25 neither Google's pages on
grounding with Google Search (Vertex AI, Gemini API, Firebase) nor a web search said how long they work. The 30 days are
our own limit, not Google's number. A journey that a reader saved keeps its link for as long as they keep the journey,
so an old saved journey can hold a link that no longer opens.

## Consequences

A journey composed from research older than 30 days shows the composer's own line, as before. The log line
`source_links_attached` gives the number of links and of claimed stops for each journey, which is the share to watch.
