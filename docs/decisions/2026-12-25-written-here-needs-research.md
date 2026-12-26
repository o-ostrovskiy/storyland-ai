# "The author wrote it here" needs research that says so

Date: 2026-12-25. Card: storyland-ai-private#170, point 1.

## Context

A journey said that Dickens wrote parts of *A Tale of Two Cities* in his Swiss chalet. The chalet was a gift of 1864, and
the novel came out in 1859. The grounding check reads only a stop's name, so a false sentence about a real place passed.

## Decision

`core/guardrails/written_here.py` finds a sentence that says the author wrote the work at the stop. The sentence stays
only when this discovery's research on that same place supports it: it says that this work was written there, or it gives
the years the author had the place and they cover the year the book came out. When the author came to the place only after
the book came out, the sentence goes, whatever else the research says. Another work by name ("his novel *The Mystery of
Edwin Drood*") does not support a claim about this one.

A year counts only for what the text ties it to: the author's time at the place ("lived there from 1851 to 1860"), or this
book ("the novel was published in 1859"). The year a museum opened, a house was built, the author was born or another
book came out is no evidence, and neither is a year that is tied to nothing. A sentence that names no work ("Hemingway
wrote here every morning") is not a claim about this book, so the check leaves it.

Without support the sentence is taken out whole ("C.S. Lewis" and "St. Petersburg" end no sentence) and the rest of the text stays. When the claim was all the stop had, the
research's own line about the place is used, or the same sentence without its place, and the stop becomes `vibe`. The
check adds nothing and removes no stop. A claim that cannot be cut without leaving a fragment stays, and is logged
(`writing_claims_left_uncut`). It runs on fresh and saved compositions of a book, not on films, near-me outings
or expansions.

**How strict (Olga, 2026-12-25: "Yes, softer first").** `WRITTEN_HERE_CHECK` has three values:

- `research` (default): the research may say that the book was written there with or without a year.
- `dates`: it must also give a year that fits. The card asked for this.
- `off`: no check.

The strict rule was built first. The formatters keep few dates, so it also took out true sentences ("Jane Austen wrote
Emma in this house"). Once the researchers record the years, which needs a new prompt version, going back to `dates` is
its own decision for Olga.

## Consequences

A false claim passes when the research itself makes it and gives no dates. The log line `writing_claims_weakened` names
the stops that lost a claim.

**Addendum, 2026-12-26 (prompt v20): the researchers record the years.** `author_years` and `written_here` belong to a
place, `book_published` to the book. The check reads them next to the sentences, under both settings: years that start
after the book came out take the claim out even when the research repeats it, and years that cover it support the claim.
The year of a museum or of the author's birth in that field is ignored. The publication year is asked of
`author_researcher` and not of the book-context step, because that step also serves the near-me flow, whose saved
answers would refill for nothing. A title that stands for a series ("Harry Potter", "the last Harry Potter book", "Neapolitan Novels") has one year for
several books, so no sentence about it is taken out. The default stays `research` until a live run shows how often the years are filled.
