# "The author wrote it here" needs research that says so

Date: 2026-12-25. Card: storyland-ai-private#170, point 1.

## Context

A journey said that Dickens wrote parts of *A Tale of Two Cities* in his Swiss chalet. The chalet was a gift of 1864, and
the novel came out in 1859. The grounding check reads only a stop's name, so a false sentence about a real place passed.

## Decision

`core/guardrails/written_here.py` finds a sentence that says the author wrote the work at the stop. The sentence stays
only when this discovery's research on that same place supports it: it says that this work was written there, or it gives
the years the author had the place and they cover the year the book came out. When all the years of the place come after
the book came out, the sentence goes, whatever else the research says. Another work by name ("his novel *The Mystery of
Edwin Drood*") does not support a claim about this one.

Without support the sentence is taken out and the rest of the text stays. When the claim was all the stop had, the
research's own line about the place is used, or the same sentence without its place, and the stop becomes `vibe`. The
check adds nothing and removes no stop. It runs on fresh and saved compositions of a book, not on films, near-me outings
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
