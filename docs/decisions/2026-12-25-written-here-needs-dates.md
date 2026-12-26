# "The author wrote it here" needs dates that fit

Date: 2026-12-25. Card: storyland-ai-private#170, point 1.

## Context

A journey said that Dickens wrote parts of *A Tale of Two Cities* in his Swiss chalet. The chalet was a gift of 1864, and
the novel came out in 1859. The grounding check reads only a stop's name, so a false sentence about a real place passed.

## Decision

`core/guardrails/written_here.py` finds a sentence that says the author wrote the work at the stop. The sentence stays
only when this discovery's research on that same place has dates that fit: it says that the work was written there and
gives a year, or it gives the years the author had the place and they cover the year the book came out. A year after the
book came out never fits.

Without such dates the sentence is taken out and the rest of the text stays. When the claim was all the stop had, the
research's own line about the place is used, or the same sentence without its place, and the stop becomes `vibe`. The
check adds nothing and removes no stop. It runs on fresh and saved compositions of a book, not on films, near-me outings
or expansions. `WRITTEN_HERE_CHECK=research` also accepts research that names the work and gives no year;
`off` turns the check off.

## Consequences

The formatters keep few dates, so a true claim is often taken out too ("Jane Austen wrote Emma in this house"). The log
line `writing_claims_weakened` names the stops. Asking the researchers for dates needs a new prompt version.
