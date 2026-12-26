# Architecture decisions, one file each

A new architecture decision is a new file here: `YYYY-MM-DD-<slug>.md`, with the date it was made and a few words that
say what was decided (`2026-12-25-each-cache-follows-its-own-prompts.md`). It has no number and there is no list to
update, so two pull requests never touch the same lines. The file holds a title that states the decision, the date and
the cards, then `## Context` (what was wrong or missing), `## Decision` and `## Consequences` (what it costs, what is
still open). A later change to a decision goes into its own file, or as a dated addendum into the file or the numbered
entry it changes. Decisions 1 to 61, made before 2026-12-25, stay in [`../ARCHITECTURE.md`](../ARCHITECTURE.md) with
their numbers. To see them all: `ls docs/decisions`.
