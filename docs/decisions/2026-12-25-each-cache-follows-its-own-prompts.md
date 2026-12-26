# Each cache is keyed on the prompt texts its own flow sends

Date: 2026-12-25. Card: storyland-ai-private#187. Extends ADR #40 and #54.

## Context

The place→book key held the prompt version number, and the discovery and compose keys held a hash of the whole prompt
file and of `agents/prompts.py`, which contains the version number. So every new prompt version emptied every cache,
also when it changed nothing in that flow. storyland-ai#397 changes only the near-me texts, and would have made every
saved place answer be searched, and paid for, again.

## Decision

1. Each key holds a hash of the texts that its own flow sends: its agents, its fixed blocks and its messages
   (`FLOW_TEXTS` in `core/cache_version.py`; the three side flows already worked this way in `SIDE_FLOWS`). The version
   number is in no key.
2. Discovery also hashes the functions that assemble its texts, and the schema and region modules, as before. The rest
   of `core/prompts.py` and `agents/prompts.py` no longer counts.
3. The compose key no longer includes the Discovery inputs. It already holds a digest of the whole composer message, so
   a discovery that found something else gives another key.
4. Place answers saved under `place2book:v3:v18:`, and film answers under `place2story:v2:v18:`, stay readable while
   those flows' texts are the ones v18 stood for (`_SAVED_UNDER_VERSION`), so the change of keys refills neither.
5. `tests/unit/test_flow_cache_keys.py` edits every text of the version file, one at a time, and renders what each flow
   sends. A key must move exactly when its flow sends something else. A flow that starts to use an unlisted text fails.

## Consequences

The discovery and compose caches refill once when this ships. The saved research (ADR #52) is reused then, because its
key follows the researchers' own instructions, so the refill pays for the formatters and the composer, not for the
searches. A later prompt version refills only the flows it changes. A code change in a flow that does not change its
texts still needs a new prefix (`place2book:v4`), as before.
