# Wikidata MCP server answers (storyland-ai-private#81, Part 3/4)

Recorded 2026-12-01 from `https://wd-mcp.wmcloud.org/mcp/` (server "Wikidata MCP" 1.15.0) by running
`core.wikidata.lookup_works_set_in(McpWikidataSource(), place)` for Dublin and Lisbon and keeping every tool call
the lookup made: `tool`, `arguments` (the fixed SPARQL templates, filled with validated QIDs) and the `text` the
server answered. `tests/unit/test_wikidata_mcp.py` replays them, so no test reaches the network.

On the same day the HTTP source (`HttpWikidataSource`) found the same works for both places: Dublin 50 (Q1761),
Lisbon 11 (Q597).
