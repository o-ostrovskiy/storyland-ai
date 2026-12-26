"""The MCP transport for the Wikidata lookup (storyland-ai-private#81, Part 3/4).

``McpWikidataSource`` asks the Wikidata project's MCP server through ADK's
``McpToolset``. Offline: a fake toolset replays the server's real answers,
recorded 2026-12-01 (tests/fixtures/wikidata_mcp/), so the lookup above the
interface runs unchanged on them.
"""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs

import httpx
import pytest

from core import wikidata as wd
from core.wikidata import (
    HttpWikidataSource,
    McpWikidataSource,
    WikidataError,
    lookup_works_set_in,
    make_wikidata_source,
    parse_mcp_search,
    parse_mcp_table,
)

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures" / "wikidata_mcp"
E = "http://www.wikidata.org/entity/"


def _recorded(place: str) -> list[dict[str, Any]]:
    return json.loads((FIXTURES / f"lookup_{place}.json").read_text())


def _answer(text: str) -> dict[str, Any]:
    """An MCP tool result as ADK's McpTool.run_async returns it."""
    return {"content": [{"type": "text", "text": text}], "structuredContent": {"result": text}, "isError": False}


class FakeTool:
    def __init__(self, name: str, answer):
        self.name = name
        self._answer = answer
        self.calls: list[dict[str, Any]] = []

    async def run_async(self, *, args, tool_context):
        self.calls.append(args)
        answer = self._answer(args) if callable(self._answer) else self._answer
        if isinstance(answer, BaseException):
            raise answer
        return answer


class FakeToolset:
    def __init__(self, tools: list[FakeTool]):
        self.tools = tools
        self.listed = 0
        self.closed = False

    async def get_tools(self, readonly_context=None):
        self.listed += 1
        return list(self.tools)

    async def close(self):
        self.closed = True


def _is_alias_query(args: dict[str, Any]) -> bool:
    return "skos:altLabel" in args.get("sparql", "")


def _no_aliases(args: dict[str, Any]) -> dict[str, Any]:
    """The alias query's answer when no hit has an alias: one row per item."""
    qids = re.findall(r"wd:(Q[0-9]+)", args["sparql"])
    return _answer("\n".join([";item;aliases", *(f"{i};{q};" for i, q in enumerate(qids))]) + "\n")


def _replaying(place: str) -> tuple[FakeToolset, list[FakeTool]]:
    """A toolset that answers each recorded call with what the server said.

    The alias query came after the recordings (ai-private#101), so its answer is
    written here, not recorded: no hit has an alias."""
    recorded = _recorded(place)

    def by_arguments(tool: str):
        def answer(args):
            if _is_alias_query(args):
                return _no_aliases(args)
            # K is compared on its own (test_every_sparql_sent_…): the
            # recordings were made with K=500, the source now sends the cap.
            sent = {k: v for k, v in args.items() if k != "K"}
            for call in recorded:
                kept = {k: v for k, v in call["arguments"].items() if k != "K"}
                if call["tool"] == tool and kept == sent:
                    return _answer(call["text"])
            raise AssertionError(f"unrecorded {tool} call: {args}")

        return answer

    tools = [FakeTool(name, by_arguments(name)) for name in ("search_items", "execute_sparql")]
    # The server offers more tools; only the allow-listed two may ever run.
    tools.append(FakeTool("get_statements", AssertionError("not on the allow-list")))
    return FakeToolset(tools), tools


# --- the replayed lookup ------------------------------------------------------


@pytest.mark.parametrize(("place", "qid", "works"), [("dublin", "Q1761", 50), ("lisbon", "Q597", 11)])
async def test_the_lookup_runs_unchanged_on_the_servers_answers(place, qid, works):
    toolset, tools = _replaying(place)
    lookup = await lookup_works_set_in(McpWikidataSource(toolset), place.title())

    assert lookup.status == "found"
    assert lookup.place_qid == qid
    assert len(lookup.works) == works
    assert all(wd.is_qid(w.work_qid) and wd.is_qid(w.location_qid) for w in lookup.works)
    # One search, then the four fixed templates; never the extra tool.
    assert [len(t.calls) for t in tools] == [1, 4, 0]
    assert toolset.listed == 1


async def test_dublin_keeps_titles_authors_and_open_library_ids():
    toolset, _ = _replaying("dublin")
    lookup = await lookup_works_set_in(McpWikidataSource(toolset), "Dublin")
    by_title = {w.title: w for w in lookup.works}
    portrait = by_title["A Portrait of the Artist as a Young Man"]
    assert portrait.authors == ["James Joyce"]
    assert portrait.open_library_id == "OL86343W"


async def test_every_sparql_sent_is_one_of_the_fixed_templates():
    toolset, tools = _replaying("dublin")
    await lookup_works_set_in(McpWikidataSource(toolset), "Dublin")
    sparql = tools[1].calls
    assert sparql[0]["sparql"].startswith("SELECT ?item (GROUP_CONCAT(")
    assert sparql[1]["sparql"].startswith("SELECT ?item ?sitelinks ?coord WHERE {")
    assert sparql[2]["sparql"] == wd.works_by_location_query("Q1761")
    assert sparql[3]["sparql"].startswith("SELECT ?work ?workLabel ?authorLabel")
    # The name the reader typed is data for the search tool, never part of a query.
    assert not any("Dublin" in call["sparql"] for call in sparql)
    # The server's row cap sits above the location template's LIMIT, so that
    # query is never cut; an answer that reaches it is refused (below).
    assert {call["K"] for call in sparql} == {wd._MCP_ROW_CAP}
    assert wd._MCP_ROW_CAP > wd._MAX_LOCATION_ROWS


def _table(columns: list[str], rows: int) -> str:
    """An execute_sparql table of ``rows`` rows, shaped like the server's."""
    lines = [";" + ";".join(columns)]
    for i in range(rows):
        lines.append(f"{i};" + ";".join(f"Q{i + 1}" if c in ("work", "loc") else f"v{i}" for c in columns))
    return "\n".join(lines) + "\n"


async def test_an_answer_cut_at_the_row_cap_is_unavailable_not_found():
    """The details template has no LIMIT. Over MCP a big city's answer can be
    cut at K and would still read as found, losing works or identifiers
    (ai#329 round 1, Codex P2). An answer of K rows is refused."""
    columns = ["work", "workLabel", "authorLabel", "isbn13", "isbn10", "olid"]

    def sparql(args):
        query = args["sparql"]
        if _is_alias_query(args):
            return _no_aliases(args)
        if query.startswith("SELECT ?item"):
            return _answer(";item;sitelinks;coord\n0;Q1761;239;Point(-6.26 53.35)\n")
        if "?loc" in query:
            return _answer(_table(["work", "loc"], 3))
        return _answer(_table(columns, wd._MCP_ROW_CAP))

    toolset = FakeToolset(
        [FakeTool("search_items", _answer("Q1761: Dublin — capital of Ireland")), FakeTool("execute_sparql", sparql)]
    )
    lookup = await lookup_works_set_in(McpWikidataSource(toolset), "Dublin")
    assert lookup.status == "unavailable"
    assert "row cap" in lookup.reason


async def test_an_answer_one_row_under_the_cap_is_kept():
    toolset = FakeToolset([FakeTool("execute_sparql", _answer(_table(["work", "loc"], wd._MCP_ROW_CAP - 1)))])
    rows = await McpWikidataSource(toolset).sparql(wd.works_by_location_query("Q1761"))
    assert len(rows) == wd._MCP_ROW_CAP - 1


# --- a place searched by an alias (ai-private#101) ----------------------------

NYC_SEARCH = "Q60: New York City — most populous city in the United States\nQ990: NYC Ferry — ferry network\n"
NYC_ALIASES = ";item;aliases\n0;Q60;The Big Apple\u241fNYC\n1;Q990;\n"


def _nyc_toolset(aliases: Any, search: str = NYC_SEARCH) -> tuple[FakeToolset, FakeTool]:
    def sparql(args):
        query = args["sparql"]
        if _is_alias_query(args):
            return aliases
        if query.startswith("SELECT ?item"):
            return _answer(";item;sitelinks;coord\n0;Q60;420;Point(-74.0 40.7)\n")
        if "?loc" in query:
            return _answer(";work;loc\n0;Q465360;Q60\n")
        return _answer(";work;workLabel;authorLabel\n0;Q465360;Washington Square;Henry James\n")

    tool = FakeTool("execute_sparql", sparql)
    return FakeToolset([FakeTool("search_items", _answer(search)), tool]), tool


def _http_nyc() -> HttpWikidataSource:
    """The HTTP transport's answers for the same place: its search keeps the alias."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, json={"search": [
                {"id": "Q60", "label": "New York City", "aliases": ["NYC"], "match": {"type": "alias", "text": "NYC"}},
            ]})
        query = parse_qs(request.content.decode())["query"][0]
        cell = lambda v: {"type": "uri", "value": E + v} if wd.is_qid(v) else {"type": "literal", "value": v}  # noqa: E731
        if "?sitelinks" in query:
            row = {"item": "Q60", "sitelinks": "420", "coord": "Point(-74.0 40.7)"}
        elif "?workLabel" in query:
            row = {"work": "Q465360", "workLabel": "Washington Square", "authorLabel": "Henry James"}
        else:
            row = {"work": "Q465360", "loc": "Q60"}
        return httpx.Response(200, json={"results": {"bindings": [{k: cell(v) for k, v in row.items()}]}})

    return HttpWikidataSource(client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))


@pytest.mark.parametrize("name", ["NYC", "New York City"], ids=["alias", "label"])
async def test_an_alias_resolves_to_the_same_place_on_both_transports(name):
    toolset, _tool = _nyc_toolset(_answer(NYC_ALIASES))
    over_mcp = await lookup_works_set_in(McpWikidataSource(toolset), name)
    assert (over_mcp.status, over_mcp.place_qid) == ("found", "Q60")
    if name == "NYC":
        over_http = await lookup_works_set_in(_http_nyc(), name)
        assert (over_http.status, over_http.place_qid) == ("found", "Q60")


async def test_a_hit_whose_label_and_aliases_both_differ_is_still_dropped():
    """The search is semantic, so the exact-name rule has to stay."""
    toolset, _tool = _nyc_toolset(_answer(NYC_ALIASES))
    lookup = await lookup_works_set_in(McpWikidataSource(toolset), "Gotham")
    assert (lookup.status, lookup.reason) == ("not_found", "no entity with that name")


@pytest.mark.parametrize(
    "aliases",
    [
        {"error": "MCP tool execution failed: 503"},
        _answer("SPARQL query returned no data.\nRe-discover QIDs with search tools, then retry."),
        _answer("java.util.concurrent.ExecutionException: QueryTimeoutException"),
    ],
    ids=["error", "empty", "malformed"],
)
async def test_a_failed_alias_fetch_is_unavailable_never_no_aliases(aliases):
    """The query answers one row per item, aliases or not, so an empty
    answer is a failure too. Read as "no aliases" it would say not_found."""
    toolset, _tool = _nyc_toolset(aliases)
    assert (await lookup_works_set_in(McpWikidataSource(toolset), "NYC")).status == "unavailable"


async def test_no_alias_query_is_sent_when_every_hit_already_has_the_name():
    toolset, tool = _nyc_toolset(AssertionError("not needed"), search="Q60: New York City — city")
    lookup = await lookup_works_set_in(McpWikidataSource(toolset), "New York City")
    assert lookup.place_qid == "Q60"
    assert not any(_is_alias_query(call) for call in tool.calls)


# --- the allow-list -----------------------------------------------------------


async def test_a_tool_off_the_allow_list_is_refused_before_the_server():
    toolset, tools = _replaying("dublin")
    with pytest.raises(ValueError, match="allow-list"):
        await McpWikidataSource(toolset)._call("get_statements", {"subject": "Q1761"})
    assert toolset.listed == 0
    assert tools[2].calls == []


def test_the_default_toolset_is_the_wikidata_server_filtered_to_two_tools():
    toolset = McpWikidataSource()._toolset_or_default()
    assert toolset.tool_filter == ["search_items", "execute_sparql"]
    assert toolset.connection_params.url == wd.MCP_URL
    assert toolset.connection_params.headers["User-Agent"] == wd.USER_AGENT


async def test_a_server_without_execute_sparql_is_unavailable_not_empty():
    toolset = FakeToolset([FakeTool("search_items", _answer("Q1761: Dublin — capital of Ireland"))])
    lookup = await lookup_works_set_in(McpWikidataSource(toolset), "Dublin")
    assert lookup.status == "unavailable"
    assert "does not offer execute_sparql" in lookup.reason


# --- failure shapes: error, empty, malformed ----------------------------------


@pytest.mark.parametrize(
    "answer",
    [
        RuntimeError("connection reset"),
        {"error": "MCP tool execution failed: 403"},
        {"content": [{"type": "text", "text": "boom"}], "isError": True},
        _answer("SPARQL-QUERY: queryStr=...\njava.util.concurrent.ExecutionException: MalformedQueryException"),
        {"content": []},
        "not a dict",
    ],
    ids=["raises", "adk-error", "is-error", "blazegraph-error", "no-text", "not-a-dict"],
)
async def test_a_broken_answer_is_unavailable(answer):
    toolset = FakeToolset(
        [
            FakeTool("search_items", _answer("Q1761: Dublin — capital of Ireland")),
            FakeTool("execute_sparql", answer),
        ]
    )
    lookup = await lookup_works_set_in(McpWikidataSource(toolset), "Dublin", place_qid="Q1761")
    assert lookup.status == "unavailable"


async def test_a_search_answer_with_no_hit_lines_is_unavailable_not_not_found():
    """Non-blank text that holds no ``QID: label`` line is a changed or broken
    answer; reading it as zero hits would answer not_found (ai#329 round 1)."""
    toolset = FakeToolset([FakeTool("search_items", _answer("Search backend error: upstream timed out"))])
    lookup = await lookup_works_set_in(McpWikidataSource(toolset), "Dublin")
    assert lookup.status == "unavailable"


async def test_no_data_is_an_empty_answer_not_an_error():
    no_data = _answer("SPARQL query returned no data.\nRe-discover QIDs with search tools, then retry.")
    toolset = FakeToolset([FakeTool("search_items", _answer("")), FakeTool("execute_sparql", no_data)])
    lookup = await lookup_works_set_in(McpWikidataSource(toolset), "Dublin", place_qid="Q1761")
    assert lookup.status == "empty"


async def test_a_slow_server_is_cut_by_the_lookup_budget():
    async def slow(_args):
        await asyncio.sleep(5)

    class SlowTool(FakeTool):
        async def run_async(self, *, args, tool_context):
            await slow(args)

    toolset = FakeToolset([SlowTool("execute_sparql", None), FakeTool("search_items", _answer(""))])
    lookup = await lookup_works_set_in(McpWikidataSource(toolset), "Dublin", place_qid="Q1761", budget_seconds=0.05)
    assert lookup.status == "unavailable"


# --- the parsers --------------------------------------------------------------


def test_search_lines_become_hits():
    text = (FIXTURES / "lookup_dublin.json").read_text()
    search_text = next(c["text"] for c in json.loads(text) if c["tool"] == "search_items")
    hits = parse_mcp_search(search_text)
    dublin = next(h for h in hits if h["id"] == "Q1761")
    assert dublin == {"id": "Q1761", "label": "Dublin", "description": "capital and largest city of Ireland"}
    assert parse_mcp_search("not a hit\nQ0: nope\nQ5: human") == [{"id": "Q5", "label": "human", "description": ""}]


@pytest.mark.parametrize("text", ["", "  \n"], ids=["empty", "blank"])
def test_blank_search_text_is_no_hits(text):
    assert parse_mcp_search(text) == []


def test_search_text_with_no_hit_line_is_an_error():
    with pytest.raises(WikidataError):
        parse_mcp_search("No results.\nTry another query.")


def test_a_table_becomes_binding_rows():
    text = ';work;workLabel;authorLabel\n0;Q465360;"Title; with a semicolon";James Joyce\n1;Q759330;Q759330;\n'
    rows = parse_mcp_table(text)
    assert rows[0] == {
        "work": {"type": "uri", "value": E + "Q465360"},
        "workLabel": {"type": "literal", "value": "Title; with a semicolon"},
        "authorLabel": {"type": "literal", "value": "James Joyce"},
    }
    # A work with no English label is titled with its QID: still a literal,
    # so parse_works skips it as before. An empty cell is no binding at all.
    assert rows[1] == {
        "work": {"type": "uri", "value": E + "Q759330"},
        "workLabel": {"type": "literal", "value": "Q759330"},
    }


@pytest.mark.parametrize(
    "text",
    ["", "item;work\nQ1;Q2\n", ";\n", ";work;loc\n0;Q1\n"],
    ids=["empty", "no-index-column", "no-columns", "short-row"],
)
def test_a_table_that_is_not_one_is_an_error(text):
    with pytest.raises(WikidataError):
        parse_mcp_table(text)


# --- choosing the transport ---------------------------------------------------


def test_make_wikidata_source_picks_the_transport():
    assert isinstance(make_wikidata_source(), HttpWikidataSource)
    assert isinstance(make_wikidata_source("mcp"), McpWikidataSource)
    with pytest.raises(ValueError):
        make_wikidata_source("grpc")


async def test_aclose_closes_the_toolset():
    toolset, _ = _replaying("dublin")
    source = McpWikidataSource(toolset)
    await source.aclose()
    assert toolset.closed
