"""Search-grounding receipts from a grounded model response.

The researcher prompts tell the model to search, but a response answered from
memory looks the same as a searched one. ``extract_search_metadata`` returns
None when a response involved no search, and the caller logs that.

Gemini reports a search on one of two channels, depending on the request
config, so both must be read:

* Default (built-in ``google_search``, no function declarations) ->
  ``grounding_metadata``: the queries run (``web_search_queries``) and the
  pages drawn on (``grounding_chunks[].web``).
* With ``tool_config.include_server_side_tool_invocations`` -> explicit
  ``tool_call`` / ``tool_response`` parts on the response content, and
  ``grounding_metadata`` is None.

The Gemini API requires that flag for a built-in tool beside any function
declaration (400 INVALID_ARGUMENT without it), and ADK injects a
``set_model_response`` declaration into every agent that has both ``tools``
and ``output_schema``. Any such agent reports only on the second channel.

The tool-call channel yields queries but no sources: ``tool_response`` carries
only Google's ``search_suggestions`` chip markup, not the pages. A
queries-only ``SearchMetadata`` is therefore a normal, fully grounded result.

The module imports neither ``google.genai`` nor ADK, so it can be tested
against SimpleNamespace fakes. Every read uses ``getattr`` with a default
because these are pydantic declared fields: the attribute always exists and
only the value is missing.

It lives in ``common/`` and not ``core/`` because ``plugins.langfuse_plugin``
calls it, and ``core/__init__`` imports the executor, which imports the
plugin: a ``core`` home would be a circular import.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple
from urllib.parse import urlparse


#: ``LlmResponse.custom_metadata`` key on a researcher's answer replayed from
#: the research store (ADR #52): its receipts are real, but no query was sent
#: to Google in this run.
RESEARCH_REUSED = "storyland_research_reused"

#: ``LlmResponse.custom_metadata`` key on the answer of a researcher that was asked
#: a second time (agents/search_retry.py): "searched", "still_unsearched" or "failed".
SEARCH_RETRY = "storyland_search_retry"


def search_retry_status(response: object) -> Optional[str]:
    """How the second request ended, or None when there was none."""
    metadata = getattr(response, "custom_metadata", None)
    return metadata.get(SEARCH_RETRY) if isinstance(metadata, dict) else None


def is_reused_research(response: object) -> bool:
    """True when ``response`` is saved research, not a live model answer."""
    metadata = getattr(response, "custom_metadata", None)
    return isinstance(metadata, dict) and metadata.get(RESEARCH_REUSED) is True


@dataclass(frozen=True)
class SearchSource:
    """One web page the model cited as evidence."""

    title: str
    uri: str

    @property
    def host(self) -> str:
        """Hostname of ``uri`` ('' when unparseable).

        Gemini returns redirect URIs under a vertexaisearch host, not the
        publisher's own domain, so this does not say which publisher it was.
        """
        try:
            return urlparse(self.uri).hostname or ""
        except ValueError:
            return ""


@dataclass(frozen=True)
class SearchMetadata:
    """The search receipts for a single model response."""

    queries: Tuple[str, ...]
    sources: Tuple[SearchSource, ...]

    def hosts(self) -> Tuple[str, ...]:
        """Distinct source hostnames, order-preserved.

        Logs take these instead of full URIs, which are long.
        """
        seen: list[str] = []
        for source in self.sources:
            host = source.host
            if host and host not in seen:
                seen.append(host)
        return tuple(seen)


def _get(obj: object, key: str) -> object:
    """Read ``key`` off an object or a mapping; None when absent or unset."""
    if isinstance(obj, dict):
        return obj.get(key)
    return getattr(obj, key, None)


def _clean_queries(raw: object) -> Tuple[str, ...]:
    """Non-empty query strings, deduped with order preserved."""
    if not isinstance(raw, (list, tuple)):
        return ()
    out: list[str] = []
    for item in raw:
        if not isinstance(item, str):
            continue
        query = item.strip()
        if query and query not in out:
            out.append(query)
    return tuple(out)


def _clean_sources(raw: object) -> Tuple[SearchSource, ...]:
    """Web sources from grounding chunks, deduped by URI, order preserved.

    A chunk with no ``web`` block is skipped: ``GroundingChunk`` also covers
    maps and retrieved-context variants, and only the web one is a citable
    page. A web block with no ``uri`` is skipped too, because a title alone
    cannot be linked or verified.
    """
    if not isinstance(raw, (list, tuple)):
        return ()
    out: list[SearchSource] = []
    seen: set[str] = set()
    for chunk in raw:
        web = _get(chunk, "web")
        if web is None:
            continue
        uri = _get(web, "uri")
        if not isinstance(uri, str) or not uri.strip():
            continue
        uri = uri.strip()
        if uri in seen:
            continue
        seen.add(uri)
        title = _get(web, "title")
        out.append(
            SearchSource(
                title=title.strip() if isinstance(title, str) else "",
                uri=uri,
            )
        )
    return tuple(out)


def _clean_tool_call_queries(content: object) -> Tuple[str, ...]:
    """Search queries from server-side tool-call parts, order preserved.

    This is the second reporting channel (see the module docstring).

    Parts are matched on the tool type: a response may mix search calls with
    ordinary function calls (``set_model_response`` is one), and only
    ``GOOGLE_SEARCH*`` types are a web search. The check is a substring on
    ``str(...)`` because the value is an enum whose member name Google may
    change.
    """
    parts = _get(content, "parts")
    if not isinstance(parts, (list, tuple)):
        return ()
    out: list[str] = []
    for part in parts:
        tool_call = _get(part, "tool_call")
        if tool_call is None:
            continue
        if "GOOGLE_SEARCH" not in str(_get(tool_call, "tool_type") or "").upper():
            continue
        args = _get(tool_call, "args")
        for query in _clean_queries(_get(args, "queries")):
            if query not in out:
                out.append(query)
    return tuple(out)


def extract_search_metadata(response: object) -> Optional[SearchMetadata]:
    """Pull search receipts off a model response, from either channel.

    Returns None when the response has no queries and no web sources on
    either channel. That None means "this response did not search", and
    callers log it.

    Never raises: this runs on every model response, and a shape change must
    not fail a user's request.
    """
    try:
        metadata = _get(response, "grounding_metadata")
        # ``_get`` tolerates a None metadata block, so no early return here:
        # a response with no metadata may still carry tool-call receipts.
        queries = _clean_queries(_get(metadata, "web_search_queries"))
        sources = _clean_sources(_get(metadata, "grounding_chunks"))
        tool_queries = _clean_tool_call_queries(_get(response, "content"))
        merged = queries + tuple(q for q in tool_queries if q not in queries)
        if not merged and not sources:
            return None
        return SearchMetadata(queries=merged, sources=sources)
    except Exception:  # pragma: no cover - defensive, shape changes only
        return None


def cited_passages(response: object) -> list[str]:
    """The passages of a grounded answer that Gemini ties to a page
    (``grounding_supports[].segment.text``); [] on the tool-call channel."""
    supports = getattr(getattr(response, "grounding_metadata", None), "grounding_supports", None) or []
    texts = (getattr(getattr(s, "segment", None), "text", None) for s in supports)
    return [t for t in texts if isinstance(t, str) and t]
