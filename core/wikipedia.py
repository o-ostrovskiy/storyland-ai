"""The English Wikipedia article of a film or series, as an outside source for its place labels
(storyland-ai-private#185).

The researcher writes its own SET and FILMED lines, so its text cannot prove them. The article can:
``core.place_stories`` keeps a label only when a sentence of the article says so.

``fetch_articles`` takes all titles of one place at once and sends two requests, whatever their
number (Wikipedia throttles a client that reads page by page: seen on 2026-12-25):

1. which of the usual page names exist ("Rome", "Rome (TV series)", "Rome (2005 TV series)" …);
2. the text of those that can be a film or series.

A page counts as the title's article only when its own categories give the same kind and year
("1967 films", "2005 American television series debuts"), so a namesake proves nothing.

Italics stay marked (``⟦Skyfall⟧``), because a title in a sentence says which work it speaks of.

A title without an article is missing from the answer. When Wikipedia itself cannot be read (an
error, a timeout, an empty or malformed body), ``WikipediaError`` is raised: that is "couldn't
check", never "no article".
"""

from __future__ import annotations

import asyncio
import re
from typing import Any, Dict, Iterable, List, NamedTuple, Optional, Tuple

import httpx

from common.logging import get_logger

logger = get_logger("storyland.core.wikipedia")

API_URL = "https://en.wikipedia.org/w/api.php"
# Wikimedia's User-Agent policy: name the tool and how to reach its operator.
USER_AGENT = "StorylandBot/1.0 (https://mystoryland.ai; film and series place check)"
REQUEST_TIMEOUT_SECONDS = 10.0
# A throttled or failed request is tried once more, after what Wikipedia asks for, up to this.
_MAX_RETRY_WAIT_SECONDS = 10.0
_RETRY_WAIT_SECONDS = 1.0
# The API answers for at most 50 page names in one request.
_MAX_TITLES = 50
# Pages read for one title: the best two of its possible names.
_PAGES_PER_TITLE = 2


class WikipediaError(Exception):
    """Wikipedia could not be read."""


class ScreenTitle(NamedTuple):
    kind: str  # "film" or "series"
    title: str
    year: int


class Section(NamedTuple):
    heading: str  # with the headings above it: "Production > Filming"; "" for the lead
    text: str


class Article(NamedTuple):
    page: str
    sections: List[Section]


# --- reading a page ---------------------------------------------------------------------

_HEADING = re.compile(r"^(={2,6})\s*(.*?)\s*\1\s*$")
_FILM_YEAR = re.compile(r"\[\[Category:\s*(\d{4})\b[^\]|]*\bfilms\b", re.IGNORECASE)
_SERIES_YEAR = re.compile(r"\[\[Category:\s*(\d{4})\b[^\]|]*\b(?:debuts|miniseries)\b", re.IGNORECASE)
_SCREEN_WORD = re.compile(r"film|movie|series|sitcom|drama|television|comedy|thriller|\btv\b|\bshow\b", re.IGNORECASE)
# File captions and galleries describe pictures, not the film.
_FILE_LINE = re.compile(r"^\s*(?:File|Image):.*$", re.IGNORECASE | re.MULTILINE)


def _plain(wikitext: str) -> str:
    """The running text of a page: no references, templates, tables, pictures or markup."""
    text = re.sub(r"<!--.*?-->", "", wikitext, flags=re.DOTALL)
    text = re.sub(r"<ref[^>]*/>", "", text)
    text = re.sub(r"<(ref|gallery|math)\b[^>]*>.*?</\1>", "", text, flags=re.DOTALL)
    previous = None
    while previous != text:  # innermost first
        previous, text = text, re.sub(r"\{\{[^{}]*\}\}", "", text)
    text = re.sub(r"\{\|.*?\n\|\}", "", text, flags=re.DOTALL)
    text = re.sub(r"\[\[(?:File|Image|Category):(?:[^\[\]]|\[\[[^\[\]]*\]\])*\]\]", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\[\[(?:[^\[\]|]*\|)?([^\[\]]*)\]\]", r"\1", text)
    text = re.sub(r"\[https?://\S+\s*([^\]]*)\]", r"\1", text)
    # Italics are titles: "⟦The Girl with the Dragon Tattoo⟧". The reader of the sentence needs to know.
    text = re.sub(r"(?<!')(?:'{5}|'{2})(?!')([^'\n]+(?:'[^'\n]+)*)(?:'{5}|'{2})(?!')", r"⟦\1⟧", text)
    text = re.sub(r"'{2,}|<[^<>]+>", "", text).replace("&nbsp;", " ").replace("&ndash;", "–")
    return _FILE_LINE.sub("", text)


def read_sections(wikitext: str) -> List[Section]:
    sections: List[Section] = []
    path: List[Tuple[int, str]] = []
    lines: List[str] = []

    def close() -> None:
        text = "\n".join(lines).strip()
        if text:
            sections.append(Section(" > ".join(name for _, name in path), text))
        lines.clear()

    for line in _plain(wikitext).splitlines():
        heading = _HEADING.match(line)
        if heading is None:
            lines.append(line)
            continue
        close()
        depth = len(heading[1])
        path = [(d, name) for d, name in path if d < depth] + [(depth, heading[2])]
    close()
    return sections


def _is_about(wikitext: str, wanted: ScreenTitle) -> bool:
    """True when the page's categories give the title's kind and its year. Release years differ
    by one between countries and festivals."""
    years = (_FILM_YEAR if wanted.kind == "film" else _SERIES_YEAR).findall(wikitext)
    return any(abs(int(year) - wanted.year) <= 1 for year in years)


# --- finding the page -------------------------------------------------------------------


def _page_names(wanted: ScreenTitle) -> List[str]:
    """The names Wikipedia gives to a page about this title, the most exact first."""
    title = " ".join(wanted.title.split())
    if not title or len(title) > 200 or re.search(r"[|#<>\[\]{}]", title):
        return []  # not a possible page name, and "|" would add another page to the request
    if wanted.kind == "film":
        suffixes = [f" ({wanted.year} film)", " (film)", ""]
    else:
        suffixes = [f" ({wanted.year} TV series)", " (TV series)", " (miniseries)", ""]
    return [title + suffix for suffix in suffixes]


def _pages(body: Any) -> Tuple[Dict[str, dict], Dict[str, str]]:
    """The answer's pages by name, and which name leads to which (spelling, redirects)."""
    query = body.get("query") if isinstance(body, dict) else None
    pages = query.get("pages") if isinstance(query, dict) else None
    if not isinstance(pages, list) or not pages:
        # Each name we ask about comes back, if only as "missing": no pages is no answer.
        raise WikipediaError("the answer has no pages")
    leads: Dict[str, str] = {}
    for step in ("normalized", "redirects"):
        for item in query.get(step) or []:
            if isinstance(item, dict) and isinstance(item.get("from"), str) and isinstance(item.get("to"), str):
                leads[item["from"]] = item["to"]
    named = {p["title"]: p for p in pages if isinstance(p, dict) and isinstance(p.get("title"), str)}
    if not named:
        raise WikipediaError("the answer's pages have no titles")
    return named, leads


def _text(page: dict) -> Optional[str]:
    try:
        text = page["revisions"][0]["slots"]["main"]["content"]
    except (KeyError, IndexError, TypeError):
        return None
    return text if isinstance(text, str) and text.strip() else None


class WikipediaClient:
    def __init__(self, client: Optional[httpx.AsyncClient] = None) -> None:
        self._client = client

    def _http(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                headers={"User-Agent": USER_AGENT}, timeout=REQUEST_TIMEOUT_SECONDS
            )
        return self._client

    async def _query(self, names: List[str], **params: str) -> Any:
        form = {
            "action": "query", "format": "json", "formatversion": "2", "redirects": "1",
            "titles": "|".join(names), **params,
        }
        for last in (False, True):
            wait = _RETRY_WAIT_SECONDS
            try:
                # POST: fifty names can be longer than a URL may be.
                response = await self._http().post(API_URL, data=form)
                if response.status_code == 429:
                    asked = response.headers.get("Retry-After", "")
                    wait = float(asked) if asked.isdigit() else wait
                response.raise_for_status()
                return response.json()
            except (httpx.HTTPError, ValueError) as exc:
                if last or wait > _MAX_RETRY_WAIT_SECONDS:
                    raise WikipediaError(f"request failed: {type(exc).__name__}") from exc
                await asyncio.sleep(wait)

    async def fetch_articles(self, titles: Iterable[ScreenTitle]) -> Dict[ScreenTitle, Article]:
        """The article of each title that has one. Raises ``WikipediaError``."""
        names = {wanted: _page_names(wanted) for wanted in titles}
        asked = list(dict.fromkeys(name for group in names.values() for name in group))
        if not asked:
            return {}
        known: Dict[str, dict] = {}
        leads: Dict[str, str] = {}
        for start in range(0, len(asked), _MAX_TITLES):
            pages, more = _pages(await self._query(
                asked[start:start + _MAX_TITLES], prop="description|pageprops", ppprop="disambiguation"
            ))
            known.update(pages)
            leads.update(more)

        def page_for(name: str) -> Optional[str]:
            """The page a name leads to, when it can be a film or series."""
            for _ in range(3):  # spelling, then a redirect
                name = leads.get(name, name)
            page = known.get(name)
            if page is None or page.get("missing") or page.get("invalid"):
                return None
            about = f"{name} {page.get('description') or ''}"
            if "disambiguation" in (page.get("pageprops") or {}):
                return None
            return name if _SCREEN_WORD.search(about) or not page.get("description") else None

        chosen = {
            wanted: list(dict.fromkeys(p for p in map(page_for, group) if p))[:_PAGES_PER_TITLE]
            for wanted, group in names.items()
        }
        needed = list(dict.fromkeys(page for group in chosen.values() for page in group))
        if not needed:
            return {}
        texts: Dict[str, str] = {}
        for start in range(0, len(needed), _MAX_TITLES):
            batch = needed[start:start + _MAX_TITLES]
            pages, _ = _pages(await self._query(batch, prop="revisions", rvprop="content", rvslots="main"))
            texts.update({name: text for name, page in pages.items() if (text := _text(page))})
            # A page that exists and came back without its text is unread, not a title without an article.
            unread = [name for name in batch if name not in texts]
            if unread:
                raise WikipediaError(f"no text for {len(unread)} of {len(batch)} pages")
        found: Dict[ScreenTitle, Article] = {}
        for wanted, group in chosen.items():
            page = next((p for p in group if p in texts and _is_about(texts[p], wanted)), None)
            if page is not None:
                found[wanted] = Article(page, read_sections(texts[page]))
        logger.info("wikipedia_articles_read", asked=len(names), found=len(found))
        return found
