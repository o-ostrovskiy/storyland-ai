"""The article reader behind the place labels of films and series (storyland-ai-private#185)."""

import httpx
import pytest

import core.wikipedia as wikipedia
from core.wikipedia import ScreenTitle, WikipediaClient, WikipediaError, read_sections

ROME = ScreenTitle("series", "Rome", 2005)
ONCE = ScreenTitle("film", "Once", 2007)
WIKITEXT = """{{Infobox television|name=Rome|location={{hlist|Cinecittà|Rome}}}}
'''''Rome''''' is a [[Historical drama|historical]] series.<ref name="a">Filmed in [[Paris]].</ref><ref name="b"/>
[[File:Set.jpg|thumb|The [[Forum]] set in Madrid]]
== Production ==
<!-- filmed in Oslo -->
=== Filming ===
{| class="wikitable"
| filmed in Bonn
|}
It was filmed at [[Cinecittà|the Cinecittà studios]] in Rome.&nbsp;
<gallery>
File:Gate.jpg|Gate, Kyoto
</gallery>
== Notes ==
[[Category:2005 American television series debuts]]
"""


def _page(title, text=None, **fields):
    return {"title": title, **({"revisions": [{"slots": {"main": {"content": text}}}]} if text is not None else {}), **fields}


class Server:
    """Answers the two requests, and keeps what was asked."""

    def __init__(self, names, texts, redirects=()):
        self.names, self.texts, self.redirects, self.asked = names, texts, dict(redirects), []

    def __call__(self, request):
        form = dict(httpx.QueryParams(request.content.decode()))
        titles = form["titles"].split("|")
        self.asked.append((form["prop"], titles))
        if form["prop"] == "revisions":
            return httpx.Response(200, json={"query": {"pages": [_page(t, self.texts[t]) for t in titles]}})
        reached = {self.redirects.get(t, t) for t in titles}
        pages = [_page(t, **self.names[t]) if t in self.names else _page(t, missing=True) for t in sorted(reached)]
        return httpx.Response(200, json={"query": {
            "redirects": [{"from": a, "to": b} for a, b in self.redirects.items() if a in titles], "pages": pages}})


def _client(handler):
    return WikipediaClient(httpx.AsyncClient(transport=httpx.MockTransport(handler)))


def test_only_the_running_text_is_read():
    assert read_sections(WIKITEXT) == [
        ("", "⟦Rome⟧ is a historical series."),
        ("Production > Filming", "It was filmed at the Cinecittà studios in Rome."),
    ]


async def test_all_titles_of_a_place_take_two_requests():
    server = Server(
        {"Rome": {"description": "Capital of Italy"}, "Rome (TV series)": {"description": "Television series"},
         "Once (film)": {"description": "2007 film by John Carney"},
         "Once": {"pageprops": {"disambiguation": ""}}},
        {"Rome (TV series)": WIKITEXT, "Once (film)": "A busker.\n[[Category:2007 films]]"},
    )
    found = await _client(server).fetch_articles([ROME, ONCE])
    assert {t: a.page for t, a in found.items()} == {ROME: "Rome (TV series)", ONCE: "Once (film)"}
    assert [prop for prop, _ in server.asked] == ["description|pageprops", "revisions"]
    assert server.asked[1][1] == ["Rome (TV series)", "Once (film)"], "neither the city nor the disambiguation page"


async def test_a_redirect_is_followed():
    server = Server({"L'Auberge espagnole": {"description": "2002 film"}}, {"L'Auberge espagnole": "X.\n[[Category:2002 films]]"},
                    {"The Spanish Apartment": "L'Auberge espagnole"})
    wanted = ScreenTitle("film", "The Spanish Apartment", 2002)
    assert (await _client(server).fetch_articles([wanted]))[wanted].page == "L'Auberge espagnole"


@pytest.mark.parametrize("category", ["1995 films", "2007 American television series debuts", "Films set in Dublin"])
async def test_a_namesake_of_another_year_or_kind_is_not_the_article(category):
    server = Server({"Once (film)": {"description": "film"}}, {"Once (film)": f"X.\n[[Category:{category}]]"})
    assert await _client(server).fetch_articles([ONCE]) == {}


async def test_no_page_at_all_is_an_answer():
    server = Server({}, {})
    assert await _client(server).fetch_articles([ONCE]) == {}
    assert len(server.asked) == 1


async def test_a_title_cannot_ask_for_another_page():
    server = Server({}, {})
    assert await _client(server).fetch_articles([ScreenTitle("film", "Once|Paris", 2007)]) == {}
    assert server.asked == []


@pytest.mark.parametrize("answer", [
    httpx.Response(500),
    httpx.Response(200, json={}),
    httpx.Response(200, json={"query": {"pages": []}}),
    httpx.Response(200, json={"query": {"pages": [{"pageid": 1}]}}),
    httpx.Response(200, json=[1]),
    httpx.Response(200, text="<html>"),
    httpx.ReadTimeout("slow"),
], ids=["error", "empty", "no pages", "no titles", "a list", "not json", "timeout"])
async def test_an_answer_that_cannot_be_read_is_an_error_and_never_no_article(monkeypatch, answer):
    monkeypatch.setattr(wikipedia, "_RETRY_WAIT_SECONDS", 0)

    def handler(request):
        if isinstance(answer, Exception):
            raise answer
        return answer

    with pytest.raises(WikipediaError):
        await _client(handler).fetch_articles([ONCE])


async def test_one_unread_page_among_read_ones_is_an_error_too():
    """Without it, "Rome" would count as a title that has no article, and "no film here" would be saved."""
    names = {"Rome (TV series)": {"description": "Television series"}, "Once (film)": {"description": "2007 film"}}
    server = Server(names, {"Rome (TV series)": "", "Once (film)": "A busker.\n[[Category:2007 films]]"})
    with pytest.raises(WikipediaError):
        await _client(server).fetch_articles([ROME, ONCE])


def test_italics_are_marked_and_bold_is_not():
    text = "'''Bold''' and ''The Girl's Day'' and '''''Both'''''."
    assert read_sections(text) == [("", "Bold and ⟦The Girl's Day⟧ and ⟦Both⟧.")]


async def test_pages_without_text_are_an_error():
    server = Server({"Once (film)": {"description": "film"}}, {"Once (film)": ""})
    with pytest.raises(WikipediaError):
        await _client(server).fetch_articles([ONCE])


@pytest.mark.parametrize("retry_after,requests", [("0", 2), ("43", 1)])
async def test_a_throttled_request_waits_as_asked_or_gives_up(retry_after, requests):
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(429, headers={"Retry-After": retry_after})

    with pytest.raises(WikipediaError):
        await _client(handler).fetch_articles([ONCE])
    assert len(seen) == requests
