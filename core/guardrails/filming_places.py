"""A place where only a screen adaptation was shot is never shown as a place of the book (storyland-ai-private#85).

The journey for The Master and Margarita had St. Petersburg in it: the 2005 series was
filmed there, and the novel never goes there. Such stops stay (Olga, 2026-11-17, the
design of storyland-web#726: keep and label). The label that the site reads is the
stop's ``type``, ``filming_location``.

``label_filming_only_stops`` makes a stop filming-only when one of these is sure:

* the landmark research labels this very place ``filmed_only``;
* the composer itself typed it ``filming_location``, and no research ties the place to
  the book or the author;
* its own text says that it was used for filming and says nothing else
  (``_says_only_filmed``), and no research ties the place to the book or the author.
  Liberty Park in The Stand (ai-private#170): the research knew the filming city and not
  the park, so no label could help.

Such a stop is never ``literal`` or ``historical`` and has no ``book_hook`` (the page
shows that line as "In the book").

**What a filming-only city may hold** (the rule of the prompt, this guard and the eval):

* filming-only stops, as above; and
* any other stop that claims nothing for the book (``claims_the_book``). It keeps its
  type, because nothing says that a scene was shot at that very spot;
* its overview says that the city was filmed. When it does not, the research's own
  sentence about the city follows it.

``name_filming_only_cities`` does the same for the region options: a highlight that names
a filming-only city must say that it was filmed there. It uses the research's own
sentence about that city, so no new text is made up here.

A place of the book or the author that the composer typed ``filming_location`` gets the
type ``landmark``: a scene was shot there too, and ``filming_scene`` still says so.

Books only; films and series have ``screen_claims.py``. No stop, city or region is
removed, and no claim is ever made stronger. Research from a researcher that did not
search is no evidence against a place, but it still protects one.
"""

from __future__ import annotations

import re
from typing import Iterable, List, Optional, Set, Tuple

from common.logging import get_logger
from core.guardrails.region_cities import _entries, as_data, holds, strings, words
from core.guardrails.screen_claims import _FILMING_TEXT, _stops
from core.guardrails.written_here import split_sentences
from core.route_backfill import _GENERIC, _STOPWORDS, _city_key, _same_city, names_match
from models.place_key import resolve_country_name

logger = get_logger("storyland.guardrails.filming_places")

FILMING_TYPE = "filming_location"
FILMED_ONLY = "filmed_only"
_STRONG = ("literal", "historical")
_WEAKEST = "vibe"
#: Labels that say nothing for the book's claim on a place.
_NO_TIE = frozenset({FILMED_ONLY, "mood_only", "suggested for atmosphere", ""})
_SAYS_FILMED = re.compile(
    r"\b(?:film(?:s|ed|ing)?|movies?|miniseries|series|adaptations?|screen|shot|shoot(?:ing)?|cinema|television|tv)\b",
    re.IGNORECASE,
)

#: The place was used to shoot. "Costumes used in the filming" is a museum, not a set.
_USED_TO_FILM = re.compile(
    _FILMING_TEXT.pattern
    + r"|\bto\s+(?:film|shoot)\b"
    r"|\bprovided\s+(?:the\s+)?(?:locations?|settings?|backdrops?)\s+for\s+(?:the\s+)?(?:production|film|movie|series|scenes?)\b",
    re.IGNORECASE,
)
#: Surely a film or series. Alone, "a series of meetings" and "he was shot here" are the story.
_ON_SCREEN = re.compile(
    r"\b(?:film(?:s|ed|ing)?|movies?|miniseries|cinema(?:tic)?|television|tv|adaptations?)\b", re.IGNORECASE
)
#: "the television version of the story" names the adaptation, not the book.
_ADAPTATION_OF = re.compile(
    r"\b(?:versions?|adaptations?)\s+of\s+(?:the|this|his|her)\s+(?:story|novel|book|memoir|play|tale)\b", re.IGNORECASE
)
#: With one of these the sentence may also say something for the book or the author.
_SAYS_MORE = re.compile(
    r"\b(?:novels?|books?|stor(?:y|ies)|memoirs?|chapters?|authors?|writers?|wrote|written|models?|inspir\w+|"
    r"lives?|lived|home|museums?|exhibits?|displays?|costumes?|props?|studios?)\b",
    re.IGNORECASE,
)

#: Filming has to be all that the sentence says of the place. It starts with the place or
#: the crew at work ("This park", "Film crews used"), nothing joins a second statement to
#: it, and "where" may only tell which scene was shot.
_STARTS_WITH_THE_PLACE = re.compile(
    r"^(?:(?:this|these|the|its)\b|[^,;:]*\bused\s+(?:this|these|the)\b)", re.IGNORECASE
)
_JOINED_BEFORE = re.compile(r"[,;:—–]|\b(?:where|when|who|which|that|while|and|but|also)\b", re.IGNORECASE)
_JOINED_AFTER = re.compile(
    r"[;:—–]|\balso\b|,\s*(?:and|but|while|where|which)\b|(?<!scene\s)(?<!scenes\s)(?<!sequence\s)(?<!sequences\s)\bwhere\b"
    r"|\b(?:and|but|while|as\s+well\s+as)\s+(?:is|was|are|were|has|had|serves?|served|remains?|marks?|it|he|she|they|where)\b",
    re.IGNORECASE,
)

#: "Never used as a filming location", "was considered", "may have been": no evidence that it was.
_NOT_SURELY = re.compile(
    r"\b(?:not|never|no|nor|neither|cannot|without|nearly|almost|instead|rather|may|might|could|would|should|perhaps|possibly|"
    r"probably|likely|reportedly|allegedly|supposedly|rumou?red|believed|thought|said|claimed|planned|proposed|considered|"
    r"intended|meant|hoped|wanted|rejected|refused|declined|denied|scouted|mistaken(?:ly)?)\b|n['’]t\b",
    re.IGNORECASE,
)


def _label(value: object) -> str:
    return str(value or "").strip().lower()


def _filled(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def claims_the_book(stop: dict) -> bool:
    """Does the stop say that the book or its author was here? The page prints a
    ``book_hook`` on a filming location under "In the book" too."""
    return stop.get("match_type") in _STRONG or (_is_filming(stop) and _filled(stop.get("book_hook")))


def says_filmed(text: object) -> bool:
    return isinstance(text, str) and bool(_SAYS_FILMED.search(text))


def _says_only_filming(sentence: str) -> bool:
    cue = _USED_TO_FILM.search(sentence)
    return bool(
        cue
        and _ON_SCREEN.search(sentence)
        and not _NOT_SURELY.search(sentence)
        and not _SAYS_MORE.search(_ADAPTATION_OF.sub(" ", sentence))
        and _STARTS_WITH_THE_PLACE.search(sentence)
        and not _JOINED_BEFORE.search(sentence[: cue.start()])
        and not _JOINED_AFTER.search(sentence[cue.end():])
    )


def _says_only_filmed(text: object) -> bool:
    """Is every sentence of the text about shooting at the place, and none about the book?

    Each must name the film or series: "These moors provided the setting for the isolation
    Jane Eyre feels" is about the book. When a sentence may say more, it is not sure.
    """
    sentences = split_sentences(text) if isinstance(text, str) else []
    return bool(sentences) and all(_says_only_filming(s) for s in sentences)


def _is_filming(stop: dict) -> bool:
    return re.sub(r"[\s_-]+", "_", _label(stop.get("type"))) == FILMING_TYPE


def _is_city(a: object, b: object) -> bool:
    """The same city, surely: ``_same_city`` also takes York for New York."""
    return bool(_city_key(a)) and _city_key(a) == _city_key(b)


def _is_place(a: object, b: object, ignore: Iterable[str]) -> bool:
    """The same place, surely. ``names_match`` ignores the kind of place, so to it Palazzo
    Vecchio is Ponte Vecchio: right for protecting a stop, too loose for weakening one."""
    one, other = (set(words(re.sub(r"\([^)]*\)", " ", str(x or "")))) - _STOPWORDS for x in (a, b))
    shorter = min(one, other, key=len)
    return (one <= other or other <= one) and bool(shorter - _GENERIC - {w for i in ignore for w in words(i)})


def _parts(*texts: object) -> List[str]:
    """"Universal City (Los Angeles), USA" -> Universal City, Los Angeles, USA."""
    return [p for t in texts if isinstance(t, str) for p in re.split(r"[,;/()]", t) if p.strip()]


def _is_there(stop: dict, town: object, place: dict) -> bool:
    """Does the researched ``place`` stand where the stop stands? London and Manchester
    both have a Victoria Station (Codex on ai#401).

    The town above the stop is one that the place names, or the stop's address names the
    place's own town. A place outside any town is known by its region and its address. The
    country never counts. When nothing says so, it is not sure, and the caller leaves the
    stop as it is.
    """
    own = _parts(place.get("city"))[:1] or [
        p for p in _parts(place.get("region"), place.get("address"))
        if resolve_country_name(p.strip()) is None
    ]
    return any(_is_city(town, part) for part in _parts(place.get("city"), place.get("region"), place.get("address"))) or any(
        _is_city(part, name) for part in _parts(stop.get("address")) for name in own
    )


def _places(payloads: Iterable[object], field: str) -> List[dict]:
    return [e for p in payloads for e in _entries(p, field)]


def _is_named_in(city: object, texts: Iterable[str]) -> bool:
    name = words(city)
    return bool(name) and any(holds(words(t), name) for t in texts)


def filming_only_cities(payloads: Iterable[object]) -> List[dict]:
    """The researched cities whose only link to the book is filming.

    The city list says so, and nothing else in the research disagrees: no place of the
    book or the author is there, and the book's own locations do not name it.
    """
    payloads = list(payloads)
    tied = [m.get("city") for m in _places(payloads, "landmarks") if _label(m.get("landmark_type")) not in _NO_TIE]
    tied += [s.get("city") for s in _places(payloads, "author_sites")]
    settings: List[str] = []
    for payload in payloads:
        data = as_data(payload)
        if isinstance(data, dict):
            settings += [t for t in strings(data.get("primary_locations") or [])]
    return [
        city for city in _places(payloads, "cities")
        if _label(city.get("city_role")) == FILMED_ONLY and words(city.get("name"))
        and not any(_same_city(city["name"], other) for other in tied)
        and not _is_named_in(city["name"], settings)
    ]


def label_filming_only_stops(
    holder: Optional[dict],
    payloads: Iterable[object],
    unverified: Iterable[object] = (),
    author: str = "",
    stops_path: str = "itinerary",
) -> Optional[dict]:
    """Type and weaken the filming-only stops of a book journey. Mutates and returns ``holder``.

    ``payloads`` is the searched research, ``unverified`` what a researcher wrote
    without a search.
    """
    if not isinstance(holder, dict):
        return holder
    payloads, every = list(payloads), [*payloads, *unverified]
    filmed = [m for m in _places(payloads, "landmarks") if _label(m.get("landmark_type")) == FILMED_ONLY]
    own = [m for m in _places(every, "landmarks") if _label(m.get("landmark_type")) not in _NO_TIE]
    own += _places(every, "author_sites")
    # A place with no label, whose research line does not speak of filming: not sure.
    unclear = [
        m for m in _places(every, "landmarks")
        if _label(m.get("landmark_type")) in _NO_TIE - {FILMED_ONLY} and not says_filmed(m.get("connection"))
    ]
    filming = filming_only_cities(payloads)
    cities = [c.get("name") for c in filming]
    for city in holder.get("cities") or []:
        known = next((c for c in filming if isinstance(city, dict) and _is_city(city.get("name"), c["name"])), None)
        if known and not says_filmed(city.get("overview")) and says_filmed(known.get("relevance")):
            city["overview"] = f"{(city.get('overview') or '').strip()} {known['relevance'].strip()}".strip()
    city_of = {
        id(stop): city.get("name")
        for city in holder.get("cities") or [] if isinstance(city, dict)
        for stop in city.get("stops") or []
    }
    typed, weakened, corrected = [], [], []
    for stop in _stops(holder, stops_path):
        town = city_of.get(id(stop), holder.get("parent_city"))
        # "Oxford" in two names is the town they share, not the place.
        ignore = (*author.split(), *str(town or "").split())

        if any(names_match(stop.get("name"), place.get("name"), ignore) for place in own):
            # The site prints "Filmed here" by the type alone, also over "In the book".
            if _is_filming(stop) and any(
                _is_place(stop.get("name"), place.get("name"), ignore) and _is_there(stop, town, place) for place in own
            ):
                stop["type"] = "landmark"
                corrected.append(stop.get("name"))
            continue
        researched = next(
            (m for m in filmed if _is_place(stop.get("name"), m.get("name"), ignore) and _is_there(stop, town, m)), None
        )
        is_typed = _is_filming(stop)
        in_filming_city = any(_is_city(town, name) for name in cities)
        says_so = _says_only_filmed(stop.get("reason")) and not any(
            names_match(stop.get("name"), m.get("name"), ignore) for m in unclear
        )
        if researched is None and not is_typed and not in_filming_city and not says_so:
            continue
        if researched is not None or is_typed or says_so or _FILMING_TEXT.search(str(stop.get("reason") or "")):
            if stop.get("type") != FILMING_TYPE:
                stop["type"] = FILMING_TYPE
                typed.append(stop.get("name"))
            if researched is not None and not _filled(stop.get("filming_scene")) and _filled(researched.get("connection")):
                stop["filming_scene"] = researched["connection"].strip()
        strong = stop.get("match_type") in _STRONG
        if strong:
            stop["match_type"] = _WEAKEST
            stop["grounding_source"] = None
            weakened.append(stop.get("name"))
        if stop.get("book_hook") is not None and (strong or stop.get("type") == FILMING_TYPE):
            stop["book_hook"] = None
    if typed or weakened or corrected:
        logger.info("filming_only_stops_labeled", typed=typed, weakened=weakened, places_of_the_book=corrected)
    return holder


def stops_shot_where_they_happen(itinerary: Optional[dict], landmark_discovery: object) -> List[dict]:
    """A film's stops that the research labels ``filmed_and_set`` (ai-private#129).

    The café where Amélie works is a place of the story and a filming place. Its text may
    say so, and that is no reason to take the first claim away
    (``screen_claims.demote_set_here_described_as_filming``).
    """
    both = [m for m in _entries(landmark_discovery, "landmarks") if _label(m.get("landmark_type")) == "filmed_and_set"]
    found = []
    for city in (itinerary or {}).get("cities") or [] if both else []:
        town = str(city.get("name") or "") if isinstance(city, dict) else ""
        for stop in city.get("stops") or [] if isinstance(city, dict) else []:
            if isinstance(stop, dict) and any(
                _is_place(stop.get("name"), m.get("name"), town.split()) and _is_there(stop, town, m) for m in both
            ):
                found.append(stop)
    return found


def mood_stops_to_keep(itinerary: Optional[dict], landmark_discovery: object) -> List[dict]:
    """A film's stops without a claim that may stay (ai-private#113): places that the
    research labels ``mood_only``, at most two, in a city that has one or two stops with a
    claim. They claim nothing. Every other unclaimed stop is dropped as before
    (``screen_claims.drop_unclaimed_screen_stops``)."""
    moods = [m for m in _entries(landmark_discovery, "landmarks") if _label(m.get("landmark_type")) == "mood_only"]
    kept: List[dict] = []
    for city in (itinerary or {}).get("cities") or [] if moods else []:
        stops = [s for s in city.get("stops") or [] if isinstance(s, dict)] if isinstance(city, dict) else []
        if not 1 <= sum(s.get("screen_claim") in ("filmed_here", "set_here") for s in stops) <= 2:
            continue
        town = str(city.get("name") or "")
        found = [
            s for s in stops
            if not s.get("screen_claim")
            and any(_is_place(s.get("name"), m.get("name"), town.split()) and _is_there(s, town, m) for m in moods)
        ][:2]
        for stop in found:
            stop.update(match_type=_WEAKEST, grounding_source=None, book_hook=None)
        kept += found
    return kept


def _starts_with(sentence: str, names: Iterable[object]) -> bool:
    head = words(sentence)
    return any(n and n in (head[: len(n)], head[1 : len(n) + 1]) for n in map(words, names))


def _names_any(sentence: str, names: Iterable[object]) -> bool:
    return any(_is_named_in(name, [sentence]) for name in names)


def _corrected(text: str, city: dict, here: List[object], others: List[object], alone: bool) -> Tuple[str, bool]:
    """``(highlights, was it a story claim that stays)`` for one filming-only city."""
    truth = city.get("relevance") if says_filmed(city.get("relevance")) else None
    sentences = split_sentences(text)
    wrong = [s for s in sentences if _names_any(s, here) and not _SAYS_FILMED.search(s)]
    if not wrong:
        return text, False
    out = []
    for sentence in sentences:
        # Only a sentence that is about this city alone is replaced. One that also names
        # another place of the region stays, and the research's sentence follows it.
        if sentence in wrong and not _names_any(sentence, others) and (alone or _starts_with(sentence, here)):
            continue
        out.append(sentence)
    if truth is None and not out:
        return text, True
    if truth is not None:
        out.append(truth.strip())
    return " ".join(out), truth is None and any(s in out for s in wrong)


def name_filming_only_cities(region_analysis: Optional[dict], payloads: Iterable[object]) -> Optional[dict]:
    """The analysis with highlights that never call a filming-only city a place of the story.

    Returns the very same object when nothing changes. Never mutates its input.
    """
    regions = region_analysis.get("regions") if isinstance(region_analysis, dict) else None
    payloads = list(payloads)
    filming = filming_only_cities(payloads)
    if not filming or not isinstance(regions, list):
        return region_analysis
    landmarks = _places(payloads, "landmarks")
    filming_names: Set[str] = {str(c["name"]) for c in filming}
    out, changed, left = [], [], []
    for region in regions:
        text = region.get("highlights") if isinstance(region, dict) else None
        towns = [c.get("name") for c in region.get("cities") or [] if isinstance(c, dict)] if isinstance(region, dict) else []
        if not _filled(text):
            out.append(region)
            continue
        new = text
        for city in filming:
            if not any(_is_city(town, city["name"]) for town in towns):
                continue
            here = [city["name"], *(m.get("name") for m in landmarks if _is_city(m.get("city"), city["name"]))]
            others = [t for t in towns if not _is_city(t, city["name"])]
            alone = all(any(_is_city(t, name) for name in filming_names) for t in towns)
            others += [m.get("name") for m in landmarks if any(_same_city(m.get("city"), t) for t in others)]
            new, stays = _corrected(new, city, here, others, alone)
            if stays:
                left.append(city["name"])
        if new != text:
            changed.append(region.get("region_name"))
            region = {**region, "highlights": new}
        out.append(region)
    if left:
        logger.warning("filming_only_city_uncorrected", count=len(left), cities=left)
    if not changed:
        return region_analysis
    logger.info("filming_only_cities_named", regions=changed)
    return {**region_analysis, "regions": out}
