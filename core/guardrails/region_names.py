"""A region's name must be true of every town in it (storyland-ai-private#171).

The region analyzer names a region after the book's main setting and then puts the
author's birthplace or a filming town under it. So Geelong (Victoria) was offered
under "New South Wales, Australia", and Wollongong, on Dharawal Country, under
"Wiradjuri Country, New South Wales".

``region_name_problems`` finds two kinds of false name:

* **A state or province that a town is not in.** Where a town is comes from this
  discovery's own research ("Geelong, Victoria") and, for Australia, from a short
  list of towns below. A town that neither places is no evidence, so it is never a
  problem. A state's name inside the name of a river, a valley or a lake ("Mississippi
  River Valley") is no claim about the state.
* **A First Nations country that no research ties to the town.** Here silence is not
  enough to keep the name: the claim is about whose land a town is on, so each town
  needs a text of the research that names both.

``correct_region_names`` replaces a false name with the names of the region's own
towns ("Oxley, Bacchus Marsh and Geelong, Australia"). That claims less and invents
nothing. It moves no town, drops none and changes nothing else in the region.
"""

from __future__ import annotations

import re
from typing import Dict, Iterable, List, Optional, Set, Tuple

from common.logging import get_logger
from core.address_locality import CANADIAN_PROVINCES, US_STATES
from core.guardrails.region_cities import holds, strings, words
from models.place_key import resolve_country_name

logger = get_logger("storyland.guardrails.region_names")

_AUSTRALIAN_STATES = {
    "NSW": "New South Wales", "VIC": "Victoria", "QLD": "Queensland", "SA": "South Australia",
    "WA": "Western Australia", "TAS": "Tasmania", "NT": "Northern Territory",
    "ACT": "Australian Capital Territory",
}
_STATES = {"AU": _AUSTRALIAN_STATES, "US": US_STATES, "CA": CANADIAN_PROVINCES}
_STATE_BY_WORDS = {country: {tuple(words(n)): c for c, n in states.items()} for country, states in _STATES.items()}
#: Research read per check. A large discovery holds about 40,000 characters.
_MAX_RESEARCH_CHARS = 400_000

# Parts of one Australian state that a region is named after.
_PART_OF = {"AU": {
    "Riverina": "NSW", "Hunter Valley": "NSW", "Blue Mountains": "NSW", "Northern Rivers": "NSW",
    "Southern Highlands": "NSW", "Snowy Mountains": "NSW", "Gippsland": "VIC",
    "Mornington Peninsula": "VIC", "Great Ocean Road": "VIC", "Wimmera": "VIC", "Barossa": "SA",
    "Fleurieu Peninsula": "SA", "Eyre Peninsula": "SA", "Kimberley": "WA", "Pilbara": "WA", "Wheatbelt": "WA",
    "Margaret River": "WA", "Darling Downs": "QLD", "Arnhem Land": "NT",
}}

# Australian towns and the state each is in. Only names that point to one well-known
# town; a name that several states share (Richmond, Windsor) stays out.
_TOWNS = {"AU": {
    "ACT": ("Canberra",),
    "NSW": (
        "Sydney", "Newcastle", "Wollongong", "Goulburn", "Bathurst", "Orange", "Dubbo", "Wagga Wagga", "Albury",
        "Tamworth", "Armidale", "Broken Hill", "Bourke", "Mudgee", "Gulgong", "Yass", "Gundagai", "Tumut", "Griffith",
        "Parkes", "Forbes", "Cowra", "Young", "Lismore", "Byron Bay", "Coffs Harbour", "Port Macquarie", "Grafton",
        "Bellingen", "Kiama", "Nowra", "Bega", "Cooma", "Katoomba", "Hay", "Deniliquin", "Narrandera", "Condobolin",
    ),
    "VIC": (
        "Melbourne", "Geelong", "Ballarat", "Bendigo", "Bacchus Marsh", "Maldon", "Castlemaine", "Warrnambool",
        "Port Fairy", "Shepparton", "Wangaratta", "Beechworth", "Benalla", "Glenrowan", "Echuca", "Mildura",
        "Horsham", "Ararat", "Stawell", "Daylesford", "Kyneton", "Sale", "Bairnsdale", "Traralgon", "Queenscliff",
        "Woodend", "Clunes",
    ),
    "QLD": (
        "Brisbane", "Cairns", "Townsville", "Toowoomba", "Rockhampton", "Mackay", "Gold Coast", "Longreach",
        "Mount Isa", "Cooktown", "Winton", "Charleville", "Bundaberg", "Burketown",
    ),
    "SA": ("Adelaide", "Mount Gambier", "Port Lincoln", "Whyalla", "Port Augusta", "Coober Pedy", "Victor Harbor"),
    "WA": (
        "Perth", "Fremantle", "Broome", "Kalgoorlie", "Albany", "Geraldton", "Bunbury", "Esperance", "Port Hedland",
        "Kununurra", "New Norcia",
    ),
    "TAS": ("Hobart", "Launceston", "Port Arthur", "Strahan", "Devonport", "Burnie"),
    "NT": ("Darwin", "Alice Springs", "Katherine", "Tennant Creek"),
}}
_TOWN_STATE = {
    country: {tuple(words(town)): state for state, towns in by_state.items() for town in towns}
    for country, by_state in _TOWNS.items()
}

# "Mississippi River Valley" and "Lake Michigan Shore" are named after water, not after
# the state: Hannibal, Missouri, is in the first and Chicago in the second.
_FEATURE_AFTER = frozenset(
    "river rivers valley valleys lake lakes bay basin delta creek falls canyon gorge shore shores shoreline sound "
    "strait straits gulf harbor harbour island islands peninsula mountain mountains range plateau trail road route "
    "highway parkway railroad railway".split()
)
_FEATURE_BEFORE = frozenset({"lake", "mount", "fort", "port"})

# "Wiradjuri Country" is a people's land; "High Country", "Wine Country" and "Kelly
# Country" are not. Only a name in this list is read as one: the list is not complete,
# and a people it lacks is left alone, because a wrong guess would rename a true name.
_COUNTRY_OF = re.compile(r"\b((?:[A-Z][\w'’-]+\s+){1,3})(?:Country|Nation)\b")
_PEOPLES = frozenset(tuple(words(name)) for name in (
    "Anangu", "Arrernte", "Awabakal", "Barkindji", "Bidjigal", "Biripi", "Boon Wurrung", "Bundjalung", "Bunurong",
    "Cammeraygal", "Darkinjung", "Darug", "Dharawal", "Dharug", "Dja Dja Wurrung", "Dunghutti", "Eora", "Gadigal",
    "Gamilaraay", "Gomeroi", "Gubbi Gubbi", "Gumbaynggirr", "Gunaikurnai", "Gunditjmara", "Gundungurra", "Jagera",
    "Kabi Kabi", "Kalkadoon", "Kamilaroi", "Kaurna", "Kuku Yalanji", "Larrakia", "Muruwari", "Ngambri",
    "Ngarigo", "Ngarrindjeri", "Ngemba", "Ngunnawal", "Noongar", "Nyoongar", "Palawa", "Pitjantjatjara",
    "Quandamooka", "Taungurung", "Tharawal", "Turrbal", "Waanyi", "Wadawurrung", "Warlpiri", "Whadjuk", "Wiradjuri",
    "Wonnarua", "Worimi", "Wurundjeri", "Yawuru", "Yolngu", "Yolŋu", "Yorta Yorta", "Yugambeh", "Yuin",
))


def _country(region: dict) -> Optional[str]:
    codes = {resolve_country_name(c.get("country")) for c in _towns(region)} - {None}
    return next(iter(codes)) if len(codes) == 1 else None


def _towns(region: dict) -> List[dict]:
    cities = region.get("cities")
    return [c for c in cities if isinstance(c, dict) and words(c.get("name"))] if isinstance(cities, list) else []


def _states_in(name: List[str], country: str) -> Set[str]:
    found = {code for state, code in _STATE_BY_WORDS[country].items() if holds(name, list(state))}
    return found | {code for part, code in _PART_OF.get(country, {}).items() if holds(name, words(part))}


def _without_features(name: List[str], country: str) -> List[str]:
    """The name with every state that only names a river, a valley or a lake blanked out."""
    out = list(name)
    for state in _STATE_BY_WORDS[country]:
        n = len(state)
        for i in range(len(name) - n + 1):
            if tuple(name[i : i + n]) != state:
                continue
            if name[i + n : i + n + 1] and name[i + n] in _FEATURE_AFTER or i and name[i - 1] in _FEATURE_BEFORE:
                out[i : i + n] = ["|"] * n
    return out


def _claimed_states(region: dict, country: str) -> Set[str]:
    """The states the region's name says its towns are in."""
    name = words(region.get("region_name"))
    # "New York, USA" with New York in it is named after the city, and "Kansas City"
    # is no claim about Kansas.
    own = [words(c["name"]) for c in _towns(region)]
    own += [words(n) for n in ("Washington D.C.", "Washington DC", "New York City", "Kansas City")]
    for town in sorted(own, key=len, reverse=True):
        while holds(name, town):
            i = next(i for i in range(len(name)) if name[i : i + len(town)] == town)
            name = name[:i] + ["|"] + name[i + len(town):]
    claimed = _states_in(_without_features(name, country), country)
    # "West Virginia" holds the word Virginia, which it does not claim.
    return claimed - ({"VA"} if "WV" in claimed and name.count("virginia") == 1 else set())


def _state_index(towns: Set[Tuple[str, ...]], texts: Iterable[str], country: str) -> Dict[Tuple[str, ...], Set[str]]:
    """The states the research puts each town in: "Geelong, Victoria", "Geelong VIC 3220".

    One pass over the research for all the towns together, with lookups instead of a
    loop over the states: this runs for every reader, on fresh and on saved discoveries.
    """
    found: Dict[Tuple[str, ...], Set[str]] = {}
    names, codes = _STATE_BY_WORDS[country], _STATES[country]
    town_lengths = {len(t) for t in towns}
    name_lengths = {len(n) for n in names}
    left = _MAX_RESEARCH_CHARS
    for text in dict.fromkeys(texts):
        left -= len(text)
        if left < 0:
            logger.info("region_name_research_cut", count=_MAX_RESEARCH_CHARS)
            break  # less evidence means fewer corrections, never a wrong one
        segments = text.split(",")
        in_words = [tuple(words(s)) for s in segments]
        for i, here in enumerate(in_words):
            for n in town_lengths:
                if len(here) < n:
                    continue
                if (town := here[:n]) in towns:
                    rest = here[n:]
                    code = rest[0].upper() if rest else ""
                    if rest in names:
                        found.setdefault(town, set()).add(names[rest])
                    elif code in codes and re.search(rf"\b{code}\b", segments[i]):
                        found.setdefault(town, set()).add(code)
                if (town := here[-n:]) in towns and i + 1 < len(segments):
                    after = in_words[i + 1]
                    code = after[0].upper() if after else ""
                    for size in name_lengths:
                        if after[:size] in names:
                            found.setdefault(town, set()).add(names[after[:size]])
                    if code in codes and re.match(rf"\s*{code}\b", segments[i + 1]):
                        found.setdefault(town, set()).add(code)
    # "New York, New York" says nothing about a town called like its state.
    return {t: {c for c in states if tuple(words(codes[c])) != t} for t, states in found.items()}


def _peoples_countries(name: object) -> List[List[str]]:
    """The peoples whose country the name claims: "Wiradjuri Country" -> [["wiradjuri"]]."""
    found = []
    for match in _COUNTRY_OF.finditer(name if isinstance(name, str) else ""):
        before = words(match.group(1))
        found += [list(p) for p in (tuple(before[-n:]) for n in (3, 2, 1) if len(before) >= n) if p in _PEOPLES][:1]
    return found


def region_name_problems(region: object, payloads: Iterable[object] = ()) -> List[str]:
    """Why this region's name is not true of its towns; empty when nothing says so."""
    return _problems(region, [text for payload in payloads for text in strings(payload)])


def _problems(region: object, texts: List[str]) -> List[str]:
    if not isinstance(region, dict):
        return []
    country = _country(region)
    if country not in _STATES:
        return []
    claimed = _claimed_states(region, country)
    peoples = _peoples_countries(region.get("region_name")) if country == "AU" else []
    if not claimed and not peoples:
        return []  # the name says nothing that could be false: no research to read
    problems = []
    title = words(region.get("region_name"))
    # "New York and New Jersey" may mean the city or the state; either way a town in
    # the state of New York is no contradiction.
    allowed = _states_in(title, country)
    in_words = [words(t) for t in dict.fromkeys(texts)] if peoples else []
    known = _TOWN_STATE.get(country, {})
    towns = {tuple(words(c["name"])) for c in _towns(region)}
    stated = _state_index({t for t in towns if t not in known}, texts, country) if claimed else {}
    for city in _towns(region):
        town = words(city["name"])
        states = {known[tuple(town)]} if tuple(town) in known else stated.get(tuple(town), set())
        if claimed and len(states) == 1 and not states & allowed and not holds(title, town):
            problems.append(f"{city['name']} is in {_STATES[country][next(iter(states))]}")
        for people in peoples:
            if not any(holds(t, people) and holds(t, town) for t in in_words):
                problems.append(f"no source ties {city['name']} to {' '.join(people).title()} Country")
    return problems


def _name_from_towns(region: dict) -> str:
    """"Oxley, Bacchus Marsh and Geelong, Australia": up to three of its towns, nothing more."""
    anchor = words(region.get("primary_locality"))
    towns = sorted(_towns(region), key=lambda c: words(c["name"]) != anchor)  # the anchor first, then as listed
    names = list(dict.fromkeys(c["name"].strip() for c in towns))[:3]
    listed = " and ".join([", ".join(names[:-1]), names[-1]] if len(names) > 1 else names)
    countries = {(c.get("country") or "").strip() for c in _towns(region)} - {""}
    return f"{listed}, {next(iter(countries))}" if len(countries) == 1 else listed


def correct_region_names(region_analysis: Optional[dict], payloads: Iterable[object]) -> Optional[dict]:
    """The analysis with every false region name replaced by its towns' names.

    Returns the very same object when no name is false. Never mutates its input.
    """
    regions = region_analysis.get("regions") if isinstance(region_analysis, dict) else None
    if not isinstance(regions, list):
        return region_analysis
    texts, changed, out = [text for payload in payloads for text in strings(payload)], False, []
    for region in regions:
        problems = _problems(region, texts)
        if problems:
            name = _name_from_towns(region)
            logger.warning("region_renamed", old=region.get("region_name"), new=name, problems=problems)
            region, changed = {**region, "region_name": name}, True
        out.append(region)
    return {**region_analysis, "regions": out} if changed else region_analysis


#: "Italian Filming Sites", "California Desert Sites", "Story Settings, France": a sort of
#: place. "Historic Sites of Boston" and "Lake District" are not caught.
_CATEGORY = re.compile(
    r"\b(?:film(?:ing)?|movie|shooting|story|screen|studio|production)\s+(?:sites?|locations?|spots?|settings?|places)\b"
    r"|\b(?:sites|locations|spots|settings)\s*(?:$|,|\()",
    re.IGNORECASE,
)


def name_film_regions_after_towns(region_analysis: Optional[dict]) -> Optional[dict]:
    """A film's or series' region named after a category gets its towns' names (ai-private#140).

    Returns the very same object when no name is one. Never mutates its input.
    """
    regions = region_analysis.get("regions") if isinstance(region_analysis, dict) else None
    if not isinstance(regions, list):
        return region_analysis
    out, changed = [], False
    for region in regions:
        old = region.get("region_name") if isinstance(region, dict) else None
        if isinstance(old, str) and _CATEGORY.search(old) and _towns(region):
            region, changed = {**region, "region_name": _name_from_towns(region)}, True
            logger.info("region_renamed", old=old, new=region["region_name"], problems=["a category, not a place"])
        out.append(region)
    return {**region_analysis, "regions": out} if changed else region_analysis
