"""A region's name must be true of every town in it (storyland-ai-private#171).

The region analyzer names a region after the book's main setting and then puts the
author's birthplace or a filming town under it. So Geelong (Victoria) was offered
under "New South Wales, Australia", and Wollongong, on Dharawal Country, under
"Wiradjuri Country, New South Wales".

``region_name_problems`` finds two kinds of false name:

* **A state or province that a town is not in.** Where a town is comes from this
  discovery's own research ("Geelong, Victoria") and, for Australia, from a short
  list of towns below. A town that neither places is no evidence, so it is never a
  problem.
* **A First Nations country that no research ties to the town.** Here silence is not
  enough to keep the name: the claim is about whose land a town is on, so each town
  needs a text of the research that names both.

``correct_region_names`` replaces a false name with the names of the region's own
towns ("Oxley, Bacchus Marsh and Geelong, Australia"). That claims less and invents
nothing. It moves no town, drops none and changes nothing else in the region.
"""

from __future__ import annotations

import re
from typing import Dict, Iterable, List, Optional, Set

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
    country: {" ".join(words(town)): state for state, towns in by_state.items() for town in towns}
    for country, by_state in _TOWNS.items()
}

# "Wiradjuri Country" is a people's land; "High Country" and "Wine Country" are not.
_COUNTRY_OF = re.compile(r"\b((?:[A-Z][\w'’-]+\s+){1,3})(?:Country|Nation)\b")
_PLAIN_COUNTRY = frozenset(
    "the high hill hills back wine gold snow snowy cattle sheep outback bush lake river desert canola cane coal rice "
    "apple dairy north south east west northern southern eastern western upper lower central inner great big old new "
    "australia australian victoria victorian queensland tasmania tasmanian".split()
)


def _country(region: dict) -> Optional[str]:
    codes = {resolve_country_name(c.get("country")) for c in _towns(region)} - {None}
    return next(iter(codes)) if len(codes) == 1 else None


def _towns(region: dict) -> List[dict]:
    cities = region.get("cities")
    return [c for c in cities if isinstance(c, dict) and words(c.get("name"))] if isinstance(cities, list) else []


def _states_in(name: List[str], country: str) -> Set[str]:
    found = {code for code, state in _STATES[country].items() if holds(name, words(state))}
    return found | {code for part, code in _PART_OF.get(country, {}).items() if holds(name, words(part))}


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
    claimed = _states_in(name, country)
    # "West Virginia" holds the word Virginia, which it does not claim.
    return claimed - ({"VA"} if "WV" in claimed and name.count("virginia") == 1 else set())


def _stated_in(town: List[str], texts: List[str], country: str) -> Set[str]:
    """States the research puts this town in: "Geelong, Victoria", "Geelong VIC 3220"."""
    found = set()
    for text in texts:
        segments = [s.strip() for s in text.split(",")]
        for i, segment in enumerate(segments):
            here = words(segment)
            for code, state in _STATES[country].items():
                if words(state) == town:
                    continue
                full, short = words(state), code.lower()
                if here[: len(town)] == town and (
                    here[len(town):] == full or (re.search(rf"\b{code}\b", segment) and here[len(town):][:1] == [short])
                ):
                    found.add(code)
                after = words(segments[i + 1]) if i + 1 < len(segments) else []
                if here[-len(town):] == town and (
                    after[: len(full)] == full
                    or (after[:1] == [short] and re.match(rf"\s*{code}\b", segments[i + 1]))
                ):
                    found.add(code)
    return found


def _peoples_countries(name: object) -> List[List[str]]:
    """The peoples whose country the name claims: "Wiradjuri Country" -> [["wiradjuri"]]."""
    found = []
    for match in _COUNTRY_OF.finditer(name if isinstance(name, str) else ""):
        people = [w for w in words(match.group(1)) if w not in _PLAIN_COUNTRY]
        if people:
            found.append(people)
    return found


def region_name_problems(region: object, payloads: Iterable[object] = ()) -> List[str]:
    """Why this region's name is not true of its towns; empty when nothing says so."""
    if not isinstance(region, dict):
        return []
    country = _country(region)
    if country not in _STATES:
        return []
    texts = [text for payload in payloads for text in strings(payload)]
    problems = []
    claimed = _claimed_states(region, country)
    title = words(region.get("region_name"))
    # "New York and New Jersey" may mean the city or the state; either way a town in
    # the state of New York is no contradiction.
    allowed = _states_in(title, country)
    peoples = _peoples_countries(region.get("region_name")) if country == "AU" else []
    in_words = [words(t) for t in texts] if peoples else []
    for city in _towns(region):
        town = words(city["name"])
        known: Dict[str, str] = _TOWN_STATE.get(country, {})
        states = {known[" ".join(town)]} if " ".join(town) in known else _stated_in(town, texts, country)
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
    payloads, changed, out = list(payloads), False, []
    for region in regions:
        problems = region_name_problems(region, payloads)
        if problems:
            name = _name_from_towns(region)
            logger.warning("region_renamed", old=region.get("region_name"), new=name, problems=problems)
            region, changed = {**region, "region_name": name}, True
        out.append(region)
    return {**region_analysis, "regions": out} if changed else region_analysis
