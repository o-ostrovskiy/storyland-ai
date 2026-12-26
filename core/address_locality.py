"""Which city does a free-text address name? By position, not by scanning (ai-private#16).

A stop's address is written by the composer, with no fixed shape. The wrong-city
guard first took every comma segment as a possible city, and then needed a list of
US states to undo what that let in: "Seattle, Washington, USA" must not name the
trip city Washington. The list cost the opposite case, "New York, New York, USA",
where the state's name is the city's name too.

One rule replaces both. Reading from the end of the address:

1. the last segment gives the country, when it is one;
2. a segment that is a state or a province (its name, its abbreviation, or the
   abbreviation with a postal code) is stepped over, once;
3. the segment before it is the city.

``Buffalo, New York, USA`` is Buffalo; ``New York, NY 10118, USA`` is New York;
``Seattle, Washington, USA`` is Seattle. Where no state was stepped over, the
segment one further back is offered as well, because most countries' provinces are
not in the lists here (``Ciénaga, Magdalena, Colombia``).

A two-letter ending can be read in several ways: "MA" is Massachusetts and Morocco,
"SA" is South Australia, Salerno and Saudi Arabia. Every reading is kept, and a city
must fit one of them, so "Brookline, MA" fits a Brookline in the USA and "London, CA"
still never fits a London in the UK.

Unsure means no answer. A caller may then miss a wrong city, which is the state of
things without the guard; it must never move a stop on a guess.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional, Tuple

from models.place_key import resolve_country_name, slug

US_STATES = {
    "AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas", "CA": "California",
    "CO": "Colorado", "CT": "Connecticut", "DE": "Delaware", "FL": "Florida", "GA": "Georgia",
    "HI": "Hawaii", "ID": "Idaho", "IL": "Illinois", "IN": "Indiana", "IA": "Iowa", "KS": "Kansas",
    "KY": "Kentucky", "LA": "Louisiana", "ME": "Maine", "MD": "Maryland", "MA": "Massachusetts",
    "MI": "Michigan", "MN": "Minnesota", "MS": "Mississippi", "MO": "Missouri", "MT": "Montana",
    "NE": "Nebraska", "NV": "Nevada", "NH": "New Hampshire", "NJ": "New Jersey", "NM": "New Mexico",
    "NY": "New York", "NC": "North Carolina", "ND": "North Dakota", "OH": "Ohio", "OK": "Oklahoma",
    "OR": "Oregon", "PA": "Pennsylvania", "RI": "Rhode Island", "SC": "South Carolina",
    "SD": "South Dakota", "TN": "Tennessee", "TX": "Texas", "UT": "Utah", "VT": "Vermont",
    "VA": "Virginia", "WA": "Washington", "WV": "West Virginia", "WI": "Wisconsin", "WY": "Wyoming",
    "DC": "District of Columbia", "PR": "Puerto Rico", "GU": "Guam", "AS": "American Samoa",
    "VI": "U.S. Virgin Islands", "MP": "Northern Mariana Islands",
}
CANADIAN_PROVINCES = {
    "AB": "Alberta", "BC": "British Columbia", "MB": "Manitoba", "NB": "New Brunswick",
    "NL": "Newfoundland and Labrador", "NS": "Nova Scotia", "NT": "Northwest Territories",
    "NU": "Nunavut", "ON": "Ontario", "PE": "Prince Edward Island", "QC": "Quebec",
    "SK": "Saskatchewan", "YT": "Yukon",
}
# Regions that an address writes as two letters, and that are also some country's code:
# "Adelaide, SA" is not Saudi Arabia, "Firenze, FI" not Finland, "Genève, GE" not Georgia.
_REGION_CODES = {
    "US": " ".join(US_STATES), "CA": " ".join(CANADIAN_PROVINCES),
    "AU": "SA WA NT",
    "IT": (
        "AG AL AN AO AP AQ AR AT AV BA BG BI BL BN BO BR BS BT BZ CA CB CE CH CL CN CO CR CS CT CZ EN FC FE FG FI FM FR "
        "GE GO GR IM IS KR LC LE LI LO LT LU MB MC ME MI MN MO MS MT NA NO NU OR PA PC PD PE PG PI PN PO PR PT PU PV PZ "
        "RA RC RE RG RI RM RN RO SA SI SO SP SR SS SU SV TA TE TN TO TP TR TS TV UD VA VB VC VE VI VR VT VV"
    ),
    "CH": "AG AI AR BE BL BS FR GE GL GR JU LU NE NW OW SG SH SO SZ TG TI UR VD VS ZG ZH",
    "DE": "BB BE BW BY HB HE HH MV NI NW RP SH SL SN ST TH",
    "BR": "AC AL AM AP BA CE DF ES GO MA MG MS MT PA PB PE PI PR RJ RN RO RR RS SC SE SP TO",
}
_ABBREVIATIONS = {
    code: frozenset(c for c, codes in _REGION_CODES.items() if code in codes.split())
    for code in {code for codes in _REGION_CODES.values() for code in codes.split()}
}
_NAMES = {**{slug(n): "US" for n in US_STATES.values()}, **{slug(n): "CA" for n in CANADIAN_PROVINCES.values()}}
_POSTAL_CODE = re.compile(r"\s+(?:\d{4,5}(?:-\d{4})?|[A-Z]\d[A-Z]\s?\d[A-Z]\d)$")

# A city that has a state's name is trusted only next to its own state. There is a
# Washington in Virginia and in Pennsylvania, and neither is the capital.
_CITY_IN_STATE = {"new-york": {"new-york", "ny"}, "washington": {"district-of-columbia", "dc"}}
_WASHINGTON_DC = ("washington", "washington-dc", "washington-d-c")


@dataclass(frozen=True)
class AddressPlace:
    """What an address says about where it is. Empty ``countries`` means it does not say."""

    segments: Tuple[str, ...]
    countries: frozenset
    #: The city candidates, best first; each is the slugs one city may go by.
    localities: Tuple[Tuple[str, ...], ...]

    def allows(self, country: object) -> bool:
        """Can a city in ``country`` be the one meant? An unknown country on either side is no contradiction."""
        resolved = resolve_country_name(country)
        return not self.countries or resolved is None or resolved in self.countries


def _admin_area(segment: str) -> Optional[Tuple[frozenset, str]]:
    """``(countries, slug of the region)`` when the segment is a US state, a Canadian province or
    a region's two-letter code. "WA" is a region of two countries, and both are given."""
    text = _POSTAL_CODE.sub("", segment)
    code = re.sub(r"[.\s]", "", text)
    if code in _ABBREVIATIONS:  # as typed in capitals: "in" and "me" are words
        return _ABBREVIATIONS[code], code.lower()
    name = slug(text)
    return (frozenset({_NAMES[name]}), name) if name in _NAMES else None


def _city_slugs(segment: str, admin: Optional[str], countries: frozenset) -> Tuple[str, ...]:
    name = slug(segment)
    if countries and "US" not in countries:  # Montana is a town in Bulgaria
        return (name,) if name else ()
    if name in _WASHINGTON_DC[1:] or (name == "washington" and admin in _CITY_IN_STATE["washington"]):
        return _WASHINGTON_DC
    if _NAMES.get(name) == "US" and admin not in _CITY_IN_STATE.get(name, ()):
        return ()
    return (name,) if name else ()


def read_address(address: object) -> Optional[AddressPlace]:
    """The countries and the city candidates of an address, or None when it holds no separable place."""
    if not isinstance(address, str):
        return None
    segments = [p.strip() for p in address.split(",") if p.strip()]
    if len(segments) < 2:
        return None
    # "605-0001" is no place; a postal code beside a name stays with it.
    slots: List[str] = [p for p in segments if re.search(r"[^\W\d_]", p)]
    if not slots:
        return None

    last = slots[-1]
    country, area = resolve_country_name(last), _admin_area(last)
    if area is not None and _POSTAL_CODE.search(last):
        country = None  # "MA 02445" is not Morocco
    countries = (frozenset({country}) if country else frozenset()) | (area[0] if area else frozenset())
    admin = area[1] if area else None
    if country or area:
        slots.pop()
    # "London, England, UK", "Edinburgh, Scotland, UK".
    while slots and country and resolve_country_name(slots[-1]) == country:
        slots.pop()
    if slots and admin is None:
        area = _admin_area(slots[-1])
        if area is not None and (not countries or area[0] & countries):
            admin = area[1]
            countries = countries or area[0]
            slots.pop()

    candidates = [_city_slugs(s, admin, countries) for s in reversed(slots[-1:] if admin else slots[-2:])]
    if country:
        # A city-state's address ends with the city: "Marina Bay, Singapore".
        candidates.append((slug(last),))
    return AddressPlace(
        segments=tuple(segments),
        countries=countries,
        localities=tuple(c for c in candidates if c),
    )
