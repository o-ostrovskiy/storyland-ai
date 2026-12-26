"""The wrong-city guard reads the city by its position (storyland-ai-private#16)."""

import pytest

from core.address_locality import read_address
from core.extraction import (
    _drop_suggestions_naming_removed_cities,
    drop_off_trip_expansion_places,
    reconcile_stop_city_grouping,
)


def _city(name, country, *addresses):
    stops = [{"name": f"{name} {i}", "address": a} for i, a in enumerate(addresses)]
    return {"name": name, "country": country, "stops": stops}


def _filed(address, own, *others):
    """The city that holds a stop with this address after the guard, filed under ``own`` first."""
    trip = [_city(*own, address)] + [_city(*o, None) for o in others]
    out = reconcile_stop_city_grouping({"cities": trip})
    return next((c["name"], c["country"]) for c in out["cities"] for s in c["stops"] if s["address"] == address)


BOSTON, NEW_YORK, WASHINGTON = ("Boston", "USA"), ("New York", "USA"), ("Washington", "USA")


@pytest.mark.parametrize("address, own, others, expected", [
    # The three cases the card names, and the older ones the state list was for.
    ("5th Ave at 42nd St, Manhattan, New York, New York, USA", BOSTON, [NEW_YORK], NEW_YORK),
    ("350 5th Ave, New York, NY 10118, USA", BOSTON, [NEW_YORK], NEW_YORK),
    ("350 5th Ave, New York, NY", BOSTON, [NEW_YORK], NEW_YORK),
    ("10 1st St SE, Washington, DC 20540, USA", BOSTON, [WASHINGTON], WASHINGTON),
    ("10 1st St SE, Washington, D.C., USA", BOSTON, [("Washington, D.C.", "USA")], ("Washington, D.C.", "USA")),
    ("24 Heath St, Brookline, MA", BOSTON, [("Brookline", "USA")], ("Brookline", "USA")),
    ("24 Heath St, Brookline, MA 02445", BOSTON, [("Brookline", "USA")], ("Brookline", "USA")),
    ("341 Delaware Ave, Buffalo, New York, USA", BOSTON, [NEW_YORK, ("Buffalo", "USA")], ("Buffalo", "USA")),
    ("19 Washington Square N, Salem, Massachusetts, USA", BOSTON, [("Salem", "USA")], ("Salem", "USA")),
    ("Calle 25, Getsemani, Cartagena, Colombia", ("Aracataca", "Colombia"), [("Cartagena", "Colombia")],
     ("Cartagena", "Colombia")),
    # A province that no list here knows, a postal code of its own, a part of the UK.
    ("Plaza Centenario, Ciénaga, Magdalena, Colombia", ("Aracataca", "Colombia"), [("Ciénaga", "Colombia")],
     ("Ciénaga", "Colombia")),
    ("Gion, Kyoto, Kyoto Prefecture, 605-0001, Japan", ("Osaka", "Japan"), [("Kyoto", "Japan")], ("Kyoto", "Japan")),
    ("Royal Mile, Edinburgh, Scotland, UK", ("London", "UK"), [("Edinburgh", "Scotland")], ("Edinburgh", "Scotland")),
    ("Marina Bay, Singapore", ("Kuala Lumpur", "Malaysia"), [("Singapore", "Singapore")], ("Singapore", "Singapore")),
    ("Rustaveli Ave, Tbilisi, Georgia", ("Baku", "Azerbaijan"), [("Tbilisi", "Georgia")], ("Tbilisi", "Georgia")),
    ("1 Main St, Montana, Bulgaria", ("Sofia", "Bulgaria"), [("Montana", "Bulgaria")], ("Montana", "Bulgaria")),
])
def test_a_misfiled_stop_goes_to_the_city_its_address_names(address, own, others, expected):
    assert _filed(address, own, *others) == expected


@pytest.mark.parametrize("address, own, others", [
    # The state is not the city: Seattle is not on this trip.
    ("400 Broad St, Seattle, Washington, USA", BOSTON, [WASHINGTON]),
    ("400 Broad St, Seattle, WA 98109, USA", BOSTON, [WASHINGTON]),
    ("Main St, New York, USA", BOSTON, [NEW_YORK]),
    # There is a Washington in Virginia, and it is not the capital.
    ("Main St, Washington, Virginia, USA", BOSTON, [WASHINGTON]),
    # The country decides, also through an ending that has two readings.
    ("Main St, Paris, Texas, USA", BOSTON, [("Paris", "France")]),
    ("Dundas St, London, CA", ("Toronto", "Canada"), [("London", "United Kingdom")]),
    ("Dundas St, London, ON N6A 1A1", ("Toronto", "Canada"), [("London", "United Kingdom")]),
    # The stop's own city in the address wins, wherever it stands. That also
    # leaves a Buffalo stop in New York: a miss, never a wrong move.
    ("341 Delaware Ave, Buffalo, New York, USA", NEW_YORK, [("Buffalo", "USA")]),
    ("Calle Bogotá, Aracataca, Bogotá, Colombia", ("Aracataca", "Colombia"), [("Bogotá", "Colombia")]),
    # A trip city named far from the end is a street or a house, not the city.
    ("Hotel, Salem, Suite 4, Quincy, Massachusetts, USA", BOSTON, [("Salem", "USA")]),
])
def test_an_unclear_address_moves_nothing(address, own, others):
    assert _filed(address, own, *others) == own


@pytest.mark.parametrize("address, countries", [
    ("24 Heath St, Brookline, MA", {"US", "MA", "BR"}),  # Massachusetts, Morocco, Maranhão
    ("24 Heath St, Brookline, MA 02445", {"US", "BR"}),  # a postal code behind it: no country
    ("North Terrace, Adelaide, SA 5000", {"AU", "IT"}),
    ("Piazza del Duomo, Firenze, FI", {"IT", "FI"}),
    ("1 Djemaa el-Fna, Marrakesh, Morocco", {"MA"}),
    ("1 Djemaa el-Fna, Marrakesh", set()),
])
def test_an_ending_with_two_readings_keeps_both(address, countries):
    assert read_address(address).countries == countries


@pytest.mark.parametrize("address", [None, 42, "", "Boston", " , ,", "12, 34"])
def test_an_address_with_no_separable_place_says_nothing(address):
    assert read_address(address) is None


def test_an_expansion_place_is_dropped_by_the_same_reading():
    """A state is never the city there either, and a state-named city now is one."""
    trip = [_city("Boston", "USA", None)]
    known = [{"name": "New York", "country": "USA"}, {"name": "Washington", "country": "USA"}]
    places = [
        {"name": "Library", "address": "476 5th Ave, New York, NY 10018, USA"},
        {"name": "Needle", "address": "400 Broad St, Seattle, Washington, USA"},
    ]
    kept, dropped = drop_off_trip_expansion_places(trip, 0, places, known)
    assert ([p["name"] for p in kept], [p["name"] for p in dropped]) == (["Needle"], ["Library"])


@pytest.mark.parametrize("removed, prompt, kept", [
    ("nice", "Find nice restaurants near the existing stops", True),
    ("bath", "Find a bathhouse near the Roman ruins", True),
    ("reading", "Add quiet reading rooms from the Victorian era", True),
    ("nice", "Find restaurants in Nice", False),
    ("nice", "Find nice restaurants in Nice", False),
    ("santa marta", "Find cafes in Santa Marta", False),
    # No capitals at all: the case says nothing, so a whole word still counts.
    ("porto", "find more cafes in porto", False),
])
def test_a_chip_goes_only_when_it_names_the_removed_city(removed, prompt, kept):
    chips = [{"id": "1", "action_prompt": prompt}]
    out = _drop_suggestions_naming_removed_cities(chips, {(removed, "FR")}, {("menton", "FR")})
    assert out == (chips if kept else [])
