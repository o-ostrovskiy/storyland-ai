"""QA 2026-12-10: a working medical or care facility is never a stop."""

from core.guardrails.journey_text import drop_care_facility_stops


def _journey(*names, city="Sydney"):
    return {"cities": [{"name": city, "stops": [{"name": n} for n in names]}]}


def test_rivendell_goes_and_a_museum_or_former_hospital_stays():
    it = _journey(
        "Rivendell Child, Adolescent and Family Unit",
        "Sunnyside Nursing Home",
        "Centennial Park",
        "Old Melbourne Gaol",
        "Florence Nightingale Museum",
        "The Former Hospital of Santa Creu",
    )
    drop_care_facility_stops(it)
    assert [s["name"] for s in it["cities"][0]["stops"]] == [
        "Centennial Park", "Old Melbourne Gaol", "Florence Nightingale Museum", "The Former Hospital of Santa Creu",
    ]
    # "Hospital" alone is a place a book may name (Barcelona's Hospital de la Santa Creu).
    book = _journey("Hospital de la Santa Creu", city="Barcelona")
    drop_care_facility_stops(book)
    assert [s["name"] for s in book["cities"][0]["stops"]] == ["Hospital de la Santa Creu"]


def test_a_city_left_empty_goes_and_odd_shapes_never_raise():
    it = {"cities": [_journey("Mayo Clinic", city="Rochester")["cities"][0], _journey("Centennial Park")["cities"][0]]}
    drop_care_facility_stops(it)
    assert [c["name"] for c in it["cities"]] == ["Sydney"]
    for holder in (None, {}, {"cities": ["x", {"stops": ["y", {"name": None}]}]}):
        assert drop_care_facility_stops(holder) is holder
