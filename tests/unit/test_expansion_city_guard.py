"""ai-private#20 (MYS-660): the stop/city guard on the expansion path.

Composition already re-files a stop whose address names another city on the
same trip (``reconcile_stop_city_grouping``, tests in ``test_core.py``). An
expansion adds 3-5 places to ONE city (``ExpansionResult.parent_city``) and
used to merge them there unchecked, so a "more restaurants in Aracataca" chip
could still file a Cartagena restaurant under Aracataca. These tests pin the
same rule on that path: a new place whose address names a different city on
the trip goes to that city in the saved itinerary and is never sent to the
reader under the expansion's own city.
"""

from structlog.testing import capture_logs

from core.events import ExpansionReady
from core.executor import APP_NAME
from core.extraction import (
    drop_off_trip_expansion_places,
    job_known_cities,
    reconcile_stop_city_grouping,
    refile_expansion_places,
)
from core.session_state import SessionStateKeys
from services.session_service import create_session_service
from tests.unit.test_executor_expansion_concurrency import (
    _drain,
    _fake_expansion_runner,
    _make_executor,
)


def _place(name, address=None):
    return {
        "name": name,
        "type": "restaurant",
        "reason": "x",
        "address": address,
        "time_of_day": "evening",
    }


def _city(name, stops, country="Colombia"):
    return {
        "name": name,
        "country": country,
        "days_suggested": 1,
        "overview": "o",
        "stops": stops,
    }


def _cities():
    return [
        _city("Aracataca", [_place("Museo Casa", "Cra 5 #4-40, Aracataca, Colombia")]),
        _city("Cartagena", [_place("Walled City", "Centro Historico, Cartagena, Colombia")]),
        _city("Santa Marta", [_place("Quinta de San Pedro", "Mamatoco, Santa Marta, Colombia")]),
        _city("Bogotá", [_place("Museo del Oro", "Cra 6 #15-88, Bogotá, Colombia")]),
    ]


class TestRefileExpansionPlaces:
    def test_aracataca_expansion_sends_cartagena_places_to_cartagena(self):
        cities = _cities()
        places = [
            _place("Casa del Telegrafista", "Calle 9, Aracataca, Colombia"),
            _place("La Cocina de Pepina", "Calle 25 #10B-15, Getsemani, Cartagena, Colombia"),
            _place("La Vitrola", "Calle de los Estribos #33-65, Centro Historico, Cartagena, Colombia"),
        ]
        kept, moved = refile_expansion_places(cities, 0, places)
        assert [p["name"] for p in kept] == ["Casa del Telegrafista"]
        assert {i: [p["name"] for p in ps] for i, ps in moved.items()} == {
            1: ["La Cocina de Pepina", "La Vitrola"]
        }

    def test_an_address_naming_its_own_city_stays_even_if_it_names_another(self):
        cities = _cities()
        places = [_place("Bar Santa Marta", "Calle Santa Marta, Cartagena, Colombia")]
        kept, moved = refile_expansion_places(cities, 1, places)
        assert [p["name"] for p in kept] == ["Bar Santa Marta"]
        assert moved == {}

    def test_matching_ignores_case_and_accents(self):
        cities = _cities()
        places = [_place("Andrés DC", "Calle 82 #12-21, BOGOTA, Colombia")]
        kept, moved = refile_expansion_places(cities, 0, places)
        assert kept == []
        assert {i: [p["name"] for p in ps] for i, ps in moved.items()} == {3: ["Andrés DC"]}

    def test_no_address_or_an_off_trip_city_stays_put(self):
        cities = _cities()
        places = [
            _place("No Address"),
            _place("One Fragment", "Aracataca"),
            _place("Off Trip", "Via 40, Barranquilla, Colombia"),
        ]
        kept, moved = refile_expansion_places(cities, 0, places)
        assert [p["name"] for p in kept] == ["No Address", "One Fragment", "Off Trip"]
        assert moved == {}

    def test_each_move_is_logged_with_its_old_and_new_city(self):
        cities = _cities()
        places = [_place("La Cevicheria", "Calle Stuart #7-14, Cartagena, Colombia")]
        with capture_logs() as logs:
            refile_expansion_places(cities, 0, places)
        moves = [entry for entry in logs if entry["event"] == "stop_city_mismatch_refiled"]
        assert moves == [
            {
                "event": "stop_city_mismatch_refiled",
                "log_level": "warning",
                "stop": "La Cevicheria",
                "filed_under": "Aracataca",
                "refiled_to": "Cartagena",
                "path": "expansion",
            }
        ]


def test_composition_moves_log_their_path_too():
    itinerary = {
        "summary_text": "t",
        "cities": [
            _city("Aracataca", [_place("La Vitrola", "Calle de los Estribos, Cartagena, Colombia")]),
            _city("Cartagena", [_place("Walled City", "Centro Historico, Cartagena, Colombia")]),
        ],
    }
    with capture_logs() as logs:
        reconcile_stop_city_grouping(itinerary)
    moves = [entry for entry in logs if entry["event"] == "stop_city_mismatch_refiled"]
    assert [(m["stop"], m["filed_under"], m["refiled_to"], m["path"]) for m in moves] == [
        ("La Vitrola", "Aracataca", "Cartagena", "composition")
    ]

_SEED_ITINERARY = {"cities": _cities(), "summary_text": "A Macondo journey."}

_EXPANSION_DELTA = {
    SessionStateKeys.LAST_EXPANSION: {
        "parent_city": "Aracataca",
        "places": [
            _place("Casa del Telegrafista", "Calle 9, Aracataca, Colombia"),
            _place("La Cocina de Pepina", "Calle 25 #10B-15, Getsemani, Cartagena, Colombia"),
        ],
        "suggestions": [],
    }
}


class TestExpandAppliesTheGuard:
    async def test_a_cartagena_place_is_saved_under_cartagena_and_not_sent_under_aracataca(
        self, monkeypatch
    ):
        service = create_session_service(use_database=False)
        executor, ex = _make_executor(monkeypatch, service)
        monkeypatch.setattr(ex, "Runner", _fake_expansion_runner(_EXPANSION_DELTA))
        job_id = "job-expansion-city-guard-1"
        await service.create_session(
            app_name=APP_NAME,
            user_id="default",
            session_id=job_id,
            state={
                SessionStateKeys.FINAL_ITINERARY: _SEED_ITINERARY,
                SessionStateKeys.LAST_SUGGESTIONS: [
                    {"id": "chip-1", "label": "More food", "action_prompt": "Find restaurants in Aracataca"}
                ],
                SessionStateKeys.BOOK_TITLE: "One Hundred Years of Solitude",
                SessionStateKeys.AUTHOR: "Gabriel García Márquez",
            },
        )

        events = await _drain(
            executor.expand(
                job_id=job_id,
                action_id="chip-1",
                action_label="More food",
                action_prompt="Find restaurants in Aracataca",
            )
        )

        ready = [e for e in events if isinstance(e, ExpansionReady)]
        assert len(ready) == 1, events
        assert ready[0].parent_city == "Aracataca"
        assert [p["name"] for p in ready[0].places] == ["Casa del Telegrafista"]

        final = await service.get_session(app_name=APP_NAME, user_id="default", session_id=job_id)
        saved = {
            c["name"]: [s["name"] for s in c["stops"]]
            for c in final.state[SessionStateKeys.FINAL_ITINERARY]["cities"]
        }
        assert saved["Aracataca"] == ["Museo Casa", "Casa del Telegrafista"]
        assert saved["Cartagena"] == ["Walled City", "La Cocina de Pepina"]
        moved = [
            s
            for c in final.state[SessionStateKeys.FINAL_ITINERARY]["cities"]
            for s in c["stops"]
            if s["name"] == "La Cocina de Pepina"
        ]
        assert moved[0]["source"] == "expansion"
        history = final.state[SessionStateKeys.EXPANSIONS][-1]
        assert history["parent_city"] == "Aracataca"
        assert [p["name"] for p in history["places"]] == ["Casa del Telegrafista"]


# ── ai-private#103: a place in a city that is NOT on the trip ─────────────────
# Prod 2026-12-03 (job dcdf6d09, chip "More literary landmarks", One Hundred
# Years of Solitude): the Aracataca expansion added the Gabriel García Márquez
# Cultural Center and Parque de los Periodistas (both in Bogotá) and the town of
# Ciénaga under Aracataca. Bogotá and Ciénaga were in the job's discovery, not
# on the reader's trip, so ai-private#20's re-file had nowhere to send them.

_TRIP_0312 = [
    _city("Aracataca", [_place("Casa Museo Gabriel García Márquez", "Carrera 5, Aracataca, Magdalena, Colombia")]),
    _city("Santa Marta", [_place("Quinta de San Pedro", "Mamatoco, Santa Marta, Colombia")]),
]

_REGION_ANALYSIS_0312 = {
    "regions": [
        {"region_id": 1, "region_name": "Caribbean coast", "cities": [
            {"name": "Aracataca", "country": "Colombia"},
            {"name": "Santa Marta", "country": "Colombia"},
            {"name": "Ciénaga", "country": "Colombia"},
        ]},
        {"region_id": 2, "region_name": "Bogotá", "cities": [{"name": "Bogotá", "country": "Colombia"}]},
    ],
    "analysis_note": "",
}

_EXPANSION_0312 = [
    _place("Gabriel García Márquez Cultural Center", "Calle 11 #5-60, La Candelaria, Bogotá, Colombia"),
    _place("Parque de los Periodistas", "Avenida Jiménez, Bogotá, Colombia"),
    _place("Ciénaga", "Ciénaga, Magdalena, Colombia"),
    _place("Estación del Tren de Aracataca", "Calle 7, Aracataca, Magdalena, Colombia"),
    _place("Casa del Telegrafista", "Calle 9, Aracataca, Colombia"),
]


def _known_0312():
    return job_known_cities(_REGION_ANALYSIS_0312, None)


class TestDropOffTripExpansionPlaces:
    def test_the_2026_12_03_case_bogota_and_cienaga_are_dropped_aracataca_stays(self):
        kept, dropped = drop_off_trip_expansion_places(_TRIP_0312, 0, _EXPANSION_0312, _known_0312())
        assert [p["name"] for p in kept] == ["Estación del Tren de Aracataca", "Casa del Telegrafista"]
        assert [p["name"] for p in dropped] == [
            "Gabriel García Márquez Cultural Center",
            "Parque de los Periodistas",
            "Ciénaga",
        ]

    def test_a_state_or_region_segment_alone_is_kept(self):
        places = [_place("Finca La Gabriela", "Vereda El Tigre, Magdalena, Colombia")]
        kept, dropped = drop_off_trip_expansion_places(_TRIP_0312, 0, places, _known_0312())
        assert [p["name"] for p in kept] == ["Finca La Gabriela"] and dropped == []

    def test_a_trip_city_still_refiles_and_is_never_dropped(self):
        place = _place("Puerto de Santa Marta", "Carrera 1, Santa Marta, Colombia")
        kept, moved = refile_expansion_places(_TRIP_0312, 0, [place])
        assert moved == {1: [place]} and kept == []
        kept, dropped = drop_off_trip_expansion_places(_TRIP_0312, 0, [place], _known_0312())
        assert kept == [place] and dropped == [], "a trip city is the re-file's job, never a drop"

    def test_own_city_evidence_wins_over_an_off_trip_city_in_the_same_address(self):
        place = _place("Bogotá Street Café", "Calle Bogotá, Aracataca, Colombia")
        place["address"] = "Calle 10, Bogotá, Aracataca, Colombia"
        kept, dropped = drop_off_trip_expansion_places(_TRIP_0312, 0, [place], _known_0312())
        assert kept == [place] and dropped == []

    def test_an_off_trip_city_the_job_never_discovered_is_kept(self):
        place = _place("Off Trip", "Via 40, Barranquilla, Colombia")
        kept, dropped = drop_off_trip_expansion_places(_TRIP_0312, 0, [place], _known_0312())
        assert kept == [place] and dropped == []

    def test_a_same_named_city_in_another_country_is_not_a_match(self):
        known = [{"name": "Córdoba", "country": "Argentina"}]
        place = _place("Mezquita", "Calle Torrijos, Córdoba, Spain")
        trip = [_city("Sevilla", [], country="Spain")]
        kept, dropped = drop_off_trip_expansion_places(trip, 0, [place], known)
        assert kept == [place] and dropped == []

    def test_a_us_state_name_never_counts_as_a_city(self):
        known = [{"name": "Washington", "country": "USA"}]
        trip = [_city("Seattle", [], country="USA")]
        place = _place("Pike Place Market", "85 Pike St, Seattle, Washington, USA")
        place2 = _place("Some Inn", "Main St, Leavenworth, Washington, USA")
        kept, dropped = drop_off_trip_expansion_places(trip, 0, [place, place2], known)
        assert kept == [place, place2] and dropped == []

    def test_missing_address_keeps_the_place(self):
        place = _place("No Address")
        kept, dropped = drop_off_trip_expansion_places(_TRIP_0312, 0, [place], _known_0312())
        assert kept == [place] and dropped == []

    def test_malformed_address_keeps_the_place(self):
        for address in ("Bogotá", 42, ["Bogotá", "Colombia"], {"city": "Bogotá"}, " , ,"):
            place = _place("Odd")
            place["address"] = address
            kept, dropped = drop_off_trip_expansion_places(_TRIP_0312, 0, [place], _known_0312())
            assert kept == [place] and dropped == [], address

    def test_an_empty_discovery_city_list_keeps_every_place(self):
        kept, dropped = drop_off_trip_expansion_places(_TRIP_0312, 0, _EXPANSION_0312, [])
        assert kept == _EXPANSION_0312 and dropped == []
        assert job_known_cities(None, None) == []

    def test_every_place_dropped_leaves_an_empty_list_not_an_error(self):
        kept, dropped = drop_off_trip_expansion_places(_TRIP_0312, 0, _EXPANSION_0312[:3], _known_0312())
        assert kept == [] and len(dropped) == 3

    def test_each_drop_is_logged_with_the_named_city(self):
        with capture_logs() as logs:
            drop_off_trip_expansion_places(_TRIP_0312, 0, _EXPANSION_0312[:1], _known_0312())
        drops = [e for e in logs if e["event"] == "stop_city_mismatch_dropped"]
        assert drops == [
            {
                "event": "stop_city_mismatch_dropped",
                "log_level": "warning",
                "stop": "Gabriel García Márquez Cultural Center",
                "filed_under": "Aracataca",
                "named_city": "Bogotá",
                "path": "expansion",
            }
        ]

    def test_bad_home_index_keeps_everything(self):
        kept, dropped = drop_off_trip_expansion_places(_TRIP_0312, 7, _EXPANSION_0312, _known_0312())
        assert kept == _EXPANSION_0312 and dropped == []


class TestJobKnownCities:
    def test_reads_every_region_and_the_city_researcher(self):
        cd = {"cities": [{"name": "Barranquilla", "country": "Colombia", "relevance": "r"}]}
        names = [c["name"] for c in job_known_cities(_REGION_ANALYSIS_0312, cd)]
        assert names == ["Aracataca", "Santa Marta", "Ciénaga", "Bogotá", "Barranquilla"]

    def test_reads_a_json_string_payload(self):
        import json

        names = [c["name"] for c in job_known_cities(json.dumps(_REGION_ANALYSIS_0312), "not json")]
        assert "Bogotá" in names

    def test_unreadable_payloads_contribute_nothing(self):
        for bad in (None, "", "[]", 3, [], {"regions": "x"}, {"regions": [None, {"cities": [None, {"name": ""}]}]}):
            assert job_known_cities(bad, bad) == [], bad


def test_composition_does_not_drop_an_off_trip_city():
    """The composition path is unchanged: reconcile never drops a stop for an off-trip city."""
    itinerary = {"cities": [_city("Aracataca", [_place("GGM Cultural Center", "Calle 11, Bogotá, Colombia")])]}
    out = reconcile_stop_city_grouping(itinerary)
    assert [s["name"] for s in out["cities"][0]["stops"]] == ["GGM Cultural Center"]


_SEED_0312 = {"cities": _TRIP_0312, "summary_text": "A Macondo journey."}


def _delta(places):
    return {
        SessionStateKeys.LAST_EXPANSION: {"parent_city": "Aracataca", "places": places, "suggestions": []}
    }


async def _run_expand(monkeypatch, job_id, places):
    service = create_session_service(use_database=False)
    executor, ex = _make_executor(monkeypatch, service)
    monkeypatch.setattr(ex, "Runner", _fake_expansion_runner(_delta(places)))
    await service.create_session(
        app_name=APP_NAME,
        user_id="default",
        session_id=job_id,
        state={
            SessionStateKeys.FINAL_ITINERARY: _SEED_0312,
            SessionStateKeys.REGION_ANALYSIS: _REGION_ANALYSIS_0312,
            SessionStateKeys.LAST_SUGGESTIONS: [
                {"id": "chip-1", "label": "More literary landmarks", "action_prompt": "Find more literary landmarks in Aracataca"}
            ],
            SessionStateKeys.BOOK_TITLE: "One Hundred Years of Solitude",
            SessionStateKeys.AUTHOR: "Gabriel García Márquez",
        },
    )
    events = await _drain(
        executor.expand(
            job_id=job_id,
            action_id="chip-1",
            action_label="More literary landmarks",
            action_prompt="Find more literary landmarks in Aracataca",
        )
    )
    final = await service.get_session(app_name=APP_NAME, user_id="default", session_id=job_id)
    return events, final


class TestExpandDropsOffTripPlaces:
    async def test_replay_of_the_2026_12_03_chip(self, monkeypatch):
        events, final = await _run_expand(monkeypatch, "job-expansion-103-a", _EXPANSION_0312)
        ready = [e for e in events if isinstance(e, ExpansionReady)]
        assert len(ready) == 1, events
        assert [p["name"] for p in ready[0].places] == ["Estación del Tren de Aracataca", "Casa del Telegrafista"]
        saved = {
            c["name"]: [s["name"] for s in c["stops"]]
            for c in final.state[SessionStateKeys.FINAL_ITINERARY]["cities"]
        }
        assert saved["Aracataca"] == [
            "Casa Museo Gabriel García Márquez",
            "Estación del Tren de Aracataca",
            "Casa del Telegrafista",
        ]
        everywhere = [s for stops in saved.values() for s in stops]
        for gone in ("Gabriel García Márquez Cultural Center", "Parque de los Periodistas", "Ciénaga"):
            assert gone not in everywhere

    async def test_every_place_dropped_answers_like_an_empty_expansion(self, monkeypatch):
        events, final = await _run_expand(monkeypatch, "job-expansion-103-b", _EXPANSION_0312[:3])
        ready = [e for e in events if isinstance(e, ExpansionReady)]
        assert len(ready) == 1, events
        assert ready[0].places == []
        assert not [e for e in events if type(e).__name__ == "WorkflowError"]
        saved = final.state[SessionStateKeys.FINAL_ITINERARY]["cities"][0]["stops"]
        assert [s["name"] for s in saved] == ["Casa Museo Gabriel García Márquez"]
