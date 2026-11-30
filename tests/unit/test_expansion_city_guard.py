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
from core.extraction import reconcile_stop_city_grouping, refile_expansion_places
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
