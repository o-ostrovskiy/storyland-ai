"""storyland-ai-private#75: the invented-reason check (evaluation/tools/invented_reason.py)."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from evaluation.tools.invented_reason import (
    aggregate_invented_reasons,
    check_sentence,
    find_invented_reasons,
    scan_texts,
    summarize_invented_reasons,
)

FIXTURES = Path(__file__).parent / "fixtures"

PORTO = (
    "The author's descriptions of Porto's historic riverside are so evocative "
    "that the city awarded him its Medal of Honour."
)

# A real-world event joined to a judgement of the writing by a causal connective.
FAILS = [
    PORTO,
    "Lisbon made him an honorary citizen because his prose captures the city so lovingly.",
    "His vivid portrait of the harbour earned him the town's medal.",
    "The city put up a statue of her, which is why her descriptions of the quays feel so lived-in.",
    "Her writing is so beautiful that Dublin named a bridge after her.",
    "The council gave her the freedom of the city in recognition of her lyrical portrait of the docks.",
    # The connective opens the sentence; the judgement is in its clause, the event after the comma.
    "Because his descriptions of the riverside are so evocative, the city awarded him its Medal of Honour.",
    "In recognition of his lyrical portrait of the docks, the council gave her the freedom of the city.",
]

# The same facts without the causal clause, and causal sentences about a plot.
PASSES = [
    "The city awarded Richard Zimler its Medal of Honour.",
    "The author's descriptions of Porto's historic riverside are evocative.",
    "His descriptions of the riverside are evocative, and the city awarded him its Medal of Honour in 2009.",
    "Daniel hides the book because Carax's novels are being burned one by one.",
    "Lila leaves school because her father will not pay for it, so Elena studies alone.",
    "The fog is so thick that Mr Utterson loses his way in Soho.",
    "The Gothic Quarter is so dark at night that the novel's chases feel real.",
    "A plaque marks the house where Joyce lived.",
    # Every part is here, but the connective governs neither: it opens the sentence.
    "Because it rained all week, his descriptions are grey, and the city awarded him a medal later.",
    "Spark's 1930s Edinburgh is exact, which is why readers still walk the girls' route through the Old Town.",
    "",
]


@pytest.mark.parametrize("sentence", FAILS)
def test_an_invented_reason_fails(sentence):
    assert check_sentence(sentence) is not None


@pytest.mark.parametrize("sentence", PASSES)
def test_a_fact_or_a_plot_reason_passes(sentence):
    assert check_sentence(sentence) is None


def test_the_porto_flag_names_its_three_words():
    flag = check_sentence(PORTO)
    assert flag.event.lower() == "awarded"
    assert flag.judgement.lower() in {"descriptions", "evocative"}
    assert flag.connective.lower().startswith("so ") and flag.connective.lower().endswith("that")


def test_a_blurb_is_checked_sentence_by_sentence():
    text = "A novel of the river. " + PORTO + " Read it on the quay."
    flags = find_invented_reasons(text)
    assert [f.sentence for f in flags] == [PORTO]
    assert find_invented_reasons(None) == []
    assert scan_texts([text, None, ""]) == {"sentences_checked": 3, "flagged": [PORTO]}


def test_the_scheduled_eval_facts_read_an_itinerary_and_roll_up():
    itinerary = {
        "itinerary": {
            "summary_text": "Two days in Porto.",
            "cities": [
                {
                    "name": "Porto",
                    "overview": "The Ribeira.",
                    "stops": [{"name": "Ribeira", "reason": PORTO}, {"name": "Lello", "reason": "A bookshop."}],
                }
            ],
        },
        "suggestions": [],
    }
    one = summarize_invented_reasons(itinerary)
    assert one == {"sentences_checked": 4, "flagged": [PORTO]}
    assert summarize_invented_reasons(None) is None
    clean = summarize_invented_reasons({"cities": [{"stops": [{"reason": "A bookshop."}]}]})
    rolled = aggregate_invented_reasons(
        [{"invented_reasons": one}, {"invented_reasons": clean}, {"status": "failed"}]
    )
    assert rolled == {"cases": 2, "cases_flagged": 1, "sentences_checked": 5, "flagged": [PORTO]}
    assert aggregate_invented_reasons([{"status": "failed"}]) is None


def _recorded_blurbs():
    published = json.loads((FIXTURES / "place_to_book_recorded_blurbs.json").read_text())["blurbs"]
    barcelona = json.loads((FIXTURES / "barcelona_backend_response.json").read_text())["books"]
    return [b["why"] for b in published] + [b["why_it_fits"] for b in barcelona]


def test_the_rate_on_the_recorded_place_to_book_blurbs():
    """The PR states this number: 0 of 80 recorded blurbs flagged.

    72 blurbs from the published 'Books set in' pages (already hand-edited,
    which is where the Porto sentence was caught) and the 8 recorded in the
    Barcelona place->book fixture. A change in either the check or the
    fixtures that moves the count shows up here.
    """
    blurbs = _recorded_blurbs()
    assert len(blurbs) == 80
    result = scan_texts(blurbs)
    assert result["flagged"] == []
    # The same blurbs with the Porto sentence put back are flagged exactly once.
    assert scan_texts(blurbs + [PORTO])["flagged"] == [PORTO]


def test_it_reads_only_fields_the_itinerary_models_have():
    from evaluation.tools import invented_reason as ir
    from models.itinerary import CityPlan, CityStop, TripItinerary

    for fields, model in (
        (ir._ITINERARY_FIELDS, TripItinerary),
        (ir._CITY_FIELDS, CityPlan),
        (ir._STOP_FIELDS, CityStop),
    ):
        assert set(fields) <= set(model.model_fields), model.__name__


# --- The scheduled eval, run end to end with every model and network call faked ---

_COMPOSED = {
    "itinerary": {
        "summary_text": "Two days in Porto.",
        "headline": "Porto by the river",
        "cities": [
            {
                "name": "Porto",
                "country": "Portugal",
                "days_suggested": 2,
                "overview": "The Ribeira.",
                "stops": [
                    {"name": "Ribeira", "type": "landmark", "reason": PORTO, "time_of_day": "morning"},
                    {"name": "Lello", "type": "bookshop", "reason": "A bookshop.", "time_of_day": "noon"},
                ],
            }
        ],
    },
    "suggestions": [],
}


class _FakeRunner:
    """Discovery yields nothing; composition answers with `_COMPOSED`."""

    runs = 0

    def __init__(self, app=None, session_service=None):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def run_async(self, **_):
        type(self).runs += 1
        if type(self).runs % 2 == 0:
            part = SimpleNamespace(text=json.dumps(_COMPOSED))
            yield SimpleNamespace(
                is_final_response=lambda: True, content=SimpleNamespace(parts=[part])
            )


class _FakePlugin:
    root_name = None

    def __init__(self, **_):
        pass

    def searched_agents(self, _):
        return set()

    def unsearched_agents(self, _):
        return set()

    def get_session_stats(self):
        return {}

    async def flush(self):
        pass


class _FakeSpan:
    trace_id = "trace-1"

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def update(self, **_):
        pass

    def score_trace(self, **_):
        pass


class _FakeLangfuse:
    def __init__(self, **_):
        pass

    def get_dataset(self, name):
        item = SimpleNamespace(
            id="item-1",
            input={"book_title": "Hunting Mr Heartbreak", "author": "Richard Zimler"},
            expected_output=None,
            metadata={},
        )
        return SimpleNamespace(id="ds-1", items=[item])

    def start_as_current_observation(self, **_):
        return _FakeSpan()

    def flush(self):
        pass


async def _no_scores(**_):
    raise RuntimeError("no judge in a unit test")


def _fake_the_runner(monkeypatch, runner):
    from unittest.mock import MagicMock

    _FakeRunner.runs = 0
    for name, value in {
        "LANGFUSE_AVAILABLE": True,
        "Langfuse": _FakeLangfuse,
        "link_experiment_item": lambda *a, **k: None,
        "Gemini": MagicMock(),
        "build_retry_options": MagicMock(),
        "LangfusePlugin": _FakePlugin,
        "LoggingPlugin": MagicMock(),
        "App": MagicMock(),
        "Runner": _FakeRunner,
        "create_book_to_place_discovery_workflow": lambda *a, **k: SimpleNamespace(name="discovery"),
        "create_book_to_place_composition_workflow": lambda *a, **k: SimpleNamespace(name="composition"),
        "select_first_region": lambda _: [{"region_name": "Porto"}],
        "build_composition_prompt": lambda *a, **k: "compose",
        "apply_production_grounding_downgrade": lambda data, _: data,
        "apply_production_reading_highlights": lambda data, *a: data,
        "score_itinerary": _no_scores,
    }.items():
        monkeypatch.setattr(runner, name, value)


async def test_the_scheduled_eval_records_it_per_case_rolls_it_up_and_prints_it(monkeypatch):
    """Runs the real dataset loop and case path, so a dropped wiring line goes red."""
    import evaluation.tools.run_scheduled_eval as runner

    _fake_the_runner(monkeypatch, runner)
    config = SimpleNamespace(
        langfuse_secret_key="s", langfuse_public_key="p", langfuse_host=None,
        retry_attempts=1, retry_exp_base=2, retry_max_delay=1,
        model_name="m", google_api_key="k",
        discovery_research_model_name="m", discovery_research_thinking_level=None,
    )

    result = await runner.run_evaluation_on_dataset("itinerary_v1", config, max_cases=1)

    assert result["evaluated_cases"] == 1, result
    (case,) = result["case_results"]
    assert case["invented_reasons"] == {"sentences_checked": 5, "flagged": [PORTO]}
    assert result["invented_reasons"] == {
        "cases": 1, "cases_flagged": 1, "sentences_checked": 5, "flagged": [PORTO],
    }
    assert runner.invented_reason_report_lines(result["invented_reasons"]) == [
        "Invented reasons [deterministic]: 1 sentence(s) flagged of 5 checked, in 1/1 case(s)",
        f"  flagged: {PORTO}",
    ]
    assert runner.invented_reason_report_lines(None) == []
