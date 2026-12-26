"""Control characters in composed text (storyland-ai-private#99).

The 2026-11-25 v7 eval run (Langfuse trace 3d76dff3) composed "S\\u0006dermalm",
"G\\u0006tgatan" and "Ryssg\\u0006rden": the model's raw JSON carried the escape,
and json.loads decoded it. These tests use that run's shapes.
"""

import json
from types import SimpleNamespace

import structlog

from common.control_chars import count_control_chars, strip_control_chars
from core.extraction import extract_itinerary_from_response
from evaluation.tools.run_scheduled_eval import CONTROL_CHARS_DEFECT, count_defects
from plugins.langfuse_plugin import LangfusePlugin


def _envelope(stop_name, summary, tip, chip_label="More in Stockholm"):
    return {
        "itinerary": {
            "summary_text": summary,
            "cities": [
                {
                    "name": "Stockholm",
                    "country": "Sweden",
                    "days_suggested": 2,
                    "overview": "Lines:\n\tone\ttab",
                    "stops": [
                        {
                            "name": stop_name,
                            "type": "landmark",
                            "reason": "Blomkvist walks here.",
                            "time_of_day": "morning",
                            "match_type": "thematic",
                            "notes": tip,
                        }
                    ],
                }
            ],
        },
        "suggestions": [{"id": "more", "label": chip_label, "action_prompt": "Add more stops in Stockholm"}],
    }


DIRTY = _envelope("S\x06dermalm", "Walk G\x06tgatan to the island.", "Go early to Ryssg\x06rden.")
CLEAN = _envelope("Södermalm", "Walk Götgatan to the island.", "Go early to Ryssgården, café first.")


def _accessor(envelope):
    return SimpleNamespace(
        grounding_research_text="",
        all_discovery_unverified=False,
        work_kind="book",
        composer_envelope=envelope,
        final_itinerary=None,
        last_expansion=None,
        book_context=None,
    )


def _texts(itinerary, suggestions):
    stop = itinerary["cities"][0]["stops"][0]
    return stop["name"], itinerary["summary_text"], stop["notes"], itinerary["cities"][0]["overview"], suggestions[0]["label"]


class TestStrip:
    def test_removes_c0_and_del_but_keeps_newline_and_tab(self):
        value = {"a": "x\x00y\x1fz\x7f\r", "b": ["keep\n\tthis", {"c": "S\x06dermalm"}]}
        clean, hits = strip_control_chars(value)
        assert clean == {"a": "xyz", "b": ["keep\n\tthis", {"c": "Sdermalm"}]}
        assert hits == [("a", 4), ("b[1].c", 1)]

    def test_clean_unicode_comes_back_unchanged(self):
        clean, hits = strip_control_chars(CLEAN)
        assert hits == []
        assert clean is CLEAN
        assert json.dumps(clean, ensure_ascii=False) == json.dumps(CLEAN, ensure_ascii=False)

    def test_counts_escapes_in_a_raw_json_answer(self):
        # How the model wrote it: the escape, not the character.
        raw = json.dumps(DIRTY)
        assert "\\u0006" in raw and "\x06" not in raw
        assert count_control_chars(raw) == 3
        assert count_control_chars(json.dumps(CLEAN, ensure_ascii=False)) == 0
        assert count_control_chars("plain words, not json") == 0
        assert count_control_chars("bad\x06text") == 1


class TestComposedJourney:
    def test_every_field_is_cleaned_and_logged_once_without_text(self):
        with structlog.testing.capture_logs() as logs:
            result = extract_itinerary_from_response(None, _accessor(json.loads(json.dumps(DIRTY))))
        assert result is not None
        name, summary, tip, overview, _label = _texts(*result)
        assert (name, summary, tip) == ("Sdermalm", "Walk Gtgatan to the island.", "Go early to Ryssgrden.")
        assert overview == "Lines:\n\tone\ttab"
        warnings = [e for e in logs if e["event"] == "composer_control_chars_stripped"]
        assert len(warnings) == 1
        assert warnings[0]["count"] == 3
        assert sorted(warnings[0]["fields"]) == [
            "itinerary.cities[0].stops[0].name",
            "itinerary.cities[0].stops[0].notes",
            "itinerary.summary_text",
        ]
        # No reader text in the log line.
        assert "dermalm" not in json.dumps(warnings[0])

    def test_a_suggestion_chip_is_cleaned_too(self):
        envelope = _envelope("Södermalm", "s", None, chip_label="More in S\x06dermalm")
        with structlog.testing.capture_logs() as logs:
            _itinerary, suggestions = extract_itinerary_from_response(None, _accessor(envelope))
        assert suggestions[0]["label"] == "More in Sdermalm"
        assert [e["fields"] for e in logs if e["event"] == "composer_control_chars_stripped"] == [["suggestions[0].label"]]

    def test_a_clean_journey_keeps_its_letters_and_logs_nothing(self):
        with structlog.testing.capture_logs() as logs:
            itinerary, suggestions = extract_itinerary_from_response(None, _accessor(json.loads(json.dumps(CLEAN))))
        assert _texts(itinerary, suggestions)[:3] == ("Södermalm", "Walk Götgatan to the island.", "Go early to Ryssgården, café first.")
        assert not [e for e in logs if e["event"] == "composer_control_chars_stripped"]


class TestTextAddedAfterTheFirstPass:
    """Codex on ai#390: steps late in _finalize add text from discovery and research."""

    def test_the_screen_world_name_from_research_is_cleaned(self):
        accessor = _accessor(json.loads(json.dumps(CLEAN)))
        accessor.work_kind = "series"
        accessor.book_context = {"is_fictional_world": True, "world_name": "Wes\x06teros"}
        with structlog.testing.capture_logs() as logs:
            result = extract_itinerary_from_response(None, accessor)
        assert result is not None
        itinerary, _suggestions = result
        assert itinerary["world_name"] == "Westeros"
        warnings = [e for e in logs if e["event"] == "composer_control_chars_stripped"]
        assert [w["fields"] for w in warnings] == [["itinerary.world_name"]]
        assert "Westeros" not in json.dumps(warnings[0])

    def test_dirty_composer_text_and_a_dirty_world_name_make_one_log_line(self):
        accessor = _accessor(json.loads(json.dumps(DIRTY)))
        accessor.work_kind = "series"
        accessor.book_context = {"is_fictional_world": True, "world_name": "Wes\x06teros"}
        with structlog.testing.capture_logs() as logs:
            result = extract_itinerary_from_response(None, accessor)
        assert result is not None and result[0]["world_name"] == "Westeros"
        warnings = [e for e in logs if e["event"] == "composer_control_chars_stripped"]
        assert len(warnings) == 1
        assert "itinerary.world_name" in warnings[0]["fields"]


class TestEvalDefect:
    def test_a_case_with_control_chars_counts_as_a_defect(self):
        cases = [{"control_chars": 3}, {"control_chars": 0}, {}, {"control_chars": 1, "defect": "other"}]
        assert count_defects(cases) == {CONTROL_CHARS_DEFECT: 2, "other": 1}

    def test_clean_cases_add_no_defect(self):
        assert count_defects([{"control_chars": count_control_chars(CLEAN)}]) == {}
        assert count_control_chars(DIRTY) == 3


class _Root:
    trace_id = "trace-99"

    def update(self, **kwargs):
        pass

    def end(self):
        pass


class _Client:
    def __init__(self):
        self.scores = []

    def create_score(self, **kwargs):
        self.scores.append(kwargs)


def _plugin(final_text):
    plugin = LangfusePlugin(secret_key=None, public_key=None, host=None)
    plugin.enabled = True
    plugin.client = _Client()
    plugin._current_trace = _Root()
    plugin._final_response_text = final_text
    return plugin


class TestLangfuseScore:
    async def test_a_trace_whose_answer_had_control_chars_gets_a_score(self):
        plugin = _plugin(json.dumps(DIRTY))
        await plugin.after_run_callback(invocation_context=SimpleNamespace())
        assert plugin.client.scores == [
            {"name": "control_chars_in_output", "value": 3, "trace_id": "trace-99", "data_type": "NUMERIC"}
        ]

    async def test_a_clean_answer_gets_no_score(self):
        plugin = _plugin(json.dumps(CLEAN, ensure_ascii=False))
        await plugin.after_run_callback(invocation_context=SimpleNamespace())
        assert plugin.client.scores == []


# --- ai-private#184: a name reaches the model with its own letters -------------------------------

BJERKEBAEK = "Bjerkebæk"


async def test_no_agent_is_sent_an_escaped_letter(monkeypatch):
    """Kristin Lavransdatter, 2026-12-24: sent "Bjerkeb\\\\u00e6k", the composer wrote "Bjerkebk"."""
    from tests.unit.test_research_store import ScriptedLlm
    from tests.unit.test_side_flow_cache import FlowDesk, _envelope as answer, errors, job_of

    sent, real = [], ScriptedLlm.generate_content_async

    async def watched(self, llm_request, stream=False):
        sent.append("\n".join(p.text for c in llm_request.contents for p in c.parts or [] if p.text))
        async for response in real(self, llm_request, stream):
            yield response

    monkeypatch.setattr(ScriptedLlm, "generate_content_async", watched)
    desk = FlowDesk(monkeypatch)
    desk.answers["city_formatter"] = {"cities": [{"name": "Jørundgård", "country": "Norway", "relevance": "Kristin's farm."}]}
    desk.answers["landmark_formatter"] = {"landmarks": [
        {"name": BJERKEBAEK, "city": "Jørundgård", "connection": "Sigrid Undset wrote here."}]}
    desk.answers["region_analyzer"]["regions"][0].update(cities=[{"name": "Jørundgård", "country": "Norway"}])
    desk.answers["trip_composer"] = answer("Jørundgård", BJERKEBAEK)
    events, _calls = await desk.run("discover", "Kristin Lavransdatter", "Sigrid Undset")
    events, _calls = await desk.run("compose", job_of(events), [1])
    assert not errors(events)
    assert BJERKEBAEK in sent[-1] and "Jørundgård" in sent[-1], "the composer is the last one asked"
    assert not [text for text in sent if "\\u" in text]


def test_a_broken_half_character_cannot_stop_the_request():
    """Escapes also hid a lone surrogate, which no request can carry as UTF-8."""
    from core.prompts import build_composition_prompt

    prompt = build_composition_prompt("t", "a", [{"region_name": "Sel \ud83d Øst"}], book_context={"a": "\udc00"})
    prompt.encode("utf-8")
    assert "Øst" in prompt
