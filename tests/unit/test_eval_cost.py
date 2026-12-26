"""ai-private#160: evals research with prod's model, compose one region, can batch
the judge, and tag (or skip) their traces. Every client here is a fake."""

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from google.genai import types

from evaluation.tools import run_book_recommendation_eval as bookrec
from evaluation.tools import run_place_recall_eval as recall
from evaluation.tools import run_scheduled_eval as scheduled
from evaluation.tools import run_screen_eval as screen
from evaluation.tools.batch_judge import MAX_POLL_FAILURES, BatchJudge, BatchJudgeError, BatchRequestError, prompt_key
from evaluation.tools.eval_tracing import configure_tracing, tracing_enabled
from evaluation.tools.research_source import research_model_meta
from tests.unit.test_invented_reason import _fake_the_runner


@pytest.fixture(autouse=True)
def _restore_env(monkeypatch):
    """configure_tracing writes os.environ; setting each variable first makes monkeypatch restore it."""
    monkeypatch.setenv("LANGFUSE_TRACING_ENVIRONMENT", "")
    monkeypatch.setenv("LANGFUSE_TRACING_ENABLED", "false")  # the suite's export guard stays on
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: True)
    for var in ("DISCOVERY_RESEARCH_MODEL_NAME", "DISCOVERY_RESEARCH_THINKING_LEVEL", "MODEL_NAME"):
        monkeypatch.delenv(var, raising=False)


def _config(**overrides):
    return SimpleNamespace(**{
        "langfuse_secret_key": "s", "langfuse_public_key": "p", "langfuse_host": None,
        "retry_attempts": 1, "retry_exp_base": 2, "retry_max_delay": 1, "google_api_key": "k",
        "model_name": "gemini-3.1-flash-lite", "discovery_research_model_name": "gemini-3.1-flash-lite",
        "discovery_research_thinking_level": None, **overrides,
    })


# --- 1. the research model -------------------------------------------------

def _models(workflow):
    nodes = {n.name: n for e in workflow.graph.edges for n in (e.from_node, e.to_node) if getattr(n, "model", None)}
    return {
        name: (n.model.model, getattr(getattr(n.generate_content_config, "thinking_config", None), "thinking_level", None))
        for name, n in nodes.items()
    }


def test_only_the_place_researchers_get_the_research_model_and_thinking_level():
    config = _config(discovery_research_model_name="gemini-3.8-flash", discovery_research_thinking_level="low")
    workflow = scheduled.build_discovery_workflow(config, scheduled.build_model(config), "Ulysses", "James Joyce")
    models = _models(workflow)
    for name in ("city_researcher", "landmark_researcher"):
        assert models.pop(name) == ("gemini-3.8-flash", types.ThinkingLevel.LOW)
    assert len(models) == 7
    assert set(models.values()) == {("gemini-3.1-flash-lite", None)}


def test_the_eval_wires_the_workflow_as_the_service_does(monkeypatch):
    """Same config in, same models out, so the two cannot drift apart again."""
    from core.executor import WorkflowExecutor
    from core.types import ExecutorConfig

    config = _config(discovery_research_model_name="gemini-3.8-flash", discovery_research_thinking_level="low")
    service = WorkflowExecutor(ExecutorConfig(
        model_name=config.model_name, google_api_key="k", use_database=False, cache_enabled=False,
        discovery_research_model_name=config.discovery_research_model_name,
        discovery_research_thinking_level=config.discovery_research_thinking_level,
    ))
    seen = {}
    monkeypatch.setattr(scheduled, "create_book_to_place_discovery_workflow", lambda model, **k: seen.update(k))
    scheduled.build_discovery_workflow(config, scheduled.build_model(config), "T", "A")
    assert seen["research_model"].model == service._research_model.model
    assert seen["research_thinking_level"] == service._research_thinking_level


def test_research_stamp_reads_the_services_variables(monkeypatch):
    assert research_model_meta() == {"research_model": "gemini-3.1-flash-lite", "research_thinking_level": None}
    monkeypatch.setenv("DISCOVERY_RESEARCH_MODEL_NAME", "gemini-3.8-flash")
    monkeypatch.setenv("DISCOVERY_RESEARCH_THINKING_LEVEL", "LOW")
    assert research_model_meta() == {"research_model": "gemini-3.8-flash", "research_thinking_level": "low"}


@pytest.mark.parametrize("saved, expected", [
    ({"_meta": {"research_model": "gemini-3.8-flash", "research_thinking_level": "low"}}, ("gemini-3.8-flash", "low")),
    ({}, (None, None)),
])
def test_scoring_a_saved_file_stamps_the_model_that_made_it(saved, expected, tmp_path, monkeypatch):
    monkeypatch.setenv("DISCOVERY_RESEARCH_MODEL_NAME", "this-process")
    outputs = tmp_path / "o.json"
    outputs.write_text(json.dumps(saved))
    screen.main(["--outputs", str(outputs), "--output-dir", str(tmp_path)])
    recall.main(["--outputs", str(outputs), "--no-judge", "--output-dir", str(tmp_path)])
    for pattern in ("screen_*.json", "place_recall_*.json"):
        (path,) = tmp_path.glob(pattern)
        summary = json.loads(path.read_text())
        assert (summary["research_model"], summary["research_thinking_level"]) == expected, pattern


def test_dry_run_prints_the_plan_and_calls_nothing(monkeypatch, capsys):
    config = _config(discovery_research_model_name="gemini-3.8-flash", discovery_research_thinking_level="low")
    monkeypatch.setattr(scheduled, "load_config", lambda: config)
    monkeypatch.setattr(scheduled, "run_all_evaluations", lambda **_: pytest.fail("a dry run must not run"))
    scheduled.main(["--dry-run", "--batch-judge"])
    out = capsys.readouterr().out
    assert "city_researcher: gemini-3.8-flash, thinking low + Google Search" in out
    assert "city_formatter: gemini-3.1-flash-lite\n" in out
    assert "(first region)" in out and "one batch job" in out


# --- 2. one region by default ----------------------------------------------

@pytest.mark.parametrize("argv, expected", [([], "first"), (["--region-selection", "all"], "all")])
def test_region_selection_default_is_the_first_region(argv, expected, monkeypatch):
    seen = {}

    async def fake_run(**kwargs):
        seen.update(kwargs)
        return []

    monkeypatch.setattr(scheduled, "run_all_evaluations", fake_run)
    scheduled.main(argv)
    assert seen["region_selection"] == expected


# --- 3. the batch judge -----------------------------------------------------

def _row(text=None, error=None, key=None):
    response = types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(parts=[types.Part(text=text)]))],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=1000, candidates_token_count=100, thoughts_token_count=400),
    ) if text is not None else None
    return types.InlinedResponse(
        response=response, error=types.JobError(message=error) if error else None,
        metadata={"key": key} if key else None,
    )


class FakeBatches:
    """``client.batches``: each job reads as running once, then ends."""

    def __init__(self, reply, state="JOB_STATE_SUCCEEDED", rows=None, poll_errors=0):
        self.reply, self.state, self.rows, self.poll_errors = reply, state, rows, poll_errors
        self.created = []
        self.polls = 0

    def create(self, *, model, src, config):
        self.created.append({"model": model, "src": src, "config": config})
        self.sent = [r["contents"][0]["parts"][0]["text"] for r in src]
        return types.BatchJob(name="batches/1", state="JOB_STATE_PENDING")

    def get(self, *, name):
        assert name == "batches/1"
        self.polls += 1
        if self.polls <= self.poll_errors:
            raise ConnectionError("blip")
        if self.polls == self.poll_errors + 1:
            return types.BatchJob(name=name, state="JOB_STATE_RUNNING")
        rows = self.rows if self.rows is not None else [self.reply(p) for p in self.sent]
        return types.BatchJob(name=name, state=self.state, dest=types.BatchJobDestination(inlined_responses=rows))


def _judge(tmp_path, batches, model="gemini-3.1-pro-preview", **kwargs):
    return BatchJudge(model, tmp_path / "batch_judge_1.json",
                      client=SimpleNamespace(batches=batches), sleep=lambda _: None, **kwargs)


def test_batch_sends_one_job_and_matches_answers_by_position(tmp_path):
    batches = FakeBatches(lambda p: _row(f"answer {p}", key=prompt_key(p)))
    judge = _judge(tmp_path, batches)
    assert judge.answer(["a", "b", "a"], json_mode=True) == {"a": "answer a", "b": "answer b"}
    (job,) = batches.created
    assert job["model"] == "gemini-3.1-pro-preview"
    assert [r["contents"][0]["parts"][0]["text"] for r in job["src"]] == ["a", "b"]
    assert job["src"][0]["config"] == {"temperature": 0.0, "response_mime_type": "application/json"}
    # 2 x 1000 input at $1 and 2 x 500 output (thinking included) at $6 per 1M.
    assert (judge.calls, judge.cost_usd()) == (2, 0.008)


@pytest.mark.parametrize("model, cost", [("gemini-3.8-flash", 0.0026), ("gemini-9-none", None)])
def test_a_batch_costs_half_the_price_of_the_model_that_ran(model, cost, tmp_path):
    """ai-private#116: the batch price was pro's for every judge."""
    judge = _judge(tmp_path, FakeBatches(lambda p: _row("x")), model=model)
    judge.answer(["a", "b"])
    assert judge.cost_usd() == cost


def test_the_request_shape_is_one_the_sdk_accepts(tmp_path):
    batches = FakeBatches(lambda p: _row("x"))
    _judge(tmp_path, batches).answer(["a"])
    request = types.InlinedRequest.model_validate(batches.created[0]["src"][0])
    assert request.config.temperature == 0.0 and request.metadata == {"key": prompt_key("a")}


def test_one_failed_request_does_not_lose_the_others(tmp_path):
    batches = FakeBatches(lambda p: _row(error="overloaded") if p == "a" else _row("fine"))
    answers = _judge(tmp_path, batches).answer(["a", "b"])
    assert isinstance(answers["a"], BatchRequestError) and "overloaded" in str(answers["a"])
    assert answers["b"] == "fine"


@pytest.mark.parametrize("batches, message", [
    (FakeBatches(None, state="JOB_STATE_EXPIRED", rows=[]), "JOB_STATE_EXPIRED"),
    (FakeBatches(None, rows=[_row("only one")]), "1 answers for 2 requests"),
    (FakeBatches(None, rows=[_row("b", key=prompt_key("b")), _row("a", key=prompt_key("a"))]), "out of order"),
    (FakeBatches(lambda p: _row("x"), poll_errors=MAX_POLL_FAILURES), "--batch-resume"),
])
def test_a_job_without_usable_answers_raises(batches, message, tmp_path):
    with pytest.raises(BatchJudgeError, match=message):
        _judge(tmp_path, batches).answer(["a", "b"])


def test_a_few_failed_status_checks_are_survived(tmp_path):
    batches = FakeBatches(lambda p: _row("x"), poll_errors=3)
    assert _judge(tmp_path, batches).answer(["a"]) == {"a": "x"}


def test_resume_reads_the_first_job_and_never_pays_for_a_second(tmp_path):
    stopped = FakeBatches(lambda p: _row("x"), poll_errors=MAX_POLL_FAILURES)
    with pytest.raises(BatchJudgeError):
        _judge(tmp_path, stopped).answer(["a"])
    job_file = str(tmp_path / "batch_judge_1.json")

    later = FakeBatches(None, rows=[_row("x")])
    assert _judge(tmp_path, later, resume=job_file).answer(["a"]) == {"a": "x"}
    assert later.created == []
    with pytest.raises(BatchJudgeError, match="other judge prompts"):
        _judge(tmp_path, later, resume=job_file).answer(["another prompt"])


def _recall_reply(prompt):
    if '"labels"' in prompt:
        n = len(re.findall(r"^\s*\[?\d+", prompt, flags=re.M))
        return json.dumps({"labels": [{"stop": i, "label": "scene"} for i in range(n)]})
    return json.dumps({"matches": [{"ref": 0, "stop": 0}]})


def _recall_files(tmp_path):
    case = {
        "eval_id": "b1", "book_title": "Book", "author": "A", "shape": "city",
        "expected_output": {"gold_places": [
            {"name": "Griboyedov House", "aliases": [], "city": "Moscow", "label": "IN_BOOK"},
            {"name": "Patriarch Ponds", "aliases": [], "city": "Moscow", "label": "IN_BOOK"},
        ]},
    }
    stops = [{"name": "Herzen House", "reason": "r"}, {"name": "Patriarch Ponds", "reason": "r"}]
    output = {"status": "ok", "research": "live", "landmark_discovery": {"landmarks": []},
              "itineraries": [{"cities": [{"name": "Moscow", "stops": stops}]}]}
    (tmp_path / "e.json").write_text(json.dumps({"eval_cases": [case]}))
    (tmp_path / "o.json").write_text(json.dumps({"b1": output}))
    return ["--outputs", str(tmp_path / "o.json"), "--evalset", str(tmp_path / "e.json"), "--output-dir", str(tmp_path)]


def test_place_recall_scores_the_same_in_a_batch_as_one_at_a_time(tmp_path, monkeypatch):
    argv = _recall_files(tmp_path)
    cases = recall.load_cases(str(tmp_path / "e.json"))
    one_at_a_time = recall.score_outputs(cases, json.loads((tmp_path / "o.json").read_text()), judge=_recall_reply)

    batches = FakeBatches(lambda p: _row(_recall_reply(p)))
    monkeypatch.setenv("GOOGLE_API_KEY", "k")
    monkeypatch.setattr(recall, "make_judge", lambda *a: _judge(tmp_path, batches))
    assert recall.main([*argv, "--batch-judge"]) == 0
    (path,) = tmp_path.glob("place_recall_*.json")
    summary = json.loads(path.read_text())
    assert summary["case_results"] == one_at_a_time
    assert summary["metrics"]["route"]["recall_in_book"] == 1.0  # the alias match came from the judge
    assert summary["judge_batch"] is True and summary["judge_calls"] == 2
    assert len(batches.created) == 1


def test_place_recall_leaves_a_book_unscored_when_its_request_failed(tmp_path, monkeypatch):
    argv = _recall_files(tmp_path)
    monkeypatch.setenv("GOOGLE_API_KEY", "k")
    monkeypatch.setattr(
        recall, "make_judge", lambda *a: _judge(tmp_path, FakeBatches(lambda p: _row(error="overloaded"))))
    assert recall.main([*argv, "--batch-judge"]) == 1  # an unscored book blocks the release
    (path,) = tmp_path.glob("place_recall_*.json")
    (case,) = json.loads(path.read_text())["case_results"]
    assert case["status"] == "skipped" and "overloaded" in case["reason"]


def test_book_recommendation_batches_its_judge(tmp_path, monkeypatch):
    from tests.unit.test_book_recommendation_eval import CASE, GOOD, LIBRARY, _judge_all

    (tmp_path / "e.json").write_text(json.dumps({"eval_cases": [CASE]}))
    (tmp_path / "o.json").write_text(json.dumps({CASE["eval_id"]: {"recommendations": GOOD}}))
    batches = FakeBatches(lambda p: _row(_judge_all()(p)))
    monkeypatch.setenv("GOOGLE_API_KEY", "k")
    monkeypatch.setattr(recall, "make_judge", lambda *a: _judge(tmp_path, batches))
    argv = ["--outputs", str(tmp_path / "o.json"), "--evalset", str(tmp_path / "e.json"), "--output-dir", str(tmp_path)]
    assert bookrec.main([*argv, "--batch-judge"], library=LIBRARY) == 0
    assert len(batches.created) == 1


@pytest.mark.parametrize("main", [recall.main, bookrec.main])
@pytest.mark.parametrize("argv", [["--batch-judge", "--no-judge"], ["--batch-resume", "job.json"]])
def test_impossible_batch_combinations_are_refused_before_anything_runs(main, argv):
    with pytest.raises(SystemExit) as exit_info:
        main(argv)
    assert exit_info.value.code == 2


# --- the itinerary runner, end to end with fakes ---------------------------

SCORES = {"book_relevance": 5, "completeness": 4, "actionability": 4, "geographical_accuracy": 5, "engagement": 4}


def _itinerary_reply(prompt):
    return _row(json.dumps({"criteria_coverage": 3} if "criteria_coverage" in prompt else SCORES))


def _fake_run(monkeypatch, tmp_path):
    """The real dataset loop and case path, with every model and Langfuse call faked."""
    _fake_the_runner(monkeypatch, scheduled)
    monkeypatch.setattr(scheduled, "load_config", lambda: _config())
    monkeypatch.setattr(scheduled, "score_itinerary", lambda **_: pytest.fail("the batch judge scores this run"))
    sent = []
    fake_client = scheduled.Langfuse
    monkeypatch.setattr(fake_client, "create_score", lambda self, **k: sent.append(k), raising=False)
    batches = FakeBatches(_itinerary_reply)
    monkeypatch.setattr(scheduled, "BatchJudge", lambda *a, **k: _judge(tmp_path, batches))
    return batches, sent


def test_a_live_batch_run_saves_the_itineraries_then_scores_them(tmp_path, monkeypatch):
    batches, sent = _fake_run(monkeypatch, tmp_path)
    monkeypatch.setenv("LANGFUSE_TRACING_ENABLED", "true")
    scheduled.main(["--datasets", "d", "--batch-judge", "--output-dir", str(tmp_path)])
    (outputs,) = tmp_path.glob("eval_outputs_*.json")
    (unscored,) = json.loads(outputs.read_text())["results"][0]["case_results"]
    assert unscored["itinerary"] and "scores" not in unscored

    (path,) = tmp_path.glob("eval_results_*.json")
    saved = json.loads(path.read_text())
    (case,) = saved["results"][0]["case_results"]
    assert {k: case["scores"][k] for k in SCORES} == SCORES
    assert case["scores"]["average"] == 4.4
    assert saved["results"][0]["by_shape"]["without_preferences"]["n"] == 1
    assert saved["region_selection"] == "first"
    assert saved["research_model"] == "gemini-3.1-flash-lite" and saved["research_thinking_level"] is None
    assert saved["judge_batch"]["calls"] == 1
    assert {s["name"] for s in sent} == set(SCORES)


def test_a_run_without_traces_still_writes_its_results(tmp_path, monkeypatch):
    _, sent = _fake_run(monkeypatch, tmp_path)
    scheduled.main(["--datasets", "d", "--batch-judge", "--no-trace", "--output-dir", str(tmp_path)])
    (path,) = tmp_path.glob("eval_results_*.json")
    (case,) = json.loads(path.read_text())["results"][0]["case_results"]
    assert case["scores"]["average"] == 4.4
    assert case["trace_id"] is None
    assert sent == []


def _saved_run(tmp_path, **case):
    path = tmp_path / "eval_outputs_1.json"
    path.write_text(json.dumps({"research_model": "gemini-3.8-flash", "region_selection": "all", "results": [{
        "dataset_name": "d", "total_cases": 1, "evaluated_cases": 1, "case_results": [{
            "item_id": "i", "status": "evaluated", "book_title": "B", "author": "A", "input": "B",
            "has_preferences": False, "itinerary": {"cities": []}, **case,
        }],
    }]}))
    return path


def test_scoring_a_saved_itinerary_file_in_a_batch(tmp_path, monkeypatch):
    path = _saved_run(tmp_path, judge_inputs={"expected_output": None, "quality_criteria": {"engagement": "x"}},
                      scores={"average": 1.0})
    batches = FakeBatches(_itinerary_reply)
    monkeypatch.setattr(scheduled, "BatchJudge", lambda *a, **k: _judge(tmp_path, batches))
    scheduled.main(["--outputs", str(path), "--batch-judge", "--output-dir", str(tmp_path)])
    (out,) = tmp_path.glob("eval_results_*.json")
    saved = json.loads(out.read_text())
    (case,) = saved["results"][0]["case_results"]
    assert (case["scores"]["average"], case["scores"]["criteria_coverage"]) == (4.4, 3)
    assert (saved["research_model"], saved["region_selection"]) == ("gemini-3.8-flash", "all")
    assert len(batches.created) == 1 and len(batches.sent) == 2


def test_a_saved_file_is_scored_one_call_at_a_time_by_default(tmp_path, monkeypatch):
    path = _saved_run(tmp_path, judge_inputs={"expected_output": {"e": 1}, "quality_criteria": None})
    calls = []

    async def fake_score(**kwargs):
        calls.append(kwargs)
        return scheduled.ItineraryScores(**SCORES)

    monkeypatch.setattr(scheduled, "score_itinerary", fake_score)
    scheduled.main(["--outputs", str(path), "--output-dir", str(tmp_path)])
    assert len(calls) == 1 and calls[0]["expected_output"] == {"e": 1}


def test_a_file_without_the_judges_inputs_is_refused(tmp_path, capsys):
    path = _saved_run(tmp_path)
    with pytest.raises(SystemExit) as exit_info:
        scheduled.main(["--outputs", str(path), "--output-dir", str(tmp_path)])
    assert exit_info.value.code == 1
    assert "cannot be scored again" in capsys.readouterr().out


# --- 4. the Langfuse environment -------------------------------------------

def test_evals_are_tagged_eval_unless_an_environment_is_set(monkeypatch):
    import os

    configure_tracing()
    assert os.environ["LANGFUSE_TRACING_ENVIRONMENT"] == "eval"
    monkeypatch.setenv("LANGFUSE_TRACING_ENVIRONMENT", "mine")
    configure_tracing()
    assert os.environ["LANGFUSE_TRACING_ENVIRONMENT"] == "mine"


def test_an_environment_in_the_env_file_wins(monkeypatch):
    import os

    monkeypatch.setattr(
        "dotenv.load_dotenv", lambda: os.environ.__setitem__("LANGFUSE_TRACING_ENVIRONMENT", "from-file"))
    configure_tracing()
    assert os.environ["LANGFUSE_TRACING_ENVIRONMENT"] == "from-file"


def test_the_plugins_client_carries_the_environment():
    from plugins.langfuse_plugin import LangfusePlugin

    configure_tracing()
    plugin = LangfusePlugin(secret_key="sk-eval-env", public_key="pk-eval-env", host="http://127.0.0.1:9")
    assert plugin.client._environment == "eval"


def test_no_trace_turns_the_sdk_off(monkeypatch):
    monkeypatch.setenv("LANGFUSE_TRACING_ENABLED", "true")
    configure_tracing(no_trace=False)
    assert tracing_enabled()
    configure_tracing(no_trace=True)
    assert not tracing_enabled()


@pytest.mark.parametrize("name", [
    "scheduled", "place_to_book", "local_atmosphere", "expansion", "screen", "place_recall", "book_recommendation",
])
def test_every_runner_that_traces_sets_the_environment_before_it_runs(name):
    source = Path(f"evaluation/tools/run_{name}_eval.py").read_text()
    assert "add_trace_args(parser)" in source
    assert "configure_tracing(args.no_trace)" in source


def test_make_help_lists_only_real_targets():
    makefile = Path("Makefile").read_text()
    targets = set(re.findall(r"^([a-z][\w-]*):", makefile, flags=re.M))
    listed = set(re.findall(r'@echo "  make ([\w-]+)', makefile))
    assert listed <= targets, listed - targets
