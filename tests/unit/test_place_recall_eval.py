"""Unit tests for the place recall / filler rate eval (storyland-ai-private#109).

Offline: the judge is a fake callable, so nothing here spends Gemini.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from evaluation.tools.place_recall_scorers import (
    IN_BOOK,
    MODEL,
    aggregate,
    deterministic_match,
    discovery_stops,
    judge_alias_matches,
    judge_stop_labels,
    match_places,
    normalize,
    route_stops,
    score_case,
    score_stage,
)
from evaluation.tools.run_place_recall_eval import (
    build_summary,
    main,
    render_table,
    score_outputs,
    select_cases,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
EVALSET = REPO_ROOT / "evaluation" / "place_recall_v1.evalset.json"


def _gold(name, aliases=(), city="Barcelona", label=IN_BOOK):
    return {"name": name, "aliases": list(aliases), "city": city, "country": "Spain", "label": label}


def _stop(name, city="Barcelona", address=""):
    return {"name": name, "city": city, "address": address, "why": "", "kind": ""}


# --- the committed gold set --------------------------------------------------

def test_evalset_shape_and_size():
    evalset = json.loads(EVALSET.read_text())
    assert evalset["flow"] == "place_recall"
    cases = evalset["eval_cases"]
    assert 15 <= len(cases) <= 20
    assert len({c["eval_id"] for c in cases}) == len(cases)
    for case in cases:
        assert case["book_title"] and case["author"]
        gold = case["expected_output"]["gold_places"]
        assert gold, case["book_title"]
        names = [g["name"] for g in gold]
        assert len(names) == len(set(names)), case["book_title"]
        for g in gold:
            assert g["label"] in (IN_BOOK, MODEL)
            assert g["city"] and g["country"]
            assert g["sources"] and all(s.startswith("https://") for s in g["sources"])


def test_evalset_covers_the_four_books_from_the_card():
    titles = {c["book_title"] for c in json.loads(EVALSET.read_text())["eval_cases"]}
    for book in ("The Shadow of the Wind", "The Master and Margarita", "A Gentleman in Moscow", "The Name of the Rose"):
        assert book in titles


def test_every_gold_place_finds_itself_one_to_one():
    """Returning exactly the gold names must score full recall, each stop used once:
    a broad place ("Tibidabo") must not take the stop of a specific one
    ("Avinguda del Tibidabo 32") and leave it unmatched."""
    for case in json.loads(EVALSET.read_text())["eval_cases"]:
        gold = case["expected_output"]["gold_places"]
        stops = [_stop(g["name"], city=g["city"]) for g in gold]
        matches = match_places(gold, stops)
        assert all(matches[g["name"]] is not None for g in gold), (case["book_title"], matches)
        used = [i for i in matches.values() if i is not None]
        assert len(used) == len(set(used)), case["book_title"]


def test_one_stop_counts_for_one_gold_place():
    gold = [_gold("Tibidabo"), _gold("Avinguda del Tibidabo 32", aliases=["Aldaya mansion"])]
    matches = match_places(gold, [_stop("Avinguda del Tibidabo 32")])
    assert matches == {"Tibidabo": None, "Avinguda del Tibidabo 32": 0}


# --- normalization and deterministic matching --------------------------------

@pytest.mark.parametrize("gold_order", [("Red Square", "Kremlin"), ("Kremlin", "Red Square")])
@pytest.mark.parametrize("stop_order", [(0, 1), (1, 0)])
def test_a_match_on_the_name_beats_an_equal_match_on_the_address(gold_order, stop_order):
    """ai-private#162: "The Moscow Kremlin" has Red Square in its address, so it
    tied with the real Red Square stop, and the list order gave it away."""
    places = {
        "Red Square": _gold("Red Square", city="Moscow"),
        "Kremlin": _gold("Kremlin", aliases=["Moscow Kremlin"], city="Moscow"),
    }
    both = [
        {"name": "The Moscow Kremlin", "city": "Moscow", "address": "Red Square, Moscow, Russia"},
        {"name": "Red Square", "city": "Moscow", "address": "Red Square, Moscow, Russia"},
    ]
    stops = [both[i] for i in stop_order]
    matches = match_places([places[n] for n in gold_order], stops)
    assert {name: stops[i]["name"] for name, i in matches.items() if i is not None} == {
        "Red Square": "Red Square", "Kremlin": "The Moscow Kremlin",
    }


def test_the_more_specific_gold_place_still_wins_through_the_address():
    """The name rule only breaks a tie: a longer match keeps its stop."""
    gold = [_gold("Tibidabo"), _gold("Aldaya mansion", aliases=["Avinguda del Tibidabo 32"])]
    stops = [{"name": "Tibidabo house", "city": "Barcelona", "address": "Avinguda del Tibidabo 32"}]
    assert match_places(gold, stops) == {"Tibidabo": None, "Aldaya mansion": 0}


def test_normalize_strips_accents_and_punctuation():
    assert normalize("Plaça de Sant Felip Neri") == "placa de sant felip neri"
    assert normalize("Sweny’s Pharmacy!") == "sweny s pharmacy"


def test_match_on_alias_and_extra_words():
    gold = _gold("Els Quatre Gats", aliases=["4 Gats"])
    assert deterministic_match(gold, _stop("Els 4 Gats restaurant"))
    assert deterministic_match(gold, _stop("Café Els Quatre Gats"))


def test_match_reads_the_address_too():
    gold = _gold("Avinguda del Tibidabo 32", aliases=["Aldaya mansion"])
    assert deterministic_match(gold, _stop("Hotel Boutique Mirlo", address="Avinguda del Tibidabo, 32"))


def test_city_contradiction_blocks_a_match():
    gold = _gold("Plaka", city="Plaka")
    assert not deterministic_match(gold, _stop("Plaka", city="Athens"))
    assert deterministic_match(gold, _stop("Plaka", city=""))


def test_saint_and_st_are_the_same_city():
    gold = _gold("Sennaya Square", city="Saint Petersburg")
    assert deterministic_match(gold, _stop("Sennaya Square", city="St. Petersburg"))


def test_partial_name_is_not_a_match():
    gold = _gold("Plaça de Sant Felip Neri")
    assert not deterministic_match(gold, _stop("Plaça Reial"))


# --- extraction ---------------------------------------------------------------

def test_discovery_stops_reads_landmarks_and_author_sites_including_json_strings():
    landmarks = json.dumps({"landmarks": [{"name": "Plaça Reial", "city": "Barcelona", "connection": "x",
                                          "landmark_type": "mentioned in book"}]})
    sites = {"author_sites": [{"name": "Zafón's grave", "type": "grave", "city": "Barcelona"}]}
    stops = discovery_stops(landmarks, sites)
    assert [s["name"] for s in stops] == ["Plaça Reial", "Zafón's grave"]
    assert stops[0]["kind"] == "mentioned in book"
    assert discovery_stops(None, None) == []
    assert discovery_stops("not json", "") == []


def test_route_stops_accepts_envelope_and_bare_itinerary():
    itin = {"cities": [{"name": "Barcelona", "stops": [{"name": "Plaça Reial", "reason": "r", "address": "a"}]}]}
    assert [s["name"] for s in route_stops([itin, {"itinerary": itin, "suggestions": []}])] == ["Plaça Reial"] * 2
    assert route_stops([]) == []


# --- judge helpers -------------------------------------------------------------

def test_judge_alias_matches_maps_by_index_and_ignores_bad_rows():
    unmatched = [_gold("Herzen House", city="Moscow"), _gold("Pashkov House", city="Moscow")]
    stops = [_stop("Griboyedov House", "Moscow"), _stop("Kremlin", "Moscow")]
    seen = {}

    def judge(prompt):
        seen["prompt"] = prompt
        return '```json\n{"matches": [{"ref": 0, "stop": 0}, {"ref": 1, "stop": 9}, {"ref": "x"}]}\n```'

    assert judge_alias_matches(judge, "M&M", unmatched, stops) == {"Herzen House": 0, "Pashkov House": None}
    assert "Herzen House" in seen["prompt"] and "Griboyedov House" in seen["prompt"]


def test_match_places_asks_the_judge_only_about_unmatched_gold():
    gold = [_gold("Plaça Reial"), _gold("Herzen House", city="")]
    stops = [_stop("Plaça Reial"), _stop("Griboyedov House", city="")]
    prompts = []

    def judge(prompt):
        prompts.append(prompt)
        return '{"matches": [{"ref": 0, "stop": 0}]}'  # stop 0 of the FREE stops = Griboyedov

    assert match_places(gold, stops, judge=judge) == {"Plaça Reial": 0, "Herzen House": 1}
    assert len(prompts) == 1
    assert "REFERENCE places:\n0. \"Herzen House\"" in prompts[0]
    # A stop the name match already claimed is not offered to the judge again.
    assert "RETURNED stops:\n0. \"Griboyedov House\"" in prompts[0]
    assert "Plaça Reial\" —" not in prompts[0].split("RETURNED stops:")[1]


def test_judge_stop_labels_rejects_unknown_labels():
    stops = [_stop("A"), _stop("B"), _stop("C")]
    labels = judge_stop_labels(
        lambda p: '{"labels": [{"stop": 0, "label": "Scene"}, {"stop": 1, "label": "vibes"}, {"stop": 2, "label": "mood"}]}',
        "Book", "Author", stops,
    )
    assert labels == ["scene", None, "mood"]
    assert judge_stop_labels(lambda p: "{}", "B", "A", []) == []


# --- scoring --------------------------------------------------------------------

def test_score_stage_recall_and_filler():
    gold = [_gold("Plaça Reial"), _gold("Ateneu Barcelonès"), _gold("Hotel Mirlo", label=MODEL)]
    stops = [_stop("Plaça Reial"), _stop("Gothic Quarter"), _stop("Hotel Mirlo")]
    stage = score_stage(gold, stops, labels=["scene", "mood", "scene"])
    assert stage["recall_in_book"] == 0.5
    assert stage["recall_all"] == pytest.approx(0.667)
    assert stage["missed_in_book"] == ["Ateneu Barcelonès"]
    assert stage["filler_rate"] == pytest.approx(0.333)
    assert stage["filler_names"] == ["Gothic Quarter"]


def test_score_stage_without_labels_reports_no_filler_and_no_in_book_gold_reports_none():
    stage = score_stage([_gold("Top Withens", label=MODEL)], [_stop("Top Withens")])
    assert stage["filler_rate"] is None
    assert stage["recall_in_book"] is None
    assert stage["recall_all"] == 1.0


def test_score_stage_empty_output_scores_zero_not_none():
    stage = score_stage([_gold("Plaça Reial")], [], labels=[])
    assert stage["recall_in_book"] == 0.0
    assert stage["filler_rate"] is None or stage["filler_rate"] == 0.0


def _case():
    return {
        "eval_id": "pr_shadow", "book_title": "The Shadow of the Wind", "author": "Carlos Ruiz Zafón",
        "shape": "city",
        "expected_output": {"gold_places": [_gold("Plaça Reial"), _gold("Ateneu Barcelonès"), _gold("Tibidabo")]},
    }


def _output():
    return {
        "status": "ok",
        "landmark_discovery": {"landmarks": [
            {"name": "Plaça Reial", "city": "Barcelona", "connection": "c"},
            {"name": "Ateneu Barcelonès", "city": "Barcelona", "connection": "c"},
        ]},
        "author_sites": {"author_sites": []},
        "itineraries": [{"cities": [{"name": "Barcelona", "stops": [
            {"name": "Plaça Reial", "reason": "r"}, {"name": "Tibidabo Amusement Park", "reason": "r"},
            {"name": "Gothic Quarter", "reason": "evokes the mood"},
        ]}]}],
    }


def test_score_case_reports_places_lost_and_added_in_compose():
    result = score_case(_case(), _output())
    assert result["discovery"]["found_names"] == ["Plaça Reial", "Ateneu Barcelonès"]
    assert result["route"]["found_names"] == ["Plaça Reial", "Tibidabo"]
    assert result["lost_in_compose"] == ["Ateneu Barcelonès"]
    assert result["added_in_compose"] == ["Tibidabo"]


def test_score_case_with_fake_judge_measures_filler():
    def judge(prompt):
        if "REFERENCE places" in prompt:
            return '{"matches": []}'
        n = prompt.count('" — ')
        labels = [{"stop": i, "label": "mood" if i == n - 1 else "scene"} for i in range(n)]
        return json.dumps({"labels": labels})

    result = score_case(_case(), _output(), judge=judge)
    assert result["route"]["filler_rate"] == pytest.approx(0.333)
    assert result["route"]["filler_names"] == ["Gothic Quarter"]


def test_aggregate_micro_and_macro():
    two = [_gold("Alpha"), _gold("Beta")]
    a = {"discovery": score_stage(two, [_stop("Alpha")]),
         "route": score_stage(two, [_stop("Alpha")]), "lost_in_compose": []}
    b = {"discovery": score_stage([_gold("Gamma")], []),
         "route": score_stage([_gold("Gamma")], []), "lost_in_compose": ["Gamma"]}
    agg = aggregate([a, b])
    assert agg["route"]["recall_in_book"] == pytest.approx(0.333)  # 1 found / 3 gold
    assert agg["route"]["recall_in_book_macro"] == 0.25  # mean of 0.5 and 0.0
    assert agg["lost_in_compose"] == 1


# --- runner ----------------------------------------------------------------------

def test_select_cases_by_title_or_id():
    cases = [{"eval_id": "a", "book_title": "Ulysses"}, {"eval_id": "b", "book_title": "Wuthering Heights"}]
    assert select_cases(cases, ["ulysses"], None) == [cases[0]]
    assert select_cases(cases, ["b"], None) == [cases[1]]
    assert select_cases(cases, None, 1) == [cases[0]]


def test_score_outputs_skips_missing_and_failed_discovery():
    case = _case()
    other = {**case, "eval_id": "pr_other"}
    failed = {**case, "eval_id": "pr_failed"}
    results = score_outputs([case, other, failed], {"pr_shadow": _output(), "pr_failed": {"status": "discover_failed"}})
    assert [r["status"] for r in results] == ["scored", "skipped", "skipped"]
    summary = build_summary(results, "run", {"judge_model": None})
    assert summary["evaluated"] == 1
    assert summary["metrics_by_shape"]["city"]["route"]["books"] == 1
    table = render_table(summary)
    assert "The Shadow of the Wind" in table and "skipped" in table and "All books (pooled)" in table


def test_main_scores_a_saved_outputs_file_offline(tmp_path):
    evalset = tmp_path / "evalset.json"
    evalset.write_text(json.dumps({"flow": "place_recall", "eval_cases": [_case()]}))
    outputs = tmp_path / "outputs.json"
    outputs.write_text(json.dumps({"_meta": {"prompt_version": "v7", "label": "saved"}, "pr_shadow": _output()}))
    code = main(["--outputs", str(outputs), "--evalset", str(evalset), "--no-judge", "--output-dir", str(tmp_path)])
    assert code == 0
    written = sorted(tmp_path.glob("place_recall_2*.json"))
    assert len(written) == 1
    summary = json.loads(written[0].read_text())
    assert summary["prompt_version"] == "v7" and summary["label"] == "saved"
    assert summary["metrics"]["route"]["recall_in_book"] == pytest.approx(0.667)
    assert list(tmp_path.glob("place_recall_2*.md"))


def test_main_exits_1_when_nothing_scored(tmp_path):
    evalset = tmp_path / "evalset.json"
    evalset.write_text(json.dumps({"flow": "place_recall", "eval_cases": [_case()]}))
    outputs = tmp_path / "outputs.json"
    outputs.write_text("{}")
    assert main(["--outputs", str(outputs), "--evalset", str(evalset), "--no-judge", "--output-dir", str(tmp_path)]) == 1


# --- the judge's price and its spent quota (ai-private#116) --------------------

def _fake_genai(monkeypatch, generate):
    """`genai.Client` whose judge answers with `generate(model)`; no network."""
    from google import genai

    asked = []

    class _Models:
        def generate_content(self, *, model, contents, config):
            asked.append(model)
            return generate(model)

    monkeypatch.setattr(genai, "Client", lambda **_: SimpleNamespace(models=_Models()))
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    return asked


def _judge_reply(_model):
    usage = SimpleNamespace(prompt_token_count=1_000_000, candidates_token_count=60_000, thoughts_token_count=40_000)
    return SimpleNamespace(text="{}", usage_metadata=usage)


def _saved_run(tmp_path):
    evalset = tmp_path / "evalset.json"
    evalset.write_text(json.dumps({"flow": "place_recall", "eval_cases": [_case()]}))
    outputs = tmp_path / "outputs.json"
    outputs.write_text(json.dumps({"_meta": {"prompt_version": "v18"}, "pr_shadow": _output()}))
    return outputs, ["--outputs", str(outputs), "--evalset", str(evalset), "--output-dir", str(tmp_path)]


@pytest.mark.parametrize("model, per_call", [
    ("gemini-3.8-flash", 0.75 + 0.375),  # $0.75 in, $3.75 out per 1M; 0.1M out with thinking
    ("gemini-3.1-pro-preview", 2.00 + 1.20),
])
def test_the_cost_line_uses_the_price_of_the_judge_that_ran(model, per_call, tmp_path, monkeypatch, capsys):
    asked = _fake_genai(monkeypatch, _judge_reply)
    _outputs, argv = _saved_run(tmp_path)
    main([*argv, "--judge-model", model])
    assert set(asked) == {model}
    assert f"judge_cost_usd_estimate: ${round(per_call * len(asked), 4)}" in capsys.readouterr().out


def test_a_judge_without_a_price_row_prints_unknown_not_a_guess(tmp_path, monkeypatch, capsys):
    _fake_genai(monkeypatch, _judge_reply)
    _outputs, argv = _saved_run(tmp_path)
    main([*argv, "--judge-model", "gemini-9-none"])
    assert "judge_cost_usd_estimate: unknown (no price for gemini-9-none)" in capsys.readouterr().out
    (written,) = tmp_path.glob("place_recall_2*.json")
    assert json.loads(written.read_text())["judge_cost_usd_estimate"] is None


@pytest.mark.parametrize("batch", [False, True], ids=["one call at a time", "batch job"])
def test_a_spent_judge_quota_ends_in_one_line_and_keeps_the_outputs(batch, tmp_path, monkeypatch, capsys):
    from google.genai import errors

    quota = errors.ClientError(429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "limit: 250"}})

    def refuse(*_args, **_kwargs):
        raise quota

    _fake_genai(monkeypatch, refuse)
    if batch:
        from google import genai

        monkeypatch.setattr(genai, "Client", lambda **_: SimpleNamespace(batches=SimpleNamespace(create=refuse)))
    outputs, argv = _saved_run(tmp_path)
    before = outputs.read_bytes()
    code = main([*argv, *(["--batch-judge"] if batch else [])])
    printed = capsys.readouterr().out.strip().splitlines()
    assert code != 0
    assert outputs.read_bytes() == before
    assert len(printed) == 1
    assert "quota" in printed[0]
    assert f"--outputs {outputs} --judge-model <model>" in printed[0]


def test_another_judge_error_is_not_reported_as_a_spent_quota(tmp_path, monkeypatch):
    from google.genai import errors

    def broken(_model):
        raise errors.ClientError(400, {"error": {"code": 400, "status": "INVALID_ARGUMENT", "message": "no"}})

    _fake_genai(monkeypatch, broken)
    _outputs, argv = _saved_run(tmp_path)
    with pytest.raises(errors.ClientError):
        main(argv)


# --- release gate (2026-12-10) -------------------------------------------------

from evaluation.tools.run_place_recall_eval import release_verdict


def _summary(recall, filler=None, total=17, evaluated=17):
    return {"total": total, "evaluated": evaluated,
            "metrics": {"route": {"recall_in_book": recall, "filler_rate": filler}}}


def test_release_allowed_at_measured_level():
    s = _summary(0.765, 0.097)
    assert release_verdict(s) == 0
    assert s["release_gate"]["allowed"] is True


def test_release_blocked_when_route_recall_falls_back():
    s = _summary(0.54, 0.10)
    assert release_verdict(s) == 1
    assert any("route_recall_in_book" in r for r in s["release_gate"]["reasons"])


def test_release_blocked_on_too_much_filler():
    s = _summary(0.80, 0.25)
    assert release_verdict(s) == 1
    assert any("route_non_filler_rate" in r for r in s["release_gate"]["reasons"])


def test_unjudged_run_gates_on_recall_only():
    assert release_verdict(_summary(0.70, None)) == 0


def test_a_skipped_book_blocks():
    assert release_verdict(_summary(0.80, 0.05, total=17, evaluated=16)) == 1
