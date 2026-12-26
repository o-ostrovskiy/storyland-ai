"""Unit tests for the place→book grounding eval scorer (run_place_to_book_eval.score_case)."""

from types import SimpleNamespace

import pytest

from evaluation.tools.run_place_to_book_eval import score_case


def _cand(match_type, maps_to, title="T", author="A"):
    return SimpleNamespace(title=title, author=author, match_type=match_type, maps_to=maps_to)


def _result(found, candidates):
    return SimpleNamespace(found=found, candidates=candidates)


def test_found_passes_with_enough_grounded_literals():
    result = _result(
        True, [_cand("literal", "Baixa, Lisbon", title="T1"), _cand("vibe", None, title="T2")]
    )
    scored = score_case(result, expect="found", min_literal=1)
    assert scored["pass"] is True
    assert scored["n_literal_grounded"] == 1
    assert scored["found_classification"] == 1.0
    assert scored["grounding_clean"] is True


def test_found_fails_when_below_min_literal():
    # Only vibe candidates → zero grounded literals, fails min_literal=1.
    result = _result(True, [_cand("vibe", None), _cand("vibe", None)])
    scored = score_case(result, expect="found", min_literal=1)
    assert scored["pass"] is False
    assert scored["n_literal_grounded"] == 0


def test_literal_without_maps_to_does_not_count_and_flags_unclean():
    result = _result(True, [_cand("literal", None)])
    scored = score_case(result, expect="found", min_literal=1)
    assert scored["n_literal_grounded"] == 0
    assert scored["grounding_clean"] is False
    assert scored["pass"] is False


def test_not_found_passes_on_clean_empty():
    result = _result(False, [])
    scored = score_case(result, expect="not_found", min_literal=None)
    assert scored["pass"] is True
    assert scored["found_classification"] == 1.0


def test_not_found_fails_when_place_returns_candidates():
    # Wakanda-style: a fictional place that surfaces vibe candidates instead of
    # the clean not-found state. No fabrication (grounding_clean), but the
    # not-found classification is wrong → the case must fail.
    result = _result(True, [_cand("vibe", None), _cand("vibe", None)])
    scored = score_case(result, expect="not_found", min_literal=None)
    assert scored["pass"] is False
    assert scored["found_classification"] == 0.0
    assert scored["grounding_clean"] is True


# ai-private#71: repeated titles and wrong authors fail a case.

def test_repeated_title_fails_the_case():
    result = _result(True, [
        _cand("literal", "Baixa", title="The Book of Disquiet", author="Fernando Pessoa"),
        _cand("literal", "Chiado", title="Book of Disquiet", author="Fernando Pessoa"),
    ])
    scored = score_case(result, expect="found", min_literal=1)
    assert scored["n_duplicate_titles"] == 1
    assert scored["pass"] is False


def test_distinct_titles_pass():
    result = _result(True, [
        _cand("literal", "Baixa", title="The Book of Disquiet", author="Fernando Pessoa"),
        _cand("literal", "Chiado", title="Night Train to Lisbon", author="Pascal Mercier"),
    ])
    scored = score_case(result, expect="found", min_literal=1)
    assert scored["n_duplicate_titles"] == 0
    assert scored["pass"] is True


def test_same_title_different_authors_are_not_repeats():
    # Two real books called "Paris": not a duplicate, the case passes.
    result = _result(True, [
        _cand("literal", "Île de la Cité", title="Paris", author="Edward Rutherfurd"),
        _cand("literal", "Montmartre", title="Paris", author="Julien Green"),
    ])
    scored = score_case(result, expect="found", min_literal=1)
    assert scored["n_duplicate_titles"] == 0
    assert scored["pass"] is True


def test_known_book_with_wrong_author_fails():
    result = _result(True, [
        _cand("literal", "Baixa", title="The Book of Disquiet", author="José Saramago"),
    ])
    scored = score_case(
        result, expect="found", min_literal=1,
        expected_examples=["The Book of Disquiet (Fernando Pessoa)"],
    )
    assert scored["n_author_mismatches"] == 1
    assert scored["pass"] is False


def test_known_book_with_right_author_passes_despite_formatting():
    result = _result(True, [
        _cand("literal", "Kyoto", title="the old capital", author="Yasunari  Kawabata"),
    ])
    scored = score_case(
        result, expect="found", min_literal=1,
        expected_examples=["The Old Capital (Yasunari Kawabata)"],
    )
    assert scored["n_author_mismatches"] == 0
    assert scored["pass"] is True


def test_author_accents_do_not_count_as_a_mismatch():
    """Codex P2 on #302: "Jose Saramago" is the same author as "José Saramago",
    whether the accent is precomposed (NFC) or a combining mark (NFD)."""
    import unicodedata

    nfd = unicodedata.normalize("NFD", "José Saramago")
    for author in ("Jose Saramago", nfd):
        result = _result(True, [
            _cand("literal", "Chiado", title="The Year of the Death of Ricardo Reis", author=author),
        ])
        scored = score_case(
            result, expect="found", min_literal=1,
            expected_examples=["The Year of the Death of Ricardo Reis (José Saramago)"],
        )
        assert scored["n_author_mismatches"] == 0, author
        assert scored["pass"] is True, author


def test_accented_and_plain_author_are_one_book_for_duplicates():
    result = _result(True, [
        _cand("literal", "Chiado", title="Blindness", author="José Saramago"),
        _cand("literal", "Baixa", title="Blindness", author="Jose Saramago"),
    ])
    scored = score_case(result, expect="found", min_literal=1)
    assert scored["n_duplicate_titles"] == 1


def test_unknown_books_are_not_author_checked():
    result = _result(True, [_cand("literal", "X", title="Some Other Book", author="Anyone")])
    scored = score_case(
        result, expect="found", min_literal=1,
        expected_examples=["The Old Capital (Yasunari Kawabata)"],
    )
    assert scored["n_author_mismatches"] == 0


def test_aggregate_metrics_means():
    from evaluation.tools.run_place_to_book_eval import aggregate_metrics

    good = score_case(_result(True, [_cand("literal", "B", title="A")]), "found", 1)
    bad = score_case(_result(True, [_cand("vibe", None)]), "found", 1)
    metrics = aggregate_metrics([good, bad])
    assert metrics["case_pass"] == 0.5
    assert metrics["grounding_clean"] == 1.0
    assert metrics["literal_grounded_mean"] == 0.5
    assert aggregate_metrics([]) == {}


# Luga, 2026-11-21: a small real town must come back non-empty.

def test_min_literal_zero_passes_on_any_grounded_book():
    # A small town whose only book is atmosphere-level still beats "not mapped".
    result = _result(True, [_cand("vibe", None, title="The Siege")])
    scored = score_case(result, expect="found", min_literal=0)
    assert scored["pass"] is True


def test_min_literal_zero_still_fails_an_empty_answer():
    scored = score_case(_result(False, []), expect="found", min_literal=0)
    assert scored["pass"] is False
    assert scored["found_classification"] == 0.0


def test_unset_min_literal_still_needs_one_literal():
    result = _result(True, [_cand("vibe", None)])
    assert score_case(result, expect="found", min_literal=None)["pass"] is False


def test_evalset_has_small_towns_found_and_invented_places_not_found():
    import json
    from pathlib import Path

    cases = {
        c["eval_id"]: c
        for c in json.loads(
            Path("evaluation/place_to_book_v1.evalset.json").read_text(encoding="utf-8")
        )["eval_cases"]
    }
    assert cases["p2b_small_town_luga"]["expect"] == "found"
    assert cases["p2b_small_town_luga"]["place"].startswith("Luga")
    assert cases["p2b_small_town_holcomb"]["expect"] == "found"
    for invented in ("p2b_notfound_wakanda", "p2b_notfound_macondo", "p2b_notfound_gibberish"):
        assert cases[invented]["expect"] == "not_found", invented


# --- ai-private#81: the --variant switch -----------------------------------------


def test_variant_stats_skip_cache_hits_and_count_wikidata_gaps():
    from evaluation.tools.run_place_to_book_eval import variant_stats

    cases = [
        {"latency_s": 4.0, "cached": False, "search_queries": 3, "wikidata_status": "found",
         "token_usage": {"total_tokens": 100, "cost_usd": 0.01}},
        {"latency_s": 9.0, "cached": False, "search_queries": 2, "wikidata_status": "not_found",
         "token_usage": {"total_tokens": 50, "cost_usd": 0.02}},
        {"latency_s": 0.01, "cached": True, "search_queries": 0, "wikidata_status": None},
        {"latency_s": 6.0, "cached": False, "search_queries": 1, "wikidata_status": "unavailable",
         "token_usage": None},
        {"item_id": "skipped", "status": "skipped"},
    ]
    stats = variant_stats(cases)
    assert stats["cases_run"] == 3 and stats["cases_cached"] == 1
    assert stats["latency_p50_s"] == 6.0 and stats["latency_p95_s"] == 9.0
    assert stats["search_calls"] == 6
    assert stats["wikidata_asked"] == 3 and stats["wikidata_nothing"] == 2
    assert stats["total_tokens"] == 150 and stats["cost_usd"] == 0.03


def test_variant_stats_on_a_search_only_run():
    from evaluation.tools.run_place_to_book_eval import variant_stats

    stats = variant_stats([{"latency_s": 2.0, "cached": False, "search_queries": 4, "wikidata_status": None}])
    assert stats["wikidata_asked"] == 0 and stats["wikidata_nothing"] == 0
    assert stats["total_tokens"] is None and stats["cost_usd"] is None
    assert variant_stats([])["latency_p50_s"] is None


def test_variant_stats_never_shows_an_unpriced_run_as_a_total():
    """ai-private#81 round 3: get_session_stats() returns cost_usd 0.0 with
    cost_unknown for a model with no pricing row; the sum must not hide it."""
    from evaluation.tools.run_place_to_book_eval import format_variant_cost, variant_stats

    cases = [
        {"latency_s": 3.0, "cached": False, "token_usage": {"total_tokens": 100, "cost_usd": 0.02}},
        {"latency_s": 4.0, "cached": False,
         "token_usage": {"total_tokens": 80, "cost_usd": 0.0, "cost_unknown": True}},
    ]
    stats = variant_stats(cases)
    assert stats["cost_usd"] is None
    assert stats["cost_complete"] is False
    assert stats["total_tokens"] == 180
    assert format_variant_cost(stats) == "unknown"

    only_unpriced = variant_stats([cases[1]])
    assert only_unpriced["cost_usd"] is None and only_unpriced["cost_complete"] is False
    assert format_variant_cost(only_unpriced) == "unknown"


def test_variant_cost_reads_as_dollars_only_when_every_run_is_priced():
    from evaluation.tools.run_place_to_book_eval import format_variant_cost, variant_stats

    priced = variant_stats([
        {"latency_s": 3.0, "cached": False, "token_usage": {"total_tokens": 100, "cost_usd": 0.02}},
        {"latency_s": 4.0, "cached": False,
         "token_usage": {"total_tokens": 80, "cost_usd": 0.01, "cost_unknown": False}},
    ])
    assert priced["cost_usd"] == 0.03 and priced["cost_complete"] is True
    assert format_variant_cost(priced) == "$0.0300"

    no_langfuse = variant_stats([{"latency_s": 2.0, "cached": False, "token_usage": None}])
    assert no_langfuse["cost_usd"] is None and no_langfuse["cost_complete"] is None
    assert format_variant_cost(no_langfuse) == "n/a (no Langfuse credentials)"


def test_cli_offers_the_three_variants_and_defaults_to_search(monkeypatch):
    import evaluation.tools.run_place_to_book_eval as tool

    seen = {}

    async def fake_run(**kwargs):
        seen.update(kwargs)
        return {"evaluated": 0, "passed": 0, "metrics": {}}

    monkeypatch.setattr(tool, "run", fake_run)
    monkeypatch.setattr(tool, "exit_with_verdict", lambda *a, **k: 0)
    for argv, expected in ((["prog"], "search"), (["prog", "--variant", "both"], "both")):
        monkeypatch.setattr("sys.argv", argv)
        try:
            tool.main()
        except SystemExit:
            pass
        assert seen["variant"] == expected
    assert tool.VARIANTS == ("search", "wikidata", "both")


def test_cli_offers_both_transports_and_defaults_to_http(monkeypatch):
    import evaluation.tools.run_place_to_book_eval as tool

    seen = {}

    async def fake_run(**kwargs):
        seen.update(kwargs)
        return {"evaluated": 0, "passed": 0, "metrics": {}}

    monkeypatch.setattr(tool, "run", fake_run)
    monkeypatch.setattr(tool, "exit_with_verdict", lambda *a, **k: 0)
    for argv, expected in (
        (["prog", "--variant", "both"], "http"),
        (["prog", "--variant", "both", "--transport", "mcp"], "mcp"),
    ):
        monkeypatch.setattr("sys.argv", argv)
        try:
            tool.main()
        except SystemExit:
            pass
        assert seen["transport"] == expected
    assert tool.TRANSPORTS == ("http", "mcp")


def test_run_label_names_the_mcp_runs_apart():
    from evaluation.tools.run_place_to_book_eval import run_label

    assert run_label("search", "http") == "search"
    assert run_label("search", "mcp") == "search"  # search never asks Wikidata
    assert run_label("both", "http") == "both"
    assert run_label("both", "mcp") == "both-mcp"
    assert run_label("wikidata", "mcp") == "wikidata-mcp"
    with pytest.raises(ValueError):
        run_label("both", "grpc")


async def test_a_failed_run_still_closes_its_wikidata_source(monkeypatch):
    """A run that raises after opening the MCP source must not leak its
    session (ai#329 round 1)."""
    from evaluation.tools import run_place_to_book_eval as tool

    class Source:
        closed = False

        async def aclose(self):
            Source.closed = True

    async def failing_run(max_cases, register, output_dir, variant, transport, opened, max_usd=None):
        opened.append(Source())
        raise RuntimeError("Langfuse went away mid-run")

    monkeypatch.setattr(tool, "_run", failing_run)
    with pytest.raises(RuntimeError):
        await tool.run(1, False, "/tmp", variant="both", transport="mcp")
    assert Source.closed


# --- films and series (storyland-team-os#78) ---------------------------------------


def _film(title, *claims):
    return SimpleNamespace(kind="film", title=title, year=None, screen_claims=list(claims), maps_to=None)


def _place(stories, found=True):
    result = _result(found, [_cand("literal", "Stradun")] if found else [])
    result.stories = stories
    return result


GOT = {"Game of Thrones": ["filmed_here"]}


@pytest.mark.parametrize("stories,ok,wrong", [
    ([_film("Game of Thrones", "filmed_here")], True, 0),
    ([_film("Game of Thrones", "set_here")], False, 1),
    ([_film("Game of Thrones", "set_here", "filmed_here")], False, 1),  # one true claim does not cover a false one
    ([_film("Another Film", "set_here")], False, 0),  # the expected title is missing
    ([], False, 0),
    (None, False, 0),
])
def test_a_known_film_must_come_back_with_its_true_claim(stories, ok, wrong):
    scored = score_case(_place(stories), "found", 1, None, GOT, 1)
    assert (scored["pass"], scored["n_screen_claims_wrong"]) == (ok, wrong)
    assert scored["stories_checked"] is (stories is not None)


def test_a_true_claim_that_is_missing_is_counted_and_does_not_fail():
    known = {"Amélie": ["set_here", "filmed_here"]}
    scored = score_case(_place([_film("Amélie", "set_here")]), "found", 1, None, known, 1)
    assert (scored["pass"], scored["n_screen_claims_wrong"], scored["n_screen_claims_missing"]) == (True, 0, 1)


def test_the_ceiling_counts_books_films_and_every_search():
    from evaluation.tools.run_place_to_book_eval import spent_usd

    case = {"token_usage": {"cost_usd": 0.01}, "stories_token_usage": {"cost_usd": 0.002},
            "search_queries": 10, "stories_search_queries": 4}
    assert spent_usd([case, {"status": "skipped"}, case]) == pytest.approx(2 * (0.012 + 14 * 0.014))


def test_an_invented_place_with_a_film_fails():
    assert score_case(_place([], found=False), "not_found", None)["pass"] is True
    assert score_case(_place([_film("Black Panther", "set_here")], found=False), "not_found", None)["pass"] is False


def test_a_wrong_claim_blocks_the_release():
    from evaluation.tools.run_place_to_book_eval import HARD_METRICS, aggregate_metrics

    good, bad = (score_case(_place([_film("Game of Thrones", c)]), "found", 1, None, GOT, 1)
                 for c in ("filmed_here", "set_here"))
    assert "screen_claims_correct" in HARD_METRICS
    assert aggregate_metrics([good, bad])["screen_claims_correct"] == 0.5


def test_the_evalset_films_reach_the_runner():
    import inspect
    import json
    from pathlib import Path

    from evaluation.tools import langfuse_eval

    cases = json.loads(Path("evaluation/place_to_book_v1.evalset.json").read_text())["eval_cases"]
    claims = {c["eval_id"]: c["screen_claims"] for c in cases if "screen_claims" in c}
    assert claims["p2b_dubrovnik"] == GOT and claims["p2b_casablanca"] == {"Casablanca": ["set_here"]}
    assert {v for c in claims.values() for known in c.values() for v in known} == {"set_here", "filmed_here"}
    source = inspect.getsource(langfuse_eval)
    assert "'screen_claims', 'min_screen'" in source


def test_the_eval_measures_the_app_as_it_is_unless_told_otherwise(monkeypatch):
    """Review of 2026-12-26: the runner forced mentions on, so no run measured what prod serves."""
    import os
    import sys
    from types import SimpleNamespace

    from evaluation.tools import run_place_to_book_eval as runner

    seen = []

    async def run(**_kwargs):
        seen.append(os.environ["PLACE_MENTIONS_ENABLED"])
        return {}

    monkeypatch.setattr(runner, "run", run)
    monkeypatch.setattr(runner, "exit_with_verdict", lambda *a, **k: 0)
    monkeypatch.setattr(runner, "configure_tracing", lambda *a: None)
    for name in ("PLACE_MENTIONS_ENABLED", "PLACE_FILMS_ENABLED"):
        monkeypatch.setenv(name, "")
    for extra in ([], ["--mentions"]):
        monkeypatch.setattr(sys, "argv", ["run", "--no-films", *extra])
        with pytest.raises(SystemExit):
            runner.main()
    assert seen == ["false", "true"]
    items = [SimpleNamespace(metadata={"expected_mentions": ["Three Sisters (Anton Chekhov)"]}), SimpleNamespace(metadata=None)]
    assert runner.cases_to_run(items, True) == items and runner.cases_to_run(items, False) == items[1:]
