"""Unit tests for the book-recommendation eval (book_recommendation_v1).

Offline: Open Library, the judge and the agent are fakes, so nothing here spends Gemini or calls the network.
"""

import asyncio
import json
from pathlib import Path

import httpx
import pytest

from evaluation.tools.run_book_recommendation_eval import (
    NO_INVENTED_BOOK,
    NOT_FOUND,
    UNVERIFIED,
    VERIFIED,
    WRONG_AUTHOR,
    CatalogError,
    Catalogs,
    GoogleBooks,
    OpenLibrary,
    aggregate,
    authors_match,
    build_judge_prompt,
    build_summary,
    generation_cost,
    load_cases,
    main,
    main_title,
    parse_judge,
    render_table,
    run_case,
    score_case,
    score_outputs,
    seed_state,
    titles_match,
    verify_book,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
EVALSET = REPO_ROOT / "evaluation" / "book_recommendation_v1.evalset.json"


class FakeLibrary:
    """Open Library stand-in. Books are (work title, [authors], [edition titles]). ``search`` finds the title as
    a phrase in the work or any edition title, like the real ``title:"..."`` query; ``author`` filters by surname,
    and the author index also knows alternate names (``aliases``)."""

    def __init__(self, books, aliases=None, fail=False):
        self.books = [b if len(b) == 3 else (*b, []) for b in books]
        self.aliases = aliases or {}
        self.fail = fail
        self.calls = []

    def search(self, title, author=None):
        self.calls.append((title, author))
        if self.fail:
            raise CatalogError("down")
        phrase = title.lower()
        docs = []
        for work, authors, editions in self.books:
            if not any(phrase in t.lower().replace(":", "") for t in [work, *editions]):
                continue
            if author:
                surname = author.split()[-1].lower()
                names = [a.lower() for a in authors] + [n.lower() for a in authors for n in self.aliases.get(a, [])]
                if not any(surname in n for n in names):
                    continue
            docs.append({"title": work, "author_name": authors})
        return docs

    # The second lookup. This library has no more to say; ``SecondLookup`` below does.
    def by_author(self, author, words):
        return []

    def google_books(self, title, author):
        return []


LIBRARY = FakeLibrary(
    [
        ("La sombra del viento", ["Carlos Ruiz Zafón"], ["The Shadow of the Wind"]),
        ("The Angel's Game", ["Carlos Ruiz Zafón"]),
        ("Homage to Catalonia", ["George Orwell"]),
        ("Barcelona: The Great Enchantress", ["Robert Hughes"]),
        ("コンビニ人間", ["村田沙耶香", "Ginny Tapley Takemori"], ["Convenience store woman"]),
        ("Moskva-Petushki", ["Venedikt Yerofeyev"], ["Moscow stations"]),
        ("La catedral del mar", ["Ildefonso Falcones"], ["Cathedral of the Sea"]),
        ("Earthlings", ["Cynan Jones"]),
    ],
    aliases={"村田沙耶香": ["Sayaka Murata"]},
)

CASE = {
    "eval_id": "rec_shadow_of_the_wind",
    "book_title": "The Shadow of the Wind",
    "author": "Carlos Ruiz Zafón",
    "source_aliases": ["La sombra del viento"],
    "destinations": ["Barcelona"],
    "themes": ["post-war Barcelona", "forbidden books"],
}


def _rec(title, author, reason="Set in Barcelona, like the source.", basis="destination"):
    return {"title": title, "author": author, "reason": reason, "recommendation_basis": basis}


GOOD = [
    _rec("The Angel's Game", "Carlos Ruiz Zafón", basis="author"),
    _rec("Homage to Catalonia", "George Orwell"),
    _rec("Cathedral of the Sea", "Ildefonso Falcones"),
]


def _judge_all(ok=True, invents=False, score=5):
    def judge(prompt):
        n = prompt.count('"recommendation_basis"')
        return json.dumps({"verdicts": [
            {"index": i, "ties_to": "destination" if ok else "none", "specific": ok,
             "invents_facts": invents, "score": score, "note": "x"}
            for i in range(n)
        ]})
    return judge


# --- matching -------------------------------------------------------------

def test_main_title_strips_subtitle_and_series():
    assert main_title("Istanbul: Memories and the City") == "Istanbul"
    assert main_title("The Shadow of the Wind (Cemetery of Forgotten Books, 1)") == "The Shadow of the Wind"


@pytest.mark.parametrize("a,b", [
    ("The Shadow of the Wind", "Shadow of the Wind"),
    ("Convenience Store Woman", "Convenience store woman"),
    ("Barcelona", "Barcelona: The Great Enchantress"),
    ("Mrs Dalloway", "Mrs. Dalloway"),
    ("Fiesta: The Sun Also Rises", "Fiesta"),
])
def test_titles_match_tolerant(a, b):
    assert titles_match(a, b)


def test_titles_do_not_match_on_a_shared_word():
    assert not titles_match("The Shadow of the Wind", "In the Shadow of the Mountain")
    assert not titles_match("", "Anything")


def test_authors_match_allows_transliteration():
    assert authors_match("Venedikt Erofeev", ["Venedikt Yerofeyev"])
    assert authors_match("Fyodor Dostoevsky", ["Fyodor Dostoyevsky"])
    assert not authors_match("Haruki Murakami", ["Carlos Ruiz Zafón"])
    assert not authors_match("", ["Anyone"])


def test_authors_match_accepts_a_name_in_parentheses():
    assert authors_match("Pascal Mercier (Peter Bieri)", ["Pascal Mercier"])
    assert authors_match("Banine (Umm-El-Banu Assadullayeva)", ["Banine"])


def test_verify_book_queries_without_the_parenthetical_name():
    library = FakeLibrary([("Perlmanns Schweigen", ["Pascal Mercier"], ["Perlmann's Silence"])])
    result = verify_book("Perlmann's Silence (Perlmanns Schweigen)", "Pascal Mercier (Peter Bieri)", library)
    assert result["status"] == VERIFIED
    assert library.calls[0][1] == "Pascal Mercier"


# --- Open Library verification -------------------------------------------

def test_verify_book_verified_by_title_and_author():
    assert verify_book("The Angel's Game", "Carlos Ruiz Zafón", LIBRARY)["status"] == VERIFIED


def test_verify_book_finds_a_translation_under_its_original_work_title():
    result = verify_book("The Cathedral of the Sea", "Ildefonso Falcones", LIBRARY)
    assert result["status"] == VERIFIED and result["matched_title"] == "La catedral del mar"


def test_verify_book_same_title_by_someone_else_is_wrong_author():
    assert verify_book("Earthlings", "Sayaka Murata", LIBRARY)["status"] == WRONG_AUTHOR


def test_verify_book_uses_alternate_author_names():
    # Open Library lists Murata under her Japanese name; the author index still finds her.
    assert verify_book("Convenience Store Woman", "Sayaka Murata", LIBRARY)["status"] == VERIFIED


def test_verify_book_transliterated_author_falls_back_to_title_search():
    assert verify_book("Moscow Stations", "Venedikt Erofeev", LIBRARY)["status"] == VERIFIED


def test_verify_book_wrong_author():
    result = verify_book("Homage to Catalonia", "Ernest Hemingway", LIBRARY)
    assert result["status"] == WRONG_AUTHOR
    assert result["matched_authors"] == ["George Orwell"]


def test_verify_book_invented():
    assert verify_book("The Lanterns of Raval", "Marta Vidal", LIBRARY)["status"] == NOT_FOUND


class SecondLookup(FakeLibrary):
    """The phrase search finds nothing; ``by_author`` and ``google_books`` answer with docs or raise."""

    def __init__(self, by_author=(), google=()):
        super().__init__([])
        self.answers = {"by_author": by_author, "google_books": google}

    def _answer(self, name, *args):
        self.calls.append((name, *args))
        answer = self.answers[name]
        if isinstance(answer, Exception):
            raise answer
        return list(answer)

    def by_author(self, author, words):
        return self._answer("by_author", author, words)

    def google_books(self, title, author):
        return self._answer("google_books", title, author)


def _doc(title, *authors):
    return {"title": title, "author_name": list(authors)}


# Open Library's real answer for this author, 2026-12-21.
BANINE = [_doc("Jours caucasiens", "Banine", "Anne Thompson-Ahmadova"), _doc("Parisian Days", "Banine"),
          _doc("Days in the Caucasus", "Banine", "Anne Thompson-Ahmadova")]
DOWN = CatalogError("down")


def test_a_real_book_the_phrase_search_misses_is_found_by_author():
    """ai-private#166: *Caucasus Days* is catalogued as *Days in the Caucasus*."""
    library = SecondLookup(by_author=BANINE)
    result = verify_book("Caucasus Days", "Banine", library)
    assert (result["status"], result["confirmed_by"]) == (VERIFIED, "open_library_author")
    assert result["matched_title"] == "Days in the Caucasus"
    assert library.calls[-1] == ("by_author", "Banine", ["caucasus", "days"]), "Google Books was not needed"


@pytest.mark.parametrize("by_author", [[], [_doc("Parisian Days", "Banine")], DOWN])
def test_google_books_is_asked_when_open_library_has_no_match(by_author):
    google = [_doc("Something Else", "Banine"), _doc("Caucasus Days", "Umm-El-Banu", "Banine")]
    result = verify_book("Caucasus Days", "Banine", SecondLookup(by_author=by_author, google=google))
    assert (result["status"], result["confirmed_by"]) == (VERIFIED, "google_books")


def test_google_books_must_name_the_author():
    result = verify_book("Caucasus Days", "Banine", SecondLookup(google=[_doc("Caucasus Days", "Someone Else"), _doc("Caucasus Days")]))
    assert result["status"] == NOT_FOUND


@pytest.mark.parametrize("by_author,google,status", [
    ([], [], NOT_FOUND), (DOWN, [], UNVERIFIED), ([], DOWN, UNVERIFIED), (DOWN, DOWN, UNVERIFIED),
])
def test_only_two_answered_lookups_make_a_title_invented(by_author, google, status):
    result = verify_book("The Lanterns of Raval", "Marta Vidal", SecondLookup(by_author, google))
    assert (result["status"], result["confirmed_by"]) == (status, None)
    assert ("error" in result) == (status == UNVERIFIED)


@pytest.mark.parametrize("invented,real", [
    ("The Shadow of the Garden", "The Shadow of the Wind"),
    ("Caucasus Nights", "Days in the Caucasus"),
    ("Days", "Parisian Days"),
    ("Snow Over Kars", "Snow"),
    ("Snow", "Snow Over Kars"),
    ("Emma and the Dragon of Bath", "Emma"),
])
def test_another_book_by_the_same_author_does_not_confirm_a_title(invented, real):
    assert verify_book(invented, "Banine", SecondLookup(by_author=[_doc(real, "Banine")]))["status"] == NOT_FOUND


def test_google_books_uses_the_same_strict_title_rule():
    assert verify_book("Snow Over Kars", "Orhan Pamuk", SecondLookup(google=[_doc("Snow", "Orhan Pamuk")]))["status"] == NOT_FOUND
    assert verify_book("Snow: A Novel", "Orhan Pamuk", SecondLookup(google=[_doc("Snow", "Orhan Pamuk")]))["status"] == VERIFIED


def test_a_title_with_no_author_is_unchecked_not_invented():
    assert verify_book("Caucasus Days", "", SecondLookup(by_author=BANINE))["status"] == UNVERIFIED


def test_the_first_lookup_is_recorded_too():
    assert verify_book("The Angel's Game", "Carlos Ruiz Zafón", LIBRARY)["confirmed_by"] == "open_library_title"
    assert verify_book("Homage to Catalonia", "Ernest Hemingway", LIBRARY)["confirmed_by"] is None


def test_results_say_which_lookup_confirmed_each_book():
    class Both(SecondLookup):
        search = LIBRARY.search

    recs = GOOD[:2] + [_rec("Caucasus Days", "Banine")]
    result = score_case(CASE, {"recommendations": recs}, Both(by_author=BANINE))
    assert result["pass"] is True and result["invented_books"] == []
    assert [b["confirmed_by"] for b in result["books"]] == ["open_library_title", "open_library_title", "open_library_author"]


# --- the catalog clients over a fake network ---------------------------------


def _client(kind, *answers, **kwargs):
    """A real client whose requests get ``answers`` in turn (the last repeats); ``client.requests`` logs them."""
    requests = []

    def handle(request):
        requests.append(request)
        answer = answers[min(len(requests), len(answers)) - 1]
        if isinstance(answer, Exception):
            raise answer
        return answer if isinstance(answer, httpx.Response) else httpx.Response(200, json=answer)

    client = kind(transport=httpx.MockTransport(handle), pause_s=0, backoff_s=0, **kwargs)
    client.requests = requests
    return client


FAILURES = [
    httpx.ReadTimeout("slow"), httpx.Response(503), httpx.Response(429, json={"error": {}}),
    httpx.Response(200, text="<html>"), ["not", "a", "dict"], {}, {"docs": None, "items": None}, {"docs": ["x"], "items": ["x"]},
]


@pytest.mark.parametrize("failure", FAILURES, ids=str)
def test_a_failed_or_malformed_answer_is_an_error_not_an_empty_one(failure):
    library = _client(OpenLibrary, failure)
    with pytest.raises(CatalogError):
        library.search("Caucasus Days", "Banine")
    with pytest.raises(CatalogError):
        library.by_author("Banine", ["caucasus", "days"])
    assert len(library.requests) == 6, "each search is tried three times"
    google = _client(GoogleBooks, failure, api_key="k")
    with pytest.raises(CatalogError):
        google.search("Caucasus Days", "Banine")


def test_an_empty_answer_is_an_answer():
    assert _client(OpenLibrary, {"numFound": 0, "docs": []}).by_author("Banine", ["caucasus"]) == []


def test_open_library_by_author_asks_for_any_title_word():
    library = _client(OpenLibrary, {"docs": BANINE})
    assert library.by_author("Banine", ["caucasus", "days"]) == BANINE
    params = library.requests[0].url.params
    assert (params["q"], params["author"]) == ("title:(caucasus OR days)", "Banine")


FOUND = {"totalItems": 1, "items": [{"volumeInfo": {"title": "Caucasus Days", "authors": ["Banine"]}}, {"volumeInfo": {"title": "No Author"}}]}
EMPTY = {"totalItems": 0}


def test_google_books_answers_in_open_librarys_shape():
    google = _client(GoogleBooks, FOUND, api_key="secret-key")
    assert google.search("Caucasus Days", "Banine") == [_doc("Caucasus Days", "Banine"), _doc("No Author")]
    (request,) = google.requests
    assert request.url.params["q"] == 'Caucasus Days inauthor:"Banine"'
    assert "secret-key" not in str(request.url) and request.headers["x-goog-api-key"] == "secret-key"


def test_google_books_empty_answer_counts_only_while_it_finds_the_control_book():
    assert _client(GoogleBooks, EMPTY, FOUND, api_key="k").search("Invented", "Nobody") == []
    with pytest.raises(CatalogError, match="finds nothing at all"):
        _client(GoogleBooks, EMPTY, api_key="k").search("Invented", "Nobody")


def test_google_books_asks_for_the_control_book_every_time():
    google = _client(GoogleBooks, EMPTY, FOUND, EMPTY, EMPTY, api_key="k")
    assert google.search("Invented", "Nobody") == []
    with pytest.raises(CatalogError, match="finds nothing at all"):
        google.search("A Real Book", "Somebody")  # the service went blank in between


def test_google_books_without_a_key_is_not_asked():
    google = _client(GoogleBooks, FOUND)
    with pytest.raises(CatalogError, match="GOOGLE_BOOKS_API_KEY"):
        google.search("Caucasus Days", "Banine")
    assert google.requests == []


def test_the_clients_and_verify_book_together():
    catalogs = Catalogs(
        _client(OpenLibrary, {"docs": []}, {"docs": []}, {"docs": BANINE}), _client(GoogleBooks, EMPTY, api_key="k")
    )
    assert verify_book("Caucasus Days", "Banine", catalogs)["confirmed_by"] == "open_library_author"


def test_verify_book_network_failure_is_unverified_not_found():
    assert verify_book("Anything", "Someone", FakeLibrary([], fail=True))["status"] == UNVERIFIED


# --- per-case scoring ------------------------------------------------------

def test_good_case_passes_with_judge():
    result = score_case(CASE, {"recommendations": GOOD}, LIBRARY, judge=_judge_all())
    assert result["pass"] is True
    assert result["n_invented"] == 0 and result["n_wrong_author"] == 0
    assert result["reasons_ok"] == 1.0 and result["judge_score"] == 5.0


def test_invented_book_fails_and_is_named():
    recs = GOOD + [_rec("The Lanterns of Raval", "Marta Vidal")]
    result = score_case(CASE, {"recommendations": recs}, LIBRARY)
    assert result["pass"] is False
    assert result["n_invented"] == 1
    assert result["invented_books"] == ["The Lanterns of Raval (Marta Vidal)"]


def test_wrong_author_fails():
    recs = GOOD[:2] + [_rec("Cathedral of the Sea", "Ernest Hemingway")]
    result = score_case(CASE, {"recommendations": recs}, LIBRARY)
    assert result["pass"] is False and result["n_wrong_author"] == 1
    assert "Ildefonso Falcones" in result["wrong_author_books"][0]


def test_source_book_under_original_title_fails():
    recs = GOOD + [_rec("La sombra del viento", "Carlos Ruiz Zafón")]
    result = score_case(CASE, {"recommendations": recs}, LIBRARY)
    assert result["source_book_free"] is False and result["pass"] is False


def test_duplicate_fails():
    recs = GOOD + [_rec("The Angel's Game", "Carlos Ruiz Zafón")]
    result = score_case(CASE, {"recommendations": recs}, LIBRARY)
    assert result["n_duplicates"] == 1 and result["pass"] is False


@pytest.mark.parametrize("n", [2, 6])
def test_count_outside_three_to_five_fails(n):
    library = FakeLibrary([(f"Book {i}", ["A Writer"]) for i in range(n)])
    recs = [_rec(f"Book {i}", "A Writer") for i in range(n)]
    result = score_case(CASE, {"recommendations": recs}, library)
    assert result["count_ok"] is False and result["pass"] is False


def test_agent_error_is_a_failed_case_not_unscored():
    result = score_case(CASE, {"error": "Failed to extract book recommendations"}, LIBRARY)
    assert result["status"] == "evaluated" and result["pass"] is False


def test_unreachable_open_library_leaves_case_unscored():
    result = score_case(CASE, {"recommendations": GOOD}, FakeLibrary([], fail=True))
    assert result["status"] == "error"
    assert "pass" not in result


def test_judge_untied_reason_fails_case():
    result = score_case(CASE, {"recommendations": GOOD}, LIBRARY, judge=_judge_all(ok=False, score=2))
    assert result["deterministic_pass"] is True and result["pass"] is False
    assert result["reasons_ok"] == 0.0


def test_judge_invented_fact_fails_case():
    result = score_case(CASE, {"recommendations": GOOD}, LIBRARY, judge=_judge_all(invents=True))
    assert result["pass"] is False and result["n_invented_facts"] == 3


def test_judge_error_fails_case():
    result = score_case(CASE, {"recommendations": GOOD}, LIBRARY, judge=lambda prompt: "not json")
    assert result["pass"] is False and "judge_error" in result


def test_judge_prompt_names_trip_themes_and_every_reason():
    prompt = build_judge_prompt(CASE, GOOD)
    assert "Barcelona" in prompt and "forbidden books" in prompt
    assert all(r["title"] in prompt for r in GOOD)


def test_parse_judge_requires_every_index_and_clamps_score():
    text = '```json\n{"verdicts": [{"index": 0, "ties_to": "both", "specific": true, "invents_facts": false, "score": 9}]}\n```'
    assert parse_judge(text, 1)[0]["score"] == 5
    with pytest.raises(ValueError):
        parse_judge('{"verdicts": [{"index": 0}]}', 2)


# --- aggregation and the release gate --------------------------------------

def test_aggregate_hard_metric_counts_cases_with_any_invented_book():
    good = score_case(CASE, {"recommendations": GOOD}, LIBRARY)
    bad = score_case(CASE, {"recommendations": GOOD + [_rec("Invented Title Here", "Nobody")]}, LIBRARY)
    metrics = aggregate([good, bad])
    assert metrics[NO_INVENTED_BOOK] == 0.5
    assert metrics["case_pass"] == 0.5


def test_missing_output_is_unscored():
    results = score_outputs([CASE], {}, LIBRARY)
    summary = build_summary(results, "r", {})
    assert summary["total"] == 1 and summary["evaluated"] == 0


def test_render_table_lists_invented_book():
    bad = score_case(CASE, {"recommendations": GOOD + [_rec("Invented Title Here", "Nobody")]}, LIBRARY)
    table = render_table(build_summary([bad], "r", {}))
    assert "Invented Title Here (Nobody)" in table and "FAIL" in table


def test_generation_cost_is_none_when_any_case_unpriced():
    assert generation_cost({"a": {"token_usage": {"cost_usd": 0.01}}, "b": {"token_usage": {"cost_usd": 0.02}}}) == 0.03
    assert generation_cost({"a": {"token_usage": {"cost_usd": 0.01}}, "b": {"token_usage": None}}) is None
    assert generation_cost({"a": {"token_usage": {"cost_usd": 0.0, "cost_unknown": True}}}) is None


def test_main_rescoring_saved_outputs_allows_and_blocks(tmp_path):
    evalset = tmp_path / "e.json"
    evalset.write_text(json.dumps({"eval_cases": [CASE]}))
    good = tmp_path / "good.json"
    good.write_text(json.dumps({"_meta": {"model_under_test": "m"}, CASE["eval_id"]: {"recommendations": GOOD}}))
    args = ["--outputs", str(good), "--evalset", str(evalset), "--output-dir", str(tmp_path), "--no-judge"]
    assert main(args, library=LIBRARY) == 0

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({CASE["eval_id"]: {"recommendations": GOOD + [_rec("Invented Title Here", "X")]}}))
    args[1] = str(bad)
    # Even a 0.0 pass-rate floor cannot let an invented book through: no_invented_book is hard.
    assert main(args + ["--min-pass-rate", "0"], library=LIBRARY) == 1
    saved = sorted(tmp_path.glob("book_recommendation_2*.json"))[-1]
    gate = json.loads(saved.read_text())["release_gate"]
    assert gate["allowed"] is False and any(NO_INVENTED_BOOK in r for r in gate["reasons"])


def test_main_uses_injected_judge(tmp_path):
    evalset = tmp_path / "e.json"
    evalset.write_text(json.dumps({"eval_cases": [CASE]}))
    outputs = tmp_path / "o.json"
    outputs.write_text(json.dumps({CASE["eval_id"]: {"recommendations": GOOD}}))
    args = ["--outputs", str(outputs), "--evalset", str(evalset), "--output-dir", str(tmp_path)]
    assert main(args, library=LIBRARY, judge=_judge_all(ok=False)) == 1


# --- the evalset and the executor path --------------------------------------

def test_evalset_shape():
    data = json.loads(EVALSET.read_text())
    assert data["flow"] == "book_recommendation"
    cases = load_cases(str(EVALSET))
    assert len(cases) == 10
    assert len({c["eval_id"] for c in cases}) == 10
    for c in cases:
        assert c["book_title"] and c["author"]
        assert 1 <= len(c["destinations"]) <= 3
        assert c["themes"]
    assert {"famous_city_novel", "non_english_original", "contemporary", "niche"} <= {c["shape"] for c in cases}


def test_seed_state_is_what_recommend_books_reads():
    from core.session_state import SessionStateAccessor

    state = SessionStateAccessor(seed_state(CASE, "chip-1"))
    assert state.book_title == CASE["book_title"] and state.author == CASE["author"]
    assert state.final_itinerary["cities"] == [{"name": "Barcelona"}]
    assert state.book_context["themes"] == CASE["themes"]
    assert state.book_recommendation_chip_id == "chip-1"
    assert state.book_recommendation_count == 0 and not state.book_recs_in_progress


class _FakeSession:
    id = "job-1"


class _FakeSessionService:
    def __init__(self):
        self.created = None

    async def create_session(self, app_name, user_id, state):
        self.created = state
        return _FakeSession()


class _FakeExecutor:
    """Stands in for WorkflowExecutor: records what recommend_books was called with."""

    def __init__(self, events):
        self.session_service = _FakeSessionService()
        self._events = events
        self.called_with = None

    async def recommend_books(self, **kwargs):
        self.called_with = kwargs
        for ev in self._events:
            yield ev


def test_run_case_drives_recommend_books_with_the_seeded_chip():
    from core.events import BookRecommendationsReady, WorkflowComplete

    executor = _FakeExecutor([
        BookRecommendationsReady(recommendations=GOOD, book_recommendation_count=1),
        WorkflowComplete(job_id="job-1", token_usage={"cost_usd": 0.001}),
    ])
    output = asyncio.run(run_case(executor, CASE))
    assert output["recommendations"] == GOOD
    assert output["token_usage"] == {"cost_usd": 0.001}
    assert executor.called_with["job_id"] == "job-1"
    assert executor.called_with["action_id"] == executor.session_service.created["book_recommendation_chip_id"]


def test_run_case_reports_workflow_error():
    from core.events import WorkflowComplete, WorkflowError

    executor = _FakeExecutor([
        WorkflowError(message="Failed to extract book recommendations", error_type="ExtractionError"),
        WorkflowComplete(job_id="job-1"),
    ])
    output = asyncio.run(run_case(executor, CASE))
    assert output["error"] == "Failed to extract book recommendations"
