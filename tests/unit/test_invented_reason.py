"""storyland-ai-private#75: the invented-reason check (evaluation/tools/invented_reason.py)."""

import json
from pathlib import Path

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


def test_the_scheduled_eval_records_it_per_case_and_prints_it():
    import evaluation.tools.run_scheduled_eval as runner

    src = Path(runner.__file__).read_text()
    assert '"invented_reasons": summarize_invented_reasons(itinerary_data),' in src
    assert '"invented_reasons": aggregate_invented_reasons(case_results),' in src
    assert 'f"Invented reasons [deterministic]: ' in src
