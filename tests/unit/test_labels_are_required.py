"""The formatters may not leave a place's label out (P2 run, paid evals of 2026-12-26).

The researcher wrote "Uffizi Gallery | … | IN_BOOK | …" for every place. For 6 of 23 books
the formatter answered with no ``landmark_type`` for 56 of 329 places, and its schema
allowed that: the field was optional. These tests read the schema that the API is sent.
"""

import pytest
from google.genai import Client
from google.genai import _transformers as transformers
from structlog.testing import capture_logs

from models.discovery import CityDiscovery, LandmarkDiscovery

PLACE = {"name": "Uffizi Gallery", "city": "Florence", "connection": "The Caseys visit it."}


def _sent(model, field):
    schema = transformers.t_schema(Client(api_key="unused")._api_client, model)
    return schema.properties[field].items


def test_the_model_must_label_every_landmark():
    place = _sent(LandmarkDiscovery, "landmarks")
    assert "landmark_type" in place.required and not place.properties["landmark_type"].nullable
    assert "filmed_and_set" in place.properties["landmark_type"].description
    # What the research may not know stays optional.
    assert set(place.required) == {"name", "connection", "landmark_type"}


def test_the_model_must_decide_on_every_citys_role():
    city = _sent(CityDiscovery, "cities")
    assert "city_role" in city.required and city.properties["city_role"].nullable


@pytest.mark.parametrize("label", [{}, {"landmark_type": None}, {"landmark_type": "  "}])
def test_an_answer_without_a_label_still_loads_and_is_logged(label):
    """A saved answer, or a model that ignores the schema, must not fail the discovery."""
    with capture_logs() as logs:
        found = LandmarkDiscovery.model_validate({"landmarks": [{**PLACE, **label}, {**PLACE, "landmark_type": "in_book"}]})
    assert len(found.landmarks) == 2
    assert [(e["event"], e["count"], e["total"]) for e in logs] == [("landmarks_without_label", 1, 2)]
    assert CityDiscovery.model_validate({"cities": [{"name": "Florence", "country": "Italy", "relevance": "r"}]}).cities


def test_a_labeled_answer_logs_nothing():
    with capture_logs() as logs:
        LandmarkDiscovery.model_validate({"landmarks": [{**PLACE, "landmark_type": "in_book"}]})
    assert logs == []
