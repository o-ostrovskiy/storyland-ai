"""A landmark with neither a city nor a region is rejected (storyland-ai-private#46)."""

import json

import pytest
from google.adk.utils._schema_utils import validate_schema
from pydantic import ValidationError
from structlog.testing import capture_logs

from models.discovery import LandmarkDiscovery, LandmarkInfo

BASE = {"name": "Kennedy Meadows", "connection": "Cheryl resupplies here"}


@pytest.mark.parametrize("extra", [{}, {"city": None, "region": None}, {"city": " ", "region": ""}])
def test_no_city_and_no_region_fails(extra):
    with pytest.raises(ValidationError, match="needs a city or a region"):
        LandmarkInfo(**BASE, **extra)


def test_a_city_alone_is_enough():
    assert LandmarkInfo(**BASE, city="Onyx").city == "Onyx"


def test_a_region_alone_is_enough():
    assert LandmarkInfo(**BASE, region="Sierra Nevada, California").city is None


def test_one_landmark_without_a_location_does_not_fail_the_discovery():
    """Through ADK's own check of the formatter's answer, which validates the whole list at once."""
    answer = {"landmarks": [
        {**BASE, "region": "Sierra Nevada, California"}, BASE, {**BASE, "name": "221B", "city": "London"},
    ]}
    with capture_logs() as logs:
        saved = validate_schema(LandmarkDiscovery, json.dumps(answer))
    assert [m["name"] for m in saved["landmarks"]] == ["Kennedy Meadows", "221B"]
    (line,) = [e for e in logs if e["event"] == "landmarks_without_location_dropped"]
    assert (line["count"], line["total"]) == (1, 3)


def test_another_defect_still_fails_the_answer():
    with pytest.raises(ValidationError):
        validate_schema(LandmarkDiscovery, json.dumps({"landmarks": [{"name": "X", "city": "London"}]}))


def test_the_rule_is_not_sent_to_the_model():
    """The classes are the model's output schema; the rule lives in code only."""
    assert "needs a city" not in json.dumps(LandmarkDiscovery.model_json_schema())
