"""Does the grounding guard still catch an invented place? (ai-private#30)

The guard that weakens an unsupported "literal" or "historical" stop matches a
name's words against the research, in any order, and lets a name of three or more
words miss one. So a long invented name can pass on words scattered over the text.
Two deterministic facts are written into every itinerary eval case:

- what the guard did to the composed journey (``stops_downgraded``, with names);
- whether it catches the case's ``adversarial_stops``: long names that no research
  supports, written into the evalset. They are checked against the research THIS
  run made, because real research holds far more incidental words than a
  hand-written text. No model sees them and nothing is spent on them.

A missed name is a finding to file as its own card. It does not fail the run.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from core.extraction import downgrade_ungrounded_match_types, grounding_token_set
from core.guard_counts import STOPS_DOWNGRADED, TITLES_DROPPED


def probe_adversarial_stops(names: Any, grounding_text: str, evidence_disqualified: bool = False) -> Optional[dict]:
    """Which invented names the production guard weakens, against one run's research.

    None when the case has no names. ``measured`` is False when the run holds no
    usable research: the guard then passes or weakens everything, whatever the name.
    """
    if not names:
        return None
    if evidence_disqualified or not grounding_token_set(grounding_text):
        return {"measured": False, "stops": len(names), "caught": [], "missed": []}
    stops = [{"name": name, "match_type": "literal"} for name in names]
    downgrade_ungrounded_match_types({"cities": [{"stops": stops}]}, grounding_text)
    caught = [s["name"] for s in stops if s["match_type"] != "literal"]
    return {
        "measured": True,
        "stops": len(stops),
        "caught": caught,
        "missed": [n for n in names if n not in caught],
    }


def summarize_grounding_guard(
    counts: Dict[str, List[str]], adversarial: Optional[dict] = None, *, recommends_books: bool = False
) -> Dict[str, Any]:
    """One case's block. ``titles_dropped`` is None for a run that asks for no books:
    the recommendation filter never ran, which is not the same as dropping nothing."""
    return {
        "stops_downgraded": len(counts[STOPS_DOWNGRADED]),
        "downgraded_stops": list(counts[STOPS_DOWNGRADED]),
        "titles_dropped": len(counts[TITLES_DROPPED]) if recommends_books else None,
        "dropped_titles": list(counts[TITLES_DROPPED]),
        "adversarial": adversarial,
    }


def aggregate_grounding_guard(case_results: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The dataset roll-up. None when no case carried the block."""
    present = [c["grounding_guard"] for c in case_results if c.get("grounding_guard")]
    if not present:
        return None
    titles = [e["titles_dropped"] for e in present if e["titles_dropped"] is not None]
    probes = [e["adversarial"] for e in present if e.get("adversarial")]
    measured = [p for p in probes if p["measured"]]
    return {
        "cases": len(present),
        "stops_downgraded": sum(e["stops_downgraded"] for e in present),
        "downgraded_stops": [n for e in present for n in e["downgraded_stops"]],
        "titles_dropped": sum(titles) if titles else None,
        "dropped_titles": [n for e in present for n in e["dropped_titles"]],
        "adversarial_stops": sum(p["stops"] for p in measured),
        "adversarial_caught": sum(len(p["caught"]) for p in measured),
        "adversarial_missed": [n for p in measured for n in p["missed"]],
        "adversarial_cases_unmeasured": len(probes) - len(measured),
    }


def grounding_guard_report_lines(guard: Optional[Dict[str, Any]]) -> List[str]:
    if not guard:
        return []
    titles = guard["titles_dropped"]
    lines = [
        f"Grounding guard [deterministic]: {guard['stops_downgraded']} stop(s) weakened to vibe, "
        f"{'no book recommendations in this run' if titles is None else f'{titles} recommended title(s) dropped'}, "
        f"in {guard['cases']} case(s)"
    ]
    if guard["adversarial_stops"] or guard["adversarial_cases_unmeasured"]:
        lines.append(
            f"  invented stops caught: {guard['adversarial_caught']}/{guard['adversarial_stops']}"
            + (f"; {guard['adversarial_cases_unmeasured']} case(s) had no research to check against"
               if guard["adversarial_cases_unmeasured"] else "")
        )
    lines.extend(f"  MISSED invented stop (file a card): {name}" for name in guard["adversarial_missed"])
    return lines
