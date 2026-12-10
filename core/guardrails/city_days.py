"""A city's days cover its stops (QA 2026-12-09, item 52).

Notting Hill (1999) got "London · 2 days" with five stops timed Morning,
Afternoon, Morning, Afternoon and Full day. The film composer still carries
v8's "1-3 days" line, while books ask for "about 3-4 stops per day" (prompt
v10). Whatever the prompt says, the page must not promise fewer days than the
stops need.

``fit_days_to_stops`` raises ``days_suggested`` to what the stops need, capped
at ``CityPlan``'s 7. Since the QA retest of 2026-12-10 it also lowers a city
that has more days than stops can fill (The Master and Margarita: six stops
over five days in Moscow) to ``days_most``: one day per full-day stop plus one
day per two other stops. The rules for the lower bound:

* a ``full_day`` stop is a day on its own;
* the other stops need ``ceil(n / 4)`` days (the v10 pace), and at least one
  day per stop in the busiest part of the day (two mornings are two days),
  but never more than ``ceil(n / 2)``, so a composer that times every museum
  "morning" does not turn six stops into six days.
"""

import math
from collections import Counter
from typing import Optional

from common.logging import get_logger

logger = get_logger("storyland.guardrails.city_days")

MAX_DAYS = 7  # CityPlan.days_suggested le=7
STOPS_PER_DAY = 4
_SLOTS = ("morning", "afternoon", "evening")


def days_needed(stops: list) -> int:
    """The fewest days that hold ``stops`` by the rules above (0 for no stops)."""
    timed = [s for s in stops if isinstance(s, dict)]
    full = sum(1 for s in timed if s.get("time_of_day") == "full_day")
    rest = [s for s in timed if s.get("time_of_day") != "full_day"]
    if not rest:
        return full
    slots = Counter(s.get("time_of_day") for s in rest if s.get("time_of_day") in _SLOTS)
    busiest = max(slots.values(), default=0)
    by_slot = min(busiest, math.ceil(len(rest) / 2))
    return full + max(math.ceil(len(rest) / STOPS_PER_DAY), by_slot)


def days_most(stops: list) -> int:
    """The most days ``stops`` can fill: a day per full-day stop, a day per two others."""
    timed = [s for s in stops if isinstance(s, dict)]
    full = sum(1 for s in timed if s.get("time_of_day") == "full_day")
    return full + math.ceil((len(timed) - full) / 2)


def fit_days_to_stops(itinerary: Optional[dict]) -> Optional[dict]:
    """Bring each city's ``days_suggested`` between ``days_needed`` and ``days_most``; mutates and returns it."""
    if not isinstance(itinerary, dict):
        return itinerary
    raised = lowered = 0
    for city in itinerary.get("cities") or []:
        if not isinstance(city, dict) or not isinstance(city.get("stops"), list):
            continue
        try:
            current = int(city.get("days_suggested") or 1)
        except (TypeError, ValueError):
            current = 1
        needed = min(MAX_DAYS, days_needed(city["stops"]))
        most = min(MAX_DAYS, days_most(city["stops"]))
        if needed > current:
            city["days_suggested"] = needed
            raised += 1
        elif most and current > most:
            city["days_suggested"] = most
            lowered += 1
    if raised:
        logger.info("city_days_raised", cities=raised, reason="stops_need_more_days")
    if lowered:
        logger.info("city_days_lowered", cities=lowered, reason="more_days_than_stops_fill")
    return itinerary
