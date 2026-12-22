"""Control characters in model text (storyland-ai-private#99).

On 2026-11-25 one live eval run of *The Girl with the Dragon Tattoo* (prompt
v7, Langfuse trace 3d76dff3) came back with ``S\\u0006dermalm``,
``G\\u0006tgatan`` and ``Ryssg\\u0006rden``. The control character was in the
model's own JSON: its raw response wrote the escape ``\\u0006`` where the
letter belonged, 14 times, and ``json.loads`` decoded it faithfully. The
composer's prompt carries these names as ASCII escapes (``S\\u00f6dermalm``,
``core.prompts`` builds it with ``json.dumps``), and in that run the model
answered in escapes too and copied them wrongly. The other runs answered with
the plain letters.

The lost letter cannot be recovered from the output (``ö`` and ``å`` both
became U+0006), so nothing is guessed: the character is removed and the name
stays readable ("Sdermalm"). Tab and newline are kept; every other C0 control
character (U+0000 to U+001F) and DEL (U+007F) goes.

A leaf module with no project imports, so ``core.extraction``, the Langfuse
plugin and the eval can all use it.
"""

from __future__ import annotations

import json
import re
from typing import Any, List, Tuple

# U+0000-U+0008, U+000B-U+001F and U+007F: every C0 control except \t (09) and \n (0A).
_CONTROL = re.compile("[\x00-\x08\x0b-\x1f\x7f]")


def strip_control_chars(value: Any, path: str = "") -> Tuple[Any, List[Tuple[str, int]]]:
    """Return ``value`` with control characters removed from every string in it.

    Walks dicts and lists (keys are left alone). The second item lists, for
    each string that changed, its field path (keys and indexes only, never the
    text) and how many characters were removed. A value with nothing to remove
    comes back unchanged and equal to the input.
    """
    if isinstance(value, str):
        removed = len(_CONTROL.findall(value))
        if not removed:
            return value, []
        return _CONTROL.sub("", value), [(path, removed)]
    if isinstance(value, dict):
        out: dict = {}
        found: List[Tuple[str, int]] = []
        for key, item in value.items():
            clean, hits = strip_control_chars(item, f"{path}.{key}" if path else str(key))
            out[key] = clean
            found.extend(hits)
        return (out, found) if found else (value, [])
    if isinstance(value, list):
        items: list = []
        found = []
        for index, item in enumerate(value):
            clean, hits = strip_control_chars(item, f"{path}[{index}]")
            items.append(clean)
            found.extend(hits)
        return (items, found) if found else (value, [])
    return value, []


def count_control_chars(value: Any) -> int:
    """How many control characters ``value`` holds, as the code will read it.

    A string that is a JSON document (a model's raw answer) is decoded first,
    because there the character is written as an escape (``\\u0006``) and only
    appears once ``json.loads`` reads it. Any other string is counted as it is.
    """
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except (ValueError, TypeError):
            decoded = None
        if isinstance(decoded, (dict, list)):
            value = decoded
    return sum(n for _path, n in strip_control_chars(value)[1])
