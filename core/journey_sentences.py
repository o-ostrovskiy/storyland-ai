"""The text check of a fresh journey: edit the whole text, then fix single sentences (ai-private#190).

A draft that breaks a wording rule is edited as a whole, with the prompt of
``core/journey_rewrite.py``. That call does more than remove words: without it the texts
were longer and read like a brochure (paid run of 17 books, 2026-12-26). But one refused
word used to throw the whole edit away, after three tries. Now the edit is kept, and only
the sentences that still break a rule are sent again; those answers cannot touch a stop,
and a sentence that is fixed stays fixed when another one is refused.

The rules are ``faults`` in ``core/journey_rewrite.py``.
"""

from __future__ import annotations

import copy
import json
import re
from typing import Any, Optional

from common.logging import get_logger
from core.journey_rewrite import (
    _YEAR,
    Fault,
    Generate,
    RewriteError,
    _json_of,
    _texts,
    build_prompt,
    clear_vague_sources,
    faults,
    merge,
    new_years,
    refused_words,
    retry_prompt,
    rewrite_prompt_text,
    sentence_spans,
)
from core.reading_highlights import (
    known_names,
    pick_highlights,
    restore_itinerary_place_case,
    restore_itinerary_possessives,
    strip_itinerary_markdown,
)

logger = get_logger("storyland.core.journey_sentences")

SENTENCE_FIX_PROMPT_VERSION = "sentence_fix_v1"

_TOP = {"headline", "summary_text"}
_STOP = {"reason", "book_hook", "notes"}
#: The highlight list that belongs to a text.
_HIGHLIGHTS = {"summary_text": "summary_highlights", "overview": "overview_highlights", "reason": "highlights"}

# "The real abbey that inspired…", "the real-world model for…": the word adds nothing before
# a place, so code takes it out. Before anything else ("the real murderer") it can matter.
_PLACE_WORD = (
    r"(?:abbey|apartment|bar|bookshop|bookstore|bridge|building|café|cafe|castle|cathedral|cemetery|church|city|cottage|"
    r"district|estate|farm|garden|gardens|hotel|house|houses|inspiration|island|library|location|locations|mansion|manor|"
    r"market|model|monastery|museum|neighborhood|painting|park|place|places|prison|pub|restaurant|river|school|setting|"
    r"shop|site|sites|square|station|street|streets|theater|theatre|tower|town|townhouse|village)"
)
_BEFORE = r"(?:(?!(?:of|in|at|on|to|behind|this|that|the|who|why|from|for|and)\b)[a-z]+\s+){0,2}"
_REAL = re.compile(rf"\b(the|a|this|these|The|A|This|These)\s+real(?! estate)(?:-world|-life)?\s+(?={_BEFORE}{_PLACE_WORD}\b)")
_REAL_START = re.compile(rf"^Real(?! estate)(?:-world|-life)?\s+(?={_BEFORE}{_PLACE_WORD}\b)")
#: Here "real" separates the place from something else, so it stays for the model.
_CONTRAST = re.compile(r"\b(?:not|never|instead|rather|unlike|replica|copy|set|sets|studio|than|but)\b|n't\b|\bst(?:and|ands|ood|anding) in\b", re.I)


def _editable(path: tuple) -> bool:
    if len(path) == 1:
        return path[0] in _TOP
    if path[0] != "cities":
        return False
    return (len(path) == 3 and path[2] == "overview") or (len(path) == 5 and path[2] == "stops" and path[4] in _STOP)


def _holder(itinerary: dict, path: tuple) -> Any:
    for part in path[:-1]:
        itinerary = itinerary[part]
    return itinerary


def _get(itinerary: dict, path: tuple) -> str:
    return _holder(itinerary, path)[path[-1]]


def _set(itinerary: dict, path: tuple, text: Optional[str]) -> None:
    _holder(itinerary, path)[path[-1]] = text


def _article(match: re.Match, text: str) -> str:
    """"a real abbey" -> "an abbey"."""
    word = match.group(1)
    if word in ("a", "A") and text[match.end():match.end() + 1] in "aeiou":
        word += "n"
    return word + " "


def _without_real(text: str) -> str:
    out = list(text)
    for start, end in reversed(sentence_spans(text)):
        sentence = text[start:end]
        if _CONTRAST.search(sentence):
            continue
        new = _REAL.sub(lambda m: _article(m, sentence), sentence)
        new = _REAL_START.sub("", new)
        if new != sentence:
            out[start:end] = new[:1].upper() + new[1:] if sentence[:1].isupper() else new
    return "".join(out)


def drop_real(itinerary: dict, title: str = "") -> dict:
    """The journey without an empty "real" before a place; the same object when there is none."""
    if re.search(r"\breal\b", title or "", re.IGNORECASE):
        return itinerary
    found = [(path, new) for path, text in _editable_texts(itinerary) if (new := _without_real(text)) != text]
    if not found:
        return itinerary
    out = copy.deepcopy(itinerary)
    for path, text in found:
        _set(out, path, text)
    _pick_highlights_again(out, {path for path, _ in found}, [])
    return out


def _text_paths(itinerary: dict) -> list[tuple]:
    paths: list[tuple] = [(key,) for key in ("headline", "summary_text")]
    for i, city in enumerate(itinerary.get("cities") or []):
        if isinstance(city, dict):
            paths.append(("cities", i, "overview"))
            paths += [("cities", i, "stops", k, field) for k, stop in enumerate(city.get("stops") or [])
                      if isinstance(stop, dict) for field in ("reason", "book_hook", "notes")]
    return paths


def _editable_texts(itinerary: dict) -> list[tuple[tuple, str]]:
    return [(p, t) for p in _text_paths(itinerary) if isinstance(t := _holder(itinerary, p).get(p[-1]), str) and t]


def _pick_highlights_again(itinerary: dict, paths: set, names: list[str]) -> None:
    """The bold phrases of a changed text: those still in it, and the known names."""
    for path in paths:
        key = _HIGHLIGHTS.get(path[-1])
        holder = _holder(itinerary, path)
        if key and (names or holder.get(key)):
            holder[key] = pick_highlights(holder[path[-1]], holder.get(key), names)


def bad_sentences(itinerary: dict, title: str = "") -> list[tuple[tuple, int, int, list[str]]]:
    """(path, start, end, reasons) of every sentence that breaks a rule and can be changed."""
    found: dict[tuple, list[str]] = {}
    for fault in faults(itinerary, "", title):
        if _editable(fault.path):
            span = _span(_get(itinerary, fault.path), fault)
            reasons = found.setdefault((fault.path, *span), [])
            if fault.message not in reasons:
                reasons.append(fault.message)
    return [(*where, reasons) for where, reasons in found.items()]


def _span(text: str, fault: Fault) -> tuple[int, int]:
    return next(((s, e) for s, e in sentence_spans(text) if s <= fault.at < e), (0, len(text)))


def _item(itinerary: dict, path: tuple, start: int, end: int, reasons: list[str], refused: str) -> dict:
    text = _get(itinerary, path)
    item = {"field": path[-1], "text": text, "sentence": text[start:end], "problems": reasons}
    if path[0] == "cities":
        city = itinerary["cities"][path[1]]
        item["town"] = city.get("name")
        if len(path) == 5:
            stop = city["stops"][path[3]]
            item.update(stop=stop.get("name"), filming_scene=stop.get("filming_scene"), screen_claim=stop.get("screen_claim"))
    if refused:
        item["refused_answer"] = refused
    return item


def build_fix_prompt(
    itinerary: dict, todo: list, title: str, creator: str, kind: str, near_me: bool = False, refused: Optional[dict] = None,
    version: str = SENTENCE_FIX_PROMPT_VERSION,
) -> str:
    text = rewrite_prompt_text(version)
    work = kind if kind in ("film", "series") else "book"
    items = [{"id": n, **_item(itinerary, *bad, (refused or {}).get(bad[0], ""))} for n, bad in enumerate(todo, 1)]
    return (
        text["intro"].format(work=work)
        + text["rules"].format(work=work)
        + (text["near_me"].format(work=work) if near_me else "")
        + text["words"].format(words=", ".join(f'"{w}"' for w in refused_words()))
        + text["clarity_block"]
        + text["return_shape"]
        + json.dumps({"title": title, "creator": creator, "sentences": items}, ensure_ascii=False)
    )


def _apply(itinerary: dict, bad: tuple, answer: Any, years: set, title: str) -> str:
    """Put one new sentence in place. Returns why it was refused, or ""."""
    path, start, end, _ = bad
    if not isinstance(answer, str) or not (sentence := re.sub(r"\s+", " ", re.sub(r"\*+|__", "", answer)).strip()):
        return "no sentence came back"
    old = _get(itinerary, path)
    if len(sentence) > 2 * (end - start) + 80:
        return "the answer is much longer than the sentence"
    if new := sorted(set(_YEAR.findall(sentence)) - years):
        return f"new fact: the year {new[0]} is not in the old text; leave it out"
    _set(itinerary, path, old[:start] + sentence + old[end:])
    for fault in faults(itinerary, "", title):
        if fault.path == path and start <= fault.at < start + len(sentence):
            _set(itinerary, path, old)
            return fault.message
    return ""


async def fix_sentences(
    itinerary: dict, *, title: str, creator: str, kind: str, generate: Generate, near_me: bool = False, attempts: int = 3,
) -> tuple[dict, list[str]]:
    """(the journey with its bad sentences written again, why any sentence is still bad).

    Up to ``attempts`` model calls; each asks only for what is still bad and says why the
    last answer was refused. Never raises for an unusable answer: the good sentences of the
    other answers are kept. An error of the call itself is raised only when nothing was fixed."""
    out = copy.deepcopy(itinerary)
    years = set(_YEAR.findall(" ".join(_texts(itinerary))))
    refused: dict[tuple, str] = {}
    fixed = False
    for attempt in range(attempts):
        todo = bad_sentences(out, title)
        if not todo:
            break
        try:
            answer = _json_of(await generate(build_fix_prompt(out, todo, title, creator, kind, near_me, refused)))
            rows = answer.get("sentences")
            got = {str(r.get("id")): r.get("sentence") for r in rows if isinstance(r, dict)} if isinstance(rows, list) else {}
        except (RewriteError, ValueError) as exc:
            logger.info("sentence_fix_retry", attempt=attempt + 1, error=str(exc)[:200])
            continue
        except Exception:
            if not fixed:
                raise
            break  # the call failed after a good answer: keep what is fixed
        refused = {}
        # From the end of each text to its start, so the earlier positions stay true.
        for n, bad in sorted(enumerate(todo, 1), key=lambda row: -row[1][1]):
            why = _apply(out, bad, got.get(str(n)), years, title)
            if why:
                refused[bad[0]] = f"{str(got.get(str(n)) or '')[:300]} ({why[:200]})"
            else:
                fixed = True
        if refused:
            logger.info("sentence_fix_retry", attempt=attempt + 1, error=next(iter(refused.values()))[:200])
    return out, [reasons[0] for *_, reasons in bad_sentences(out, title)]


async def edit_text(
    itinerary: dict, *, title: str, creator: str, kind: str, generate: Generate, near_me: bool = False, attempts: int = 2,
) -> dict:
    """The journey with every text edited once. A refused word is no reason to throw the edit
    away (``fix_sentences`` comes next); another number of stops or a new year is. When no
    answer is usable, the draft itself comes back. An error of the call is raised."""
    prompt = ask = build_prompt(itinerary, title, creator, kind, None, near_me=near_me)
    for attempt in range(attempts):
        try:
            new, _note = merge(itinerary, _json_of(await generate(ask)))
            strip_itinerary_markdown(new)
            if added := new_years(itinerary, "", new, ""):
                raise RewriteError(f"new fact: the year {added[0]} is not in the old text; leave it out")
        except (RewriteError, ValueError) as exc:
            logger.info("journey_edit_retry", attempt=attempt + 1, error=str(exc)[:200])
            ask = retry_prompt(prompt, exc)
            continue
        for path in _text_paths(itinerary):  # merge() drops the phrases that the composer picked
            if (key := _HIGHLIGHTS.get(path[-1])) and key in _holder(itinerary, path):
                _holder(new, path)[key] = _holder(itinerary, path)[key]
        return new
    return itinerary


async def clean_text(
    itinerary: dict, *, title: str, creator: str, kind: str, generate: Generate, near_me: bool = False,
) -> tuple[dict, list[str]]:
    """(the journey edited and fixed, why any sentence is still bad)."""
    ask = {"title": title, "creator": creator, "kind": kind, "generate": generate, "near_me": near_me}
    edited = drop_real(await edit_text(itinerary, **ask), title)
    logger.info("journey_edited", used=edited is not itinerary, sentences_left=len(bad_sentences(edited, title)))
    try:
        out, left = await fix_sentences(edited, **ask)
    except Exception as exc:  # noqa: BLE001 - the edit is still better than the draft
        if edited is itinerary:
            raise
        logger.warning("sentence_fix_failed", error=str(exc)[:200])
        out, left = edited, [reasons[0] for *_, reasons in bad_sentences(edited, title)]
    restore_itinerary_possessives(out, known_names(title, creator, []))
    restore_itinerary_place_case(out, None)
    _finish(itinerary, out, title, creator)
    return out, left


def _finish(old: dict, new: dict, title: str, creator: str) -> None:
    """Pick the bold phrases of every changed text again, from the draft's own picks."""
    changed = {tuple(path) for path, text in changed_texts(old, new) if text}
    for path in changed:
        if (key := _HIGHLIGHTS.get(path[-1])) and key in _holder(old, path):
            _holder(new, path)[key] = _holder(old, path)[key]
    _pick_highlights_again(new, changed, known_names(title, creator, []))


def prepare(itinerary: dict, title: str = "") -> dict:
    """What code can clean without a model, before the check."""
    clear_vague_sources(itinerary)
    return drop_real(itinerary, title)


def changed_texts(old: dict, new: dict) -> list[list]:
    """[path, new text] of every text that changed, None for one that is gone: what a cache keeps."""
    before, after = dict(_editable_texts(old)), dict(_editable_texts(new))
    return [[list(path), after.get(path)] for path in _text_paths(new) if before.get(path) != after.get(path)]


def replay(itinerary: dict, saved: Any, title: str, creator: str) -> Optional[dict]:
    """The journey with the saved texts in place, or None when they no longer pass."""
    out = copy.deepcopy(itinerary)
    try:
        for path, text in saved:
            optional = path[-1] in ("book_hook", "notes")
            if not _editable(tuple(path)) or not (isinstance(text, str) or (text is None and optional)):
                return None
            _set(out, tuple(path), text)
    except (TypeError, ValueError, KeyError, IndexError):
        return None
    if not saved or bad_sentences(out, title):
        return None
    _finish(itinerary, out, title, creator)
    return out
