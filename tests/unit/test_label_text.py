"""A title and an author are cleaned once, when the request is read (ADR #60)."""

import sys
import unicodedata

import pytest
from pydantic import ValidationError

from api.models import DiscoverRequest, LocalAtmosphereRequest
from common.author_key import author_key
from common.label_text import clean_author, clean_title
from common.title_key import title_key
from core.prompts import build_discovery_prompt
from models.work import WorkRef

HERE = {"lat": 40.7, "lng": -74.0, "label": "New York"}

TITLES = [
    "Dune", "1984", "It", "Oh, the Places You'll Go!", "Rebecca: A Novel", "C++", "C# in Depth", "M*A*S*H",
    "...And Ladies of the Club", "S.", "$#*! My Dad Says", "Les Misérables", "Zoë's Tale", "Ἰλιάς", "Мёртвые души",
    "Đất rừng phương Nam", "Truyện Kiều", "源氏物語", "ノルウェイの森", "गोदान", "สี่แผ่นดิน", "ألف ليلة وليلة", "مِصْر",
    "می\u200cخواهم زنده بمانم", "ශ්\u200dරී", "שִׁיר הַשִּׁירִים", "I ♥ New York", "🐳 Emoji Dick", "Se7en", "8½", "WALL·E",
    "Cafe\u0301 Society", "Who's Afraid of Virginia Woolf?", "“Surely You’re Joking, Mr. Feynman!”", "Fahrenheit 451°",
]
AUTHORS = [
    "Frank Herbert", "J.R.R. Tolkien", "Gabriel García Márquez", "Ngũgĩ wa Thiong'o", "Daphne du Maurier", "Bo Yin Ra",
    "村上春樹", "Фёдор Достоевский", "Ke$ha", "Ernst & Young", "O. Henry", "Ta-Nehisi Coates", "محمود دولت‌آبادی", "bell hooks",
]


@pytest.mark.parametrize("title", TITLES)
def test_a_real_title_is_unchanged(title):
    assert clean_title(title) == title


@pytest.mark.parametrize("name", AUTHORS)
def test_a_real_name_is_unchanged(name):
    assert clean_author(name) == name


@pytest.mark.parametrize("typed,clean", [
    ("  Dune \t\n Messiah ", "Dune Messiah"),
    ("Dune\u00a0Messiah", "Dune Messiah"),
    ("Du\u200bne\u202e\ufeff", "Dune"),
    ("Dune" + "".join(chr(0xE0000 + ord(c)) for c in "some words"), "Dune"),
    ("Dune" + "".join(chr(0xE0100 + b) for b in b"some words"), "Dune"),
    ("Du\ufe0fne\u034f\u3164\u115f\u2800\U000e0fff", "Dune"),
    ("Dun\u0363\u0364\u0365e", "Dune"),
    ("Dune" + "\u0301\u0300" * 40, "Dune" + "\u0301\u0300" * 2),
    ("Dune .-. -.. --- .", "Dune."),
    ("Dune {name}", "Dune name"),
    ("D\u200du\u200cne", "Dune"),
    ("\u200b{}", ""),
])
def test_what_is_removed(typed, clean):
    assert clean_title(typed) == clean
    assert clean_title(clean) == clean


def test_an_author_loses_symbols_its_key_ignores():
    assert clean_author("Frank Herbert \U0001f175\U0001f176 ★") == "Frank Herbert"
    assert clean_title("Dune ★") == "Dune ★"  # the title's key keeps the symbol
    assert title_key("Dune ★") != title_key("Dune")


@pytest.mark.parametrize("key,clean,base", [(title_key, clean_title, "Dune"), (author_key, clean_author, "Herbert")])
def test_the_key_and_the_cleaner_agree_on_every_character(key, clean, base):
    """Every character of Unicode that is not a letter or a digit, twenty in a row after a name."""
    left = {}
    for code in range(sys.maxunicode + 1):
        ch = chr(code)
        category = unicodedata.category(ch)
        if category[0] in "LN" or category in ("Cn", "Co", "Cs"):
            continue
        typed = base + ch * 20
        text = clean(typed)
        if key(typed) != key(base) or text == base:
            continue
        rest = text[len(base):].strip()
        if not (len(rest) <= 4 and all(unicodedata.category(c)[0] == "M" for c in rest)) and len(rest) > 1:
            left[hex(code)] = rest
    assert left == {}


@pytest.mark.parametrize("ch", ["\ue000", "\U000f0000", "\u0378", "\ufdd0", "\ud800"])
def test_private_and_unassigned_characters_go(ch):
    assert clean_title(f"Du{ch}ne") == "Dune"


def _prompt(request) -> str:
    return build_discovery_prompt(request.book_title, request.author, None, None)


@pytest.mark.parametrize("extra", [
    "".join(chr(0xE0000 + ord(c)) for c in "some words"), "\u200b\u200c\u200d\u2060", "\ufe0f\ufe0e", "\n", "{}",
])
def test_two_spellings_of_one_title_read_the_same(extra):
    plain = DiscoverRequest(book_title="Dune", author="Frank Herbert")
    typed = DiscoverRequest(book_title=f"Dune{extra}", author=f"Frank{extra} Herbert")
    assert title_key(typed.book_title) == title_key(plain.book_title)
    assert _prompt(typed) == _prompt(plain)
    assert typed.work_ref == plain.work_ref


def test_every_request_that_names_a_work_is_cleaned():
    hidden = "\U000e0061\u200b"
    near = LocalAtmosphereRequest(book_title=f"Dune{hidden}", author=f"Frank Herbert{hidden}", user_location=HERE)
    assert (near.book_title, near.author) == ("Dune", "Frank Herbert")
    film = WorkRef(kind="film", title=f"Dune{hidden}", creator=f"Denis {{x}}Villeneuve{hidden}", year=2021)
    assert (film.title, film.creator) == ("Dune", "Denis xVilleneuve")
    mirrored = DiscoverRequest(work={"kind": "film", "title": f"Dune{hidden}", "creator": "Denis Villeneuve"})
    assert (mirrored.book_title, mirrored.work.title) == ("Dune", "Dune")


@pytest.mark.parametrize("empty", ["\u200b", "{}", "\U000e0041\U000e0042", " \n "])
def test_a_title_with_nothing_to_read_is_refused(empty):
    with pytest.raises(ValidationError, match="book_title must not be empty"):
        DiscoverRequest(book_title=empty, author="Frank Herbert")
    with pytest.raises(ValidationError, match="author must not be empty"):
        DiscoverRequest(book_title="Dune", author=empty)
    with pytest.raises(ValidationError):
        WorkRef(title=empty, creator="Frank Herbert")
