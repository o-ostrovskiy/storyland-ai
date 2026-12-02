"""storyland-ai-private#34, second occurrence of the test-side idiom: a
``pytest.raises(Exception)`` passes on ANY failure, so a mis-wired fake that
raises before the code under test is reached goes green with the guard never
run. This guard fails on a new one.

Allowed: a ``match=`` on the same call, or ``as <name>`` (the test then
inspects the exception it caught, e.g. test_composer_truncation's
``find_composer_truncation(info.value)``). Everything else names the specific
exception type.
"""
import re
from pathlib import Path

TESTS = Path(__file__).resolve().parents[1]
ANY = re.compile(r"pytest\.raises\(\s*\(?\s*(Exception|BaseException)\b")


def offenders(root: Path = TESTS) -> list[str]:
    found = []
    for path in sorted(root.rglob("*.py")):
        if path.resolve() == Path(__file__).resolve():
            continue  # this file spells the idiom in its own fixtures
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            code = line.split("#", 1)[0]
            if ANY.search(code) and "match=" not in code and not re.search(r"\)\s+as\s+\w+", code):
                found.append(f"{path.relative_to(root)}:{n}: {line.strip()}")
    return found


def test_no_test_asserts_merely_that_an_exception_was_raised():
    assert offenders() == [], "narrow to the exception type and add match=:\n" + "\n".join(offenders())


def test_the_guard_catches_the_idiom(tmp_path):
    (tmp_path / "test_x.py").write_text(
        "with pytest.raises(Exception):\n"
        "with pytest.raises((Exception, ValueError)):\n"
        "with pytest.raises(BaseException):\n"
        "with pytest.raises(Exception, match='boom'):\n"
        "with pytest.raises(BaseException) as info:\n"
        "with pytest.raises(ValueError):\n"
        "# pytest.raises(Exception) in a comment\n"
    )
    assert [o.split(":")[1] for o in offenders(tmp_path)] == ["1", "2", "3"]
