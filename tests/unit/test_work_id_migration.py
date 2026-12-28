"""ADR #54: research saved under the work ids from before the title rule is kept.

The rows below are written by the real discovery with the old title rule
(case and outer spaces only), then read by today's code. Nothing calls Gemini.
"""

import sqlite3

import pytest

import agents.saved_research as saved_research
import services.research_store as research_store
from agents.saved_research import work_id
from models.research import PlaceEntity, SavedFinding
from models.work import WorkRef
from services.research_store import ResearchStore
from tests.unit.test_research_store import ANSWERS, RESEARCHERS, World

TITLES = ["Ulyssès", "Ulysses!", "Ulysses: A Novel"]  # an accent, punctuation, a dropped subtitle


def _old_rule(monkeypatch):
    """Save the way ai#379 and ai#381 did: the title key was only lower case."""
    old = lambda title: (title or "").strip().lower()  # noqa: E731
    monkeypatch.setattr(saved_research, "title_key", old)
    monkeypatch.setattr(research_store, "title_key", old)


def _new_rule(monkeypatch):
    monkeypatch.undo()


def _world(monkeypatch, title, store=None):
    world = World(monkeypatch)
    world.answers["book_context_formatter"] = {**ANSWERS["book_context_formatter"], "identified_title": title}
    if store is not None:
        world.executor._research_store = store
    return world


def _rows(store):
    db = store._db
    return (
        sorted(db.execute("SELECT key, body FROM findings").fetchall()),
        sorted(db.execute("SELECT * FROM places").fetchall()),
    )


@pytest.mark.parametrize("title", TITLES)
async def test_saved_research_is_kept_and_a_second_run_changes_nothing(monkeypatch, tmp_path, title):
    path = str(tmp_path / "research.db")
    book = WorkRef(kind="book", title=title, creator="James Joyce")

    with monkeypatch.context() as old:
        _old_rule(old)
        old_id = saved_research.work_id(book)
        world = _world(old, title, ResearchStore(path))
        assert (await world.discover(title=title))[2] == RESEARCHERS
        world.executor.research_store.close()
    assert old_id != work_id(book), "the title rule did change this id"

    store = ResearchStore(path)  # the step runs at start
    assert {p.work_id for p in await store.places()} == {work_id(book)}
    bodies = [SavedFinding.model_validate_json(row[0]) for row in store._db.execute("SELECT body FROM findings")]
    assert len(bodies) == len(RESEARCHERS) and {f.work_id for f in bodies} == {work_id(book)}
    before = _rows(store)
    assert store.migrate_work_ids() == 0, "a second run moves nothing"
    assert _rows(store) == before

    world = _world(monkeypatch, title, store)
    _, state, asked = await world.discover(title=title)
    assert asked == [], "the saved research is used, so nothing is searched"
    assert set(state.research_source.values()) == {"reused"}
    assert "Sweny's Pharmacy" in {p.name for p in await store.places(work_id(book))}
    assert not [p for p in await store.places() if p.work_id != work_id(book)]

    # The finding moved to its new key: the old key is gone, and a run reads it at once.
    keys = {row[0] for row in store._db.execute("SELECT key FROM findings")}
    assert len(keys) == len(RESEARCHERS)
    assert (await world.discover(title=title))[2] == []
    assert {row[0] for row in store._db.execute("SELECT key FROM findings")} == keys
    store.close()


async def test_old_and_new_rows_of_one_work_merge(monkeypatch, tmp_path):
    """A work searched once under each rule keeps one row per place."""
    path = str(tmp_path / "research.db")
    title = "Ulysses: A Novel"
    with monkeypatch.context() as old:
        _old_rule(old)
        world = _world(old, title, ResearchStore(path))
        await world.discover(title=title)
        world.executor.research_store.close()

    # The new rule's rows for the same work, written as if before the step ran.
    world = _world(monkeypatch, "Ulysses", ResearchStore(None))
    await world.discover(title="Ulysses")
    fresh = await world.executor.research_store.places()
    db = sqlite3.connect(path)
    columns = ", ".join(research_store._PLACE_COLUMNS)
    with db:
        for row in world.executor.research_store._db.execute(f"SELECT {columns} FROM places"):
            db.execute(f"INSERT INTO places ({columns}) VALUES ({', '.join('?' * len(row))})", row)
    db.close()

    store = ResearchStore(path)
    places = await store.places()
    assert sorted((p.agent, p.name) for p in places) == sorted((p.agent, p.name) for p in fresh)
    assert {p.work_id for p in places} == {work_id(WorkRef(kind="book", title=title, creator="James Joyce"))}
    assert store.migrate_work_ids() == 0
    store.close()


def _town(id, finding, country, work="new"):
    return PlaceEntity(
        id=id, finding_key=finding, work_id=work, work_kind="book", work_title="Ulysses", work_creator="James Joyce",
        name="London", kind="city", role="setting", city="London", country=country, agent="city_researcher",
        model="m", found_at="2026-12-20T10:00:00Z",
    )


def _countries(places):
    return sorted(p.country for p in places)


async def test_a_moved_finding_keeps_the_same_named_town_of_another_country():
    """London in Canada is not a repeat of London in England; the United Kingdom is one of England."""
    store = ResearchStore(None)
    new = SavedFinding(key="new", agent="city_researcher", model="m", work_id="new", text="t", found_at="2026-12-20T10:00:00Z")
    await store.save([new], [_town("a", "new", "England")], [])
    await store.save([], [_town("b", "old", "United Kingdom"), _town("c", "old", "Canada")], [])
    await store.rekey("old", new)
    assert _countries(await store.places()) == ["Canada", "England"]
    store.close()


async def test_a_moved_work_keeps_the_same_named_town_of_another_country():
    store = ResearchStore(None)
    new = work_id(WorkRef(kind="book", title="Ulysses", creator="James Joyce"))
    old_rows = [_town("b", "g", "United Kingdom", "old"), _town("c", "g", "Canada", "old")]
    await store.save([], [_town("a", "f", "England", new), *old_rows], [])
    store.migrate_work_ids()
    assert _countries(await store.places(new)) == ["Canada", "England"]
    store.close()


async def test_a_title_the_rule_does_not_change_is_left_alone(monkeypatch, tmp_path):
    path = str(tmp_path / "research.db")
    world = _world(monkeypatch, "Ulysses", ResearchStore(path))
    await world.discover(title="Ulysses")
    before = _rows(world.executor.research_store)
    world.executor.research_store.close()
    store = ResearchStore(path)
    assert store.migrate_work_ids() == 0
    assert _rows(store) == before
    store.close()
