"""The living agent with places and memory: it lives, records and recalls as the study does, and keeps it all across restarts."""
import sys

import pytest
import torch

from aware_mind import language, learn, life
from aware_mind.core import Core
from aware_mind.memory import Reader, save_reader
from aware_mind.semantic import NO_SWAP, ClaimReader
from aware_mind.semantic import save_reader as save_fact_reader
from aware_mind.together import BLANK, FACTS, PLACE, Memory
from aware_mind.world import ACTIONS, Places


@pytest.fixture
def files(tmp_path):
    torch.manual_seed(0)
    core, place, facts = Core(32, 32), Reader(state=32), ClaimReader(state=32)
    with torch.no_grad():  # untrained readers start every visit blank; give them something to say
        for layer in (place.net[-1], facts.out[-1]): layer.weight.normal_(); layer.bias.normal_()
    learn.save(tmp_path / "core.pt", core, dict(steps=5, seed=0))
    save_reader(tmp_path / "place.pt", place, dict(seed=0)); save_fact_reader(tmp_path / "facts.pt", facts, dict(seed=0))
    return tmp_path / "core.pt", (tmp_path / "place.pt", tmp_path / "facts.pt")


def same(a, b): return all(torch.equal(a[k], b[k]) for k in a)


def test_it_lives_and_remembers_as_the_study_does(tmp_path, files):
    core, readers = files
    m = life.Mind(tmp_path / "m", core, seed=3, readers=readers)
    study, routes = Memory(4), []
    for visit in range(1, 41):
        at = m.visits.here
        place, region, traits = torch.tensor([at["place"]]), torch.tensor([at["region"]]), m.visits.places[at["place"]]["traits"][None]
        h, route, _ = m.visits.recall.start(study, place, region, traits)  # what the study's chooser makes of the study's memory
        assert torch.equal(h, m.h) and int(route) == at["route"]
        routes.append(int(route))
        world = Places(1, NO_SWAP)
        world.restore({k: v.clone() if torch.is_tensor(v) else v for k, v in m.world.state().items()})
        world.reset = world.observe  # the valley as the agent found it; the study's loop must not draw another
        rng = torch.Generator(); rng.set_state(m.rng.get_state())
        with torch.no_grad(): lived = learn.live(m.core, world, rng=rng, h=m.h)
        steps = [m.tick() for _ in range(200)]
        assert lived["a"][0].tolist() == [ACTIONS.index(x["action"]) for x in steps]
        assert lived["r"][0].tolist() == pytest.approx([x["energy"] for x in steps])
        study.add(dict(place=place, region=region, visit=torch.tensor([at["visit"]]), traits=traits), lived, visit)
    assert same(study.store.rows, m.visits.memory.store.rows) and same(study.claims.rows, m.visits.memory.claims.rows)
    assert set(routes) == {BLANK, PLACE, FACTS} and routes[0] == BLANK
    made = m.visits_made(100)
    assert len(made) == sum(1 for v in range(1, 41) if (study.store.rows["life"] == v).any()) and m.first_meals_by_start()


def test_memory_survives_closing_and_reopening(tmp_path, files):
    core, readers = files
    a = life.Mind(tmp_path / "a", core, seed=4, readers=readers)
    for _ in range(1030): a.tick()
    kept, places = len(a.visits.memory.store), len(a.visits.places)
    a.close()
    b = life.Mind(tmp_path / "a")
    assert b.visits and len(b.visits.memory.store) == kept > 0 and len(b.visits.places) == places
    after = [b.tick()["action"] for _ in range(400)]
    c = life.Mind(tmp_path / "c", core, seed=4, readers=readers)
    straight = [c.tick()["action"] for _ in range(1430)][1030:]
    assert after == straight and same(b.visits.memory.store.rows, c.visits.memory.store.rows) and same(b.visits.memory.claims.rows, c.visits.memory.claims.rows)


def test_the_off_switch_starts_every_visit_blank_and_still_keeps_meals(tmp_path, files):
    core, readers = files
    m = life.Mind(tmp_path / "m", core, seed=5, readers=readers)
    for _ in range(1200): m.tick()
    m.use_memory(False)
    kept = len(m.visits.memory.store)
    for _ in range(6):  # 1200 steps were exactly six visits, so each block here begins and ends on an arrival
        for _ in range(200): m.tick()
        assert m.visits.here["route"] == BLANK and torch.equal(m.h, m.core.start(1))
    assert len(m.visits.memory.store) > kept
    m.close()
    assert life.Mind(tmp_path / "m").visits.on is False


def test_a_crash_forgets_visits_newer_than_the_saved_state(tmp_path, files):
    core, readers = files
    a = life.Mind(tmp_path / "a", core, seed=6, readers=readers)
    for _ in range(450): a.tick()
    a.save()
    for _ in range(400): a.tick()
    a.db.commit(); a.db.close()
    b = life.Mind(tmp_path / "a")
    assert b.steps == 450 and all(row[0] < b.lives for row in b.visits_made(100))


def test_a_saved_valley_agent_stays_one(tmp_path, files):
    core, readers = files
    a = life.Mind(tmp_path / "old", core); a.tick(); a.close()
    b = life.Mind(tmp_path / "old", core, readers=readers)
    assert b.visits is None and b.steps == 1


def test_readers_from_another_network_are_refused(tmp_path, files):
    core, readers = files
    other = tmp_path / "other.pt"
    learn.save(other, Core(32, 32), dict(steps=5, seed=1))
    with pytest.raises(ValueError, match="not trained on this network"): life.Mind(tmp_path / "m", other, readers=readers)


def test_it_does_not_deny_remembering_once_it_can(tmp_path, files):
    core, readers = files
    old = life.Mind(tmp_path / "old", core)
    new = life.Mind(tmp_path / "new", core, readers=readers)
    text = lambda m, topic: " ".join(f.text for f in language.facts(m, topic))
    assert "recall past lives" in text(old, "limits") and "recall past lives" not in text(new, "limits") and "I keep what I ate" in text(new, "limits")
    assert "only in my current state" in text(old, "learning") and "only in my current state" not in text(new, "learning")
    old.tick(); new.tick()
    assert "without warning" in text(old, "expectation") and "without warning" not in text(new, "expectation") and "while I am at one place" in text(new, "expectation")
    assert "place 1 in region" in text(new, "state") and "place 1 in region" not in text(old, "state")
    new.use_memory(False)
    assert "switched off" in text(new, "limits")


def test_the_laboratory_opens_on_every_page(tmp_path, files, monkeypatch):
    """No other test builds the window, and a slip in its code once got past them."""
    W = pytest.importorskip("PySide6.QtWidgets"); pytest.importorskip("pyqtgraph")
    if sys.platform != "win32": monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from aware_mind import gui
    app = W.QApplication.instance() or W.QApplication([])
    core, readers = files
    win = gui.Window(life.Mind(tmp_path / "m", core, seed=3, readers=readers), tmp_path / "none", tmp_path / "none", tmp_path / "none")
    for _ in range(5): win.mind.tick()
    for i in range(win.pages.count()): win.menu.setCurrentRow(i); win.refresh()
    assert win.pages.count() == win.menu.count() == 8
    win.close(); app.processEvents()
