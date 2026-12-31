"""The living agent with places and memory: it lives, records and recalls as the study does, and keeps it all across restarts."""
import sys

import pytest
import torch

from aware_mind import language, learn, life
from aware_mind.core import Core
from aware_mind.memory import Reader, save_reader
from aware_mind.semantic import NO_SWAP, ClaimReader, Claims, good
from aware_mind.semantic import load_reader as load_fact_reader
from aware_mind.semantic import save_reader as save_fact_reader
from aware_mind.memory import load_reader
from aware_mind.together import BLANK, FACTS, PLACE, Memory, Recall
from aware_mind.world import ACTIONS, Places


@pytest.fixture
def files(tmp_path):
    torch.manual_seed(0)
    core, place, facts = Core(32, 32), Reader(state=32), ClaimReader(state=32)
    with torch.no_grad():  # untrained readers start every visit blank; give them something to say
        for layer in (place.net[-1], facts.out[-1]): layer.weight.normal_(); layer.bias.normal_()
    learn.save(tmp_path / "core.pt", core, dict(steps=5, seed=0))
    save_reader(tmp_path / "place.pt", place, dict(seed=0)); save_fact_reader(tmp_path / "facts.pt", facts, dict(seed=0))
    save_fact_reader(tmp_path / "facts_odd.pt", facts, dict(seed=0, odd_one_in=8, half_life=8))  # as stage 3g saves it
    return tmp_path / "core.pt", (tmp_path / "place.pt", tmp_path / "facts.pt")


def retrained(readers): return readers[0], readers[1].with_name("facts_odd.pt")


def same(a, b): return all(torch.equal(a[k], b[k]) for k in a)


@pytest.mark.parametrize("new", [False, True], ids=["earlier reader", "reader trained on odd places"])
def test_it_lives_and_remembers_as_the_study_does(tmp_path, files, new):
    core, readers = files
    if new: readers = retrained(readers)
    chooser = dict(half_life=8, by_agreement=True) if new else {}  # the study's, built here rather than taken from the app
    recall = Recall(load_reader(readers[0])[0], load_fact_reader(readers[1])[0], **chooser)
    m = life.Mind(tmp_path / "m", core, seed=3, readers=readers)
    study, routes = Memory(4), []
    for visit in range(1, 41):
        at = m.visits.here
        place, region, traits = torch.tensor([at["place"]]), torch.tensor([at["region"]]), m.visits.places[at["place"]]["traits"][None]
        h, route, _ = recall.start(study, place, region, traits)  # what the study's chooser makes of the study's memory
        assert torch.equal(h, m.h) and int(route) == at["route"]
        ruled = int(good(m.visits.rule, region, traits))
        assert int(m.world.good[0]) == at["good"] == (5 - ruled if m.visits.places[at["place"]].get("odd") else ruled)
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


def test_about_one_place_in_eight_breaks_its_rule_and_stays_so(tmp_path, files):
    core, readers = files
    m = life.Mind(tmp_path / "m", core, seed=1, readers=retrained(readers))
    seen = {}
    for _ in range(600):  # arrivals only: a place's good berry is fixed when it is made
        v, here = m.visits, m.visits.here
        ruled = int(good(v.rule, torch.tensor([here["region"]]), v.places[here["place"]]["traits"][None]))
        assert here["good"] == (5 - ruled if v.places[here["place"]]["odd"] else ruled) == seen.setdefault(here["place"], here["good"])
        m.new_life()
    odd = [p["odd"] for p in m.visits.places]
    assert len(odd) > 200 and .07 < sum(odd) / len(odd) < .19


def test_a_saved_individual_stays_as_it_was_born(tmp_path, files):
    core, readers = files
    for name, given, expect in (("before", readers, (2, False, 0)), ("after", retrained(readers), (8, True, 8))):
        a = life.Mind(tmp_path / name, core, seed=2, readers=given)
        for _ in range(30): a.new_life()
        odd, rng = [p.get("odd") for p in a.visits.places], a.visits.rng.get_state()
        a.close()
        b = life.Mind(tmp_path / name)
        assert (b.visits.recall.half_life, b.visits.recall.by_agreement, b.visits.odd_one_in) == expect
        assert [p.get("odd") for p in b.visits.places] == odd and torch.equal(b.visits.rng.get_state(), rng)
        assert all(x is None for x in odd) if name == "before" else any(odd)


def test_what_the_screen_calls_unlike_its_region_is_what_the_chooser_tests(tmp_path, files):
    core, readers = files
    m = life.Mind(tmp_path / "m", core, seed=1, readers=retrained(readers))
    v = m.visits
    v.places, v.memory = [dict(region=0, traits=torch.tensor([0, 0, 0]), odd=False) for _ in range(3)], Memory(4)
    for place, fed in ((0, 1.), (1, 1.), (2, -1.)):  # three like places, each eating berry A once; the third is harmed
        where = dict(place=torch.tensor([place]), region=torch.tensor([0]), visit=torch.tensor([place]), traits=torch.tensor([[0, 0, 0]]))
        v.memory.add(where, dict(ate=torch.tensor([[2]]), r=torch.tensor([[fed]])), place + 1)
    assert [v.standing(p) for p in range(3)] == [None, True, False]  # the first had nothing to be compared with
    for place in range(3):
        own = v.memory.store.recent(torch.tensor([place]), v.recall.place_reader.k)
        assert bool(v.recall.agreed(v.memory, torch.tensor([place]), torch.tensor([0]), torch.tensor([[0, 0, 0]]), own)) == (v.standing(place) is True)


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
    for name, given in (("m", readers), ("n", retrained(readers))):
        win = gui.Window(life.Mind(tmp_path / name, core, seed=3, readers=given), tmp_path / "none", tmp_path / "none", tmp_path / "none")
        for _ in range(1300): win.mind.tick()
        for i in range(win.pages.count()): win.menu.setCurrentRow(i); win.refresh()
        assert win.pages.count() == win.menu.count() == 8
        win.close(); app.processEvents()
