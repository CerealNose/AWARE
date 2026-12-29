import torch

from aware_mind import learn, memory, stage3
from aware_mind.core import Core
from aware_mind.world import TRAIN, Places, Valley


def lived(ate, r): return dict(ate=torch.tensor(ate), r=torch.tensor(r, dtype=torch.float32))


def test_store_keeps_order_and_places_apart():
    s = memory.Store()
    s.add(torch.tensor([7, 3]), lived([[2, 0, 3], [0, 3, 0]], [[1, 0, -.5], [0, 1, 0]]), 1)
    s.add(torch.tensor([7]), lived([[0, 3, 0]], [[0, 1, 0]]), 2)
    m = s.recent(torch.tensor([7, 3, 5]), k=2)
    assert m[0].tolist() == [[0, 1, 0, 1], [0, 1, 1, 0]]  # the harmed meal of visit 1, then the fed one of visit 2
    assert m[1].tolist() == [[0, 0, 0, 0], [0, 1, 1, 0]]  # fewer meals than asked: blank rows first
    assert not m[2].any()
    assert memory.knows(m).tolist() == [3, 3, 0]


def test_shuffled_store_gives_no_place_its_own_meals(tmp_path):
    s = memory.Store()
    places = torch.arange(20)
    s.add(places, lived([[2]] * 20, [[1]] * 20), 1)
    s.rows["step"] = places.clone()  # mark each row with its place
    t = s.shuffled(3)
    assert sorted(t.rows["place"].tolist()) == list(range(20)) and (t.rows["place"] != t.rows["step"]).all()
    s.save(tmp_path / "s.pt")
    u = memory.Store.load(tmp_path / "s.pt")
    assert all(torch.equal(u.rows[k], s.rows[k]) for k in memory.FIELDS)


def test_empty_store_leaves_the_agent_as_it_was():
    torch.manual_seed(0)
    core = Core().eval()
    reader = memory.Reader()
    with torch.no_grad():
        for p in reader.net[-1].parameters(): p.add_(1.)  # a reader that does something when there are meals
        meals = torch.zeros(4, 8, 4)
        assert not reader(meals).any()
        meals[1, -1, 0] = 1
        assert reader(meals)[0, 1].any() and not reader(meals)[0, 0].any()
    a = learn.live(core, Valley(4, seed=1), rng=torch.Generator().manual_seed(2))
    b = learn.live(core, Places(4, seed=1), rng=torch.Generator().manual_seed(2), h=reader(torch.zeros(4, 8, 4)).detach())
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_a_place_keeps_its_good_berry():
    w = Places(32, seed=4)
    stay = torch.full((32,), 4)
    start = w.good.clone()
    for _ in range(TRAIN.life): w.step(stay)
    assert (w.good != start).all()  # one change in every visit
    w.born = w.good.clone(); layout = w.grid.clone(); w.reset()
    assert torch.equal(w.good, w.born) and not torch.equal(w.grid, layout)


def test_reader_learns_and_the_core_does_not():
    torch.manual_seed(0)
    core, reader = Core(), memory.Reader()
    before = {k: v.clone() for k, v in core.state_dict().items()}
    was = {k: v.clone() for k, v in reader.state_dict().items()}
    stage3.train_reader(core, reader, stage3.from_meals(), 1, updates=1, worlds=8)
    assert all(torch.equal(v, before[k]) for k, v in core.state_dict().items())
    assert any(not torch.equal(v, was[k]) for k, v in reader.state_dict().items())


def test_first_meal_figures():
    L = dict(ate=torch.tensor([[0, 2, 3], [3, 0, 0], [0, 0, 0]]), good=torch.tensor([[2, 2, 2], [2, 2, 2], [2, 2, 2]]), r=torch.tensor([[0, 1, -.5], [-.5, 0, 0], [0, 0, 0]]))
    m = stage3.measures(L, 2)
    assert m["first_meal_right"] == .5 and abs(m["ate"] - 2 / 3) < 1e-6 and abs(m["early"] - .5 / 3) < 1e-6 and m["places"] == 3


def test_saved_reader_reads_the_same(tmp_path):
    torch.manual_seed(5)
    r = memory.Reader()
    with torch.no_grad():
        for p in r.parameters(): p.add_(torch.randn_like(p) * .1)
    memory.save_reader(tmp_path / "r.pt", r, {})
    q, _ = memory.load_reader(tmp_path / "r.pt")
    x = torch.rand(3, 8, 4)
    assert torch.equal(r(x), q(x))
