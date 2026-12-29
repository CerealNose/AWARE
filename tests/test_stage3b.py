import torch

from aware_mind import learn, semantic, stage3b
from aware_mind.core import Core
from aware_mind.world import Places


def lived(ate, r): return dict(ate=torch.tensor(ate), r=torch.tensor(r, dtype=torch.float32))


def where(region, place, visit, traits): return dict(region=torch.tensor(region), place=torch.tensor(place), visit=torch.tensor(visit), traits=torch.tensor(traits))


def tasted_both(p):
    """One visit to each place: a fed meal of the good berry, then a harmed meal of the other."""
    return dict(ate=torch.stack([p["good"], 5 - p["good"]], 1), r=torch.tensor([[1., -.5]] * len(p["good"])))


def test_claims_count_meals_by_trait_value():
    s = semantic.Claims()
    s.add(where([0, 0], [4, 5], [0, 1], [[1, 0, 1], [1, 1, 0]]), lived([[2, 0, 3], [0, 2, 0]], [[1, 0, -.5], [0, -.5, 0]]))
    c = s.counts(2)
    assert c[0, 0, 1].tolist() == [1, 1, 0, 1]  # both places have trait 0 = 1: A fed once and harmed once, B harmed once
    assert c[0, 1, 0].tolist() == [1, 0, 0, 1] and c[0, 1, 1].tolist() == [0, 1, 0, 0]
    assert not c[0, 0, 0].any() and not c[1].any()


def test_older_meals_count_less():
    s = semantic.Claims()
    s.add(where([0, 0], [0, 1], [0, 8], [[0, 0, 0], [0, 0, 0]]), lived([[2], [3]], [[1], [1]]))
    assert s.counts(1)[0, 0, 0].tolist() == [1, 0, 1, 0]
    assert s.counts(1, half_life=8)[0, 0, 0].tolist() == [.5, 0, 1, 0]
    assert s.before(8).counts(1, half_life=8)[0, 0, 0].tolist() == [1, 0, 0, 0]  # as the store stood before the second visit


def test_balanced_places_make_a_wrong_trait_right_half_the_time():
    g = torch.Generator().manual_seed(1)
    rule = semantic.rules(6, g)
    p = semantic.places(rule, 16, g, balanced=True)
    codes = (p["traits"] << torch.arange(3)).sum(1).reshape(6, 16)
    assert all(torch.bincount(row, minlength=8).tolist() == [2] * 8 for row in codes)
    for region in range(6):
        here = p["region"] == region
        wrong = (rule["trait"][region].item() + 1) % 3
        for first in (2, 3):
            said = torch.where(p["traits"][here, wrong] == 0, first, 5 - first)
            assert float((said == p["good"][here]).float().mean()) == .5


def test_counts_alone_name_the_good_berry_at_new_places():
    g = torch.Generator().manual_seed(2)
    rule = semantic.rules(20, g)
    old, new = semantic.places(rule, 16, g), semantic.places(rule, 16, g, balanced=True)
    s = semantic.Claims(); s.add(old, tasted_both(old))
    x = semantic.evidence(s.counts(20, 8), new["region"], new["traits"])
    assert x.shape == (320, 3, 8)
    assert torch.equal(semantic.rule_of_thumb(x), new["good"])
    assert (semantic.rule_of_thumb(semantic.evidence(semantic.Claims().counts(20), new["region"], new["traits"])) == 0).all()


def test_shuffled_claims_move_traits_between_places_of_one_region(tmp_path):
    g = torch.Generator().manual_seed(3)
    rule = semantic.rules(3, g)
    old = semantic.places(rule, 8, g, balanced=True)
    s = semantic.Claims(); s.add(old, tasted_both(old))
    t = s.shuffled(5)
    for k in ("region", "place", "visit", "berry", "outcome"): assert torch.equal(t.rows[k], s.rows[k])
    traits = lambda c: (c.rows["t0"] + 2 * c.rows["t1"] + 4 * c.rows["t2"])[::2]
    for region in range(3):
        here = s.rows["region"][::2] == region
        a, b = traits(s)[here], traits(t)[here]
        assert sorted(a.tolist()) == sorted(b.tolist()) and (a != b).all()  # all eight differ here, so none keeps its own
    t.save(tmp_path / "c.pt")
    u = semantic.Claims.load(tmp_path / "c.pt")
    assert all(torch.equal(u.rows[k], t.rows[k]) for k in semantic.FIELDS)


def test_reader_cannot_favour_a_trait_by_position():
    torch.manual_seed(1)
    r = semantic.ClaimReader()
    with torch.no_grad():
        for p in r.parameters(): p.add_(torch.randn_like(p) * .1)
    x = torch.rand(5, 3, 8)
    order = torch.tensor([2, 0, 1])
    assert torch.allclose(r(x), r(x[:, order]), atol=1e-6) and torch.allclose(r.leaned(x)[:, order], r.leaned(x[:, order]), atol=1e-6)


def test_empty_claims_leave_the_agent_as_it_was():
    torch.manual_seed(0)
    core = Core().eval()
    reader = semantic.ClaimReader()
    with torch.no_grad():
        for p in reader.out[-1].parameters(): p.add_(1.)  # a reader that does something when there are claims
        x = torch.zeros(4, 3, 8)
        assert not reader(x).any()
        x[1, 0, 0] = 1
        assert reader(x)[0, 1].any() and not reader(x)[0, 0].any()
    a = learn.live(core, Places(4, semantic.NO_SWAP, seed=1), rng=torch.Generator().manual_seed(2))
    b = learn.live(core, Places(4, semantic.NO_SWAP, seed=1), rng=torch.Generator().manual_seed(2), h=reader(torch.zeros(4, 3, 8)).detach())
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_the_good_berry_stays_for_a_whole_visit():
    w = Places(32, semantic.NO_SWAP, seed=4)
    start, stay = w.good.clone(), torch.full((32,), 4)
    for _ in range(semantic.NO_SWAP.life): w.step(stay)
    assert torch.equal(w.good, start)


def test_reader_learns_and_the_core_does_not(tmp_path):
    torch.manual_seed(0)
    core, reader = Core(), semantic.ClaimReader()
    before = {k: v.clone() for k, v in core.state_dict().items()}
    was = {k: v.clone() for k, v in reader.state_dict().items()}
    c = dict(visited=16, new=16, half_life=8, early_steps=50)
    stage3b.train_reader(core, reader, 1, c, updates=1, worlds=16)
    assert all(torch.equal(v, before[k]) for k, v in core.state_dict().items())
    assert any(not torch.equal(v, was[k]) for k, v in reader.state_dict().items())
    semantic.save_reader(tmp_path / "r.pt", reader, {})
    q, _ = semantic.load_reader(tmp_path / "r.pt")
    x = torch.rand(3, 3, 8)
    assert torch.equal(reader(x), q(x))


def test_scored_regions_follow_the_design():
    c = dict(test_seed=990_000, regions=4, visited=16, new=16, after_change=[4, 8, 16])
    base, rule, old, new, later = stage3b.regions_for(11, c)
    assert base == 990_110 and len(old["good"]) == len(new["good"]) == len(later["good"]) == 64
    assert later["visit"].min() == 16 and later["visit"].max() == 31 and not set(later["place"].tolist()) & set(old["place"].tolist())
    assert torch.equal(later["good"], 5 - semantic.good(rule, later["region"], later["traits"]))
