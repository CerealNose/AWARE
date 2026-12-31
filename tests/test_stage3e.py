"""Stage 3e: the streams of visits, what is stored from them, and the counting rule on them."""
import torch

from aware_mind.core import Core
from aware_mind.forget import counting_right, first_meals, lived_store, new_places, noisy, one_rate_verdict, rule_at, stream, visited
from aware_mind.semantic import Claims


def test_changes_come_every_period_from_each_regions_own_phase():
    s = stream(50, 24, 6, torch.Generator().manual_seed(1))
    first = torch.stack([rule_at(s, v)["first"] for v in range(25)])
    assert torch.equal(first[0], s["first"])
    changed = first[1:] != first[:-1]
    assert (changed.sum(0) == 4).all()  # 24 visits, one change every 6
    assert torch.equal(changed.int().argmax(0), 5 - s["phase"])
    never = stream(50, 24, 0, torch.Generator().manual_seed(1))
    assert torch.equal(rule_at(never, 23)["first"], never["first"])


def test_only_the_first_meals_are_kept():
    ate = torch.tensor([[0, 2, 0, 3, 3, 2], [0, 0, 0, 0, 2, 0]])
    assert first_meals(ate, 3).tolist() == [[0, 2, 0, 3, 3, 0], [0, 0, 0, 0, 2, 0]]


def test_a_lived_store_holds_at_most_the_first_meals_of_each_visit():
    torch.manual_seed(0)
    s = stream(4, 3, 0, torch.Generator().manual_seed(2))
    store, short = lived_store(Core(192, 192, True).eval(), s, 3, noisy(.75, 60), 5, "cpu")
    per_visit = torch.bincount(store.rows["place"], minlength=12)
    assert per_visit.max() <= 3 and short == int((per_visit < 3).sum())


def told(s, berry_of_good):
    """A store with one meal of the right kind at every visit, so the counts can be checked by hand."""
    where = visited(s)
    store = Claims()
    fed = torch.ones(len(where["region"]), 1)
    store.add(where, dict(ate=where["good"][:, None] if berry_of_good else 5 - where["good"][:, None], r=fed if berry_of_good else -.5 * fed))
    return store


def test_the_counting_rule_learns_a_steady_rule_and_old_meals_mislead_after_a_change():
    rng = torch.Generator().manual_seed(3)
    s = stream(64, 48, 0, rng)
    region, traits = new_places(s, 16, rng)
    assert counting_right(told(s, True), s, 48, None, region, traits) > .99
    assert counting_right(told(s, True), s, 0, None, region, traits) == .5  # nothing is known yet
    c = stream(64, 48, 6, rng)
    region, traits = new_places(c, 16, rng)
    short, long = (sum(counting_right(told(c, True), c, k, h, region, traits) for k in range(4, 49, 4)) / 12 for h in (1, None))
    assert short > long


def test_one_rate_is_enough_only_if_it_is_near_every_best():
    acc = {"fast": {"calm": .70, "busy": .80}, "slow": {"calm": .90, "busy": .50}, "middle": {"calm": .84, "busy": .74}}
    v = one_rate_verdict(acc, .08)
    assert v["half_life"] == "middle" and abs(v["shortfall"] - .06) < 1e-9 and v["enough"]
    assert not one_rate_verdict(acc, .05)["enough"]
