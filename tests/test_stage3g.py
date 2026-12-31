import torch

from aware_mind import semantic, stage3g
from aware_mind.core import Core

C = dict(visited=16, new=16, odd_one_in=8, half_life=8, early_steps=50)


def test_one_visited_place_in_eight_breaks_its_rule_and_no_new_place_does():
    rule, old, new = stage3g.lesson(6, C, torch.Generator().manual_seed(1))
    follows = semantic.good(rule, old["region"], old["traits"])
    assert old["odd"].reshape(6, 16).sum(1).tolist() == [2] * 6
    assert torch.equal(old["good"][old["odd"]], 5 - follows[old["odd"]]) and torch.equal(old["good"][~old["odd"]], follows[~old["odd"]])
    assert torch.equal(new["good"], semantic.good(rule, new["region"], new["traits"]))


def test_without_odd_places_the_regions_are_the_same():
    a, b = (stage3g.lesson(5, {**C, "odd_one_in": every}, torch.Generator().manual_seed(2)) for every in (8, 0))
    assert torch.equal(a[0]["trait"], b[0]["trait"]) and torch.equal(a[1]["traits"], b[1]["traits"]) and torch.equal(a[2]["good"], b[2]["good"])
    assert not b[1]["odd"].any() and torch.equal(b[1]["good"], semantic.good(b[0], b[1]["region"], b[1]["traits"]))


def test_reader_learns_and_the_core_does_not():
    torch.manual_seed(0)
    core, reader = Core(), semantic.ClaimReader()
    before = {k: v.clone() for k, v in core.state_dict().items()}
    was = {k: v.clone() for k, v in reader.state_dict().items()}
    _, hist = stage3g.train_reader(core, reader, 1, C, updates=1, worlds=16)
    assert len(hist) == 1
    assert all(torch.equal(v, before[k]) for k, v in core.state_dict().items())
    assert any(not torch.equal(v, was[k]) for k, v in reader.state_dict().items())


def test_the_mark_needs_both_cases():
    c = dict(half_life=8, criteria=dict(first_meal_right=.8))
    result = lambda odd, no_odd: dict(retrained=dict(odd_hl8=dict(first_meal_right=odd), no_odd_hl8=dict(first_meal_right=no_odd)))
    assert stage3g.met(result(.81, .85), c) and not stage3g.met(result(.79, .85), c) and not stage3g.met(result(.85, .79), c)
