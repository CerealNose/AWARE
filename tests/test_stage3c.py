import copy
import json

import torch

from aware_mind import learn, stage3c
from aware_mind.core import Core
from aware_mind.world import MIRROR

HP = dict(updates=2, worlds=16, lr=3e-4, balance_meals=True)


def small(seed=1):
    torch.manual_seed(seed)
    return Core(32, 32).eval()


def test_the_fixed_strengths_are_the_ones_the_rules_name():
    c = json.loads(stage3c.CONFIG.read_text(encoding="utf-8"))
    assert [c[k] for k in stage3c.STRENGTHS.values()] == [.3, 400, 40]


def test_an_extra_loss_of_nothing_changes_nothing():
    net = small()
    a, h = learn.train("standard", 3, rules=MIRROR, hp=HP, core=copy.deepcopy(net))
    b, k = learn.train("standard", 3, rules=MIRROR, hp=HP, core=copy.deepcopy(net), extra=lambda c, u, j: 0 * sum(p.sum() for p in c.parameters()))
    assert all(torch.allclose(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))
    assert "extra" not in h[0] and k[0]["extra"] == 0


def test_the_network_that_made_the_store_loses_nothing_on_it():
    net = small()
    kept = stage3c.first_world_lives(net, 8, 5)
    assert kept["obs"].shape[:2] == kept["a"].shape == (8, 200) and kept["see"].shape == (8, 200, 25, 4) and kept["feel"].shape == (8, 200, 3)
    extra = stage3c.rehearsal(kept, 1., 0, {**learn.HYPER, "worlds": 8})
    assert abs(float(extra(net, 0, 0))) < 1e-5
    other = small(2)
    with torch.no_grad(): other.value[-1].bias += 1
    assert float(extra(other, 0, 1)) > .1


def test_rehearsal_draws_new_stored_lives_each_update_and_repeats_its_parts_within_one():
    net = small()
    kept = stage3c.first_world_lives(net, 16, 5)
    other = small(2)
    a = stage3c.rehearsal(kept, 1., 0, {**learn.HYPER, "worlds": 8, "parts": 4})
    first = [float(a(other, 0, j)) for j in range(4)]
    assert [float(a(other, 0, j)) for j in range(4)] == first  # the same parts in the next pass over this update
    assert [float(a(other, 1, j)) for j in range(4)] != first


def test_the_penalty_is_nothing_at_the_old_weights_and_spares_what_the_policy_does_not_use():
    net = small()
    with torch.no_grad(): net.act[-1].weight.normal_(0, .5)  # a new core's policy is flat and depends on nothing else
    kept = stage3c.first_world_lives(net, 4, 5)
    weight = stage3c.importance(copy.deepcopy(net), kept, 16, 0)
    assert all((w >= 0).all() for w in weight.values())
    assert sum(float(w.sum()) for k, w in weight.items() if k.startswith(("value", "predict"))) == 0
    assert sum(float(w.sum()) for k, w in weight.items() if k.startswith("recur")) > 0
    moved = copy.deepcopy(net)
    extra = stage3c.penalty(net, weight, 100.)
    assert float(extra(moved, 0, 0)) == 0
    with torch.no_grad():
        for p in moved.parameters(): p += .1
    assert float(extra(moved, 0, 0)) > 0


def test_the_strength_chosen_is_the_one_whose_weaker_share_is_largest():
    rows = [dict(method="rehearsal", strength=.3, kept=.95, mirrored=.5), dict(method="rehearsal", strength=1, kept=.85, mirrored=.82), dict(method="rehearsal", strength=3, kept=.99, mirrored=.1), dict(method="penalty", strength=40, kept=.3, mirrored=.9)]
    assert stage3c.choose(rows, "rehearsal")["strength"] == 1 and stage3c.choose(rows, "penalty")["strength"] == 40


def test_shares_are_of_the_first_world_energy_before():
    r = dict(before=dict(first=dict(energy=40.)), end=dict(first=dict(energy=30.), mirrored=dict(energy=36.)))
    assert stage3c.shares(r) == dict(kept=.75, mirrored=.9)


def test_scoring_refuses_before_the_strengths_are_fixed(tmp_path):
    c = dict(seeds=[11], rehearsal_strength=.3, penalty_strength=400, added_penalty_strength=None)
    try: stage3c.scored(c, tmp_path, "cpu", print)
    except ValueError as e: assert "not fixed" in str(e)
    else: raise AssertionError("scored without fixed strengths")


def test_each_way_of_training_gets_its_own_extra_loss():
    net = small()
    with torch.no_grad(): net.act[-1].weight.normal_(0, .5)
    kept = stage3c.first_world_lives(net, 8, 5)
    weight = stage3c.importance(copy.deepcopy(net), kept, 8, 0)
    hp = {**learn.HYPER, "worlds": 8}
    assert stage3c.protection("no protection", 0, kept, weight, net, 1, hp) is None
    moved = copy.deepcopy(net)
    with torch.no_grad():
        for p in moved.parameters(): p += .1
    a, b = (float(stage3c.protection(m, s, kept, weight, net, 1, hp)(moved, 0, 0)) for m, s in (("penalty", 400.), (stage3c.ADDED, 40.)))
    assert a > 0 and abs(a / b - 10) < 1e-4
    assert float(stage3c.protection("rehearsal", .3, kept, weight, net, 1, hp)(moved, 0, 0)) > 0
