"""Stage 3f: irregular changes and the exact observer."""
import torch

from aware_mind.core import Core
from aware_mind.forget import new_places, noisy
from aware_mind.semantic import Claims, good
from aware_mind.spot import STATES, beliefs, likelihoods, lived_store, observer_says, right_by_region, rule_at, since_change, stream


def meals_of(rule_index, visits, traits_seen=8):
    """A store for one region whose meals all behave as the rule `rule_index` says: every trait combination at every visit."""
    k, f = STATES[rule_index]
    rows = {key: [] for key in ("region", "place", "visit", "t0", "t1", "t2", "berry", "outcome")}
    for v in range(visits):
        for code in range(traits_seen):
            t = [(code >> i) & 1 for i in range(3)]
            best = f if t[k] == 0 else 5 - f
            for key, value in zip(rows, (0, v * 8 + code, v, *t, best, 1.0)): rows[key].append(value)
    return Claims({k: torch.tensor(v, dtype=torch.float32 if k == "outcome" else torch.long) for k, v in rows.items()})


def test_changes_happen_at_the_given_rate():
    still = stream(50, 12, 0, torch.Generator().manual_seed(1))
    assert all(torch.equal(rule_at(still, v)["first"], still["first"]) for v in range(13))
    always = stream(50, 12, 1, torch.Generator().manual_seed(1))
    assert torch.equal(rule_at(always, 0)["first"], always["first"])
    assert torch.equal(rule_at(always, 1)["first"], 5 - always["first"])
    assert torch.equal(rule_at(always, 2)["first"], always["first"])
    some = stream(4000, 48, 1 / 6, torch.Generator().manual_seed(2))
    assert abs(float(some["change"][:, 1:].double().mean()) - 1 / 6) < .005


def test_observer_finds_the_rule_and_is_level_without_meals():
    for index in range(len(STATES)):
        held = beliefs(likelihoods(meals_of(index, 3), 1, 3, .75), 0)
        assert torch.allclose(held[0, 0], torch.full((6,), 1 / 6, dtype=torch.float64))
        assert int(held[0, -1].argmax()) == index and float(held[0, -1, index]) > .99
    s = stream(8, 4, 0, torch.Generator().manual_seed(3))
    region, traits = new_places(s, 8, torch.Generator().manual_seed(4))
    nothing = beliefs(likelihoods(Claims(), 8, 4, .75), .1)
    assert (observer_says(nothing[:, 2], region, traits) == 0).all()
    assert torch.allclose(right_by_region(observer_says(nothing[:, 2], region, traits), s, 2, region, traits), torch.full((8,), .5, dtype=torch.float64))


def test_observer_answers_match_the_rule():
    index = STATES.index((1, 3))
    held = beliefs(likelihoods(meals_of(index, 4), 1, 4, .75), 0)
    region, traits = torch.zeros(8, dtype=torch.long), torch.tensor([[(c >> i) & 1 for i in range(3)] for c in range(8)])
    assert torch.equal(observer_says(held[:, -1], region, traits), good(dict(trait=torch.tensor([1]), first=torch.tensor([3])), region, traits))


def test_knowing_a_change_swaps_keeps_more():
    like = likelihoods(meals_of(0, 6), 1, 6, .75)
    assert torch.allclose(beliefs(like, 0), beliefs(like, 0, True))
    swapped = beliefs(like, 1, True)[0, -1]
    assert int(swapped.argmax()) == STATES.index((0, 3))  # a certain change: the berries have traded
    assert torch.allclose(beliefs(like, 1)[0, -1], torch.full((6,), 1 / 6, dtype=torch.float64))  # forgetting can only start again


def test_since_change_and_lived_store():
    s = stream(6, 8, .5, torch.Generator().manual_seed(5))
    torch.manual_seed(0)
    core = Core(192, 192, True).eval()
    store, short = lived_store(core, s, 3, noisy(.75, 60), 11, "cpu")
    per_visit = torch.bincount(store.rows["region"] * 8 + store.rows["visit"], minlength=48)
    assert int(per_visit.max()) <= 3 and short == int((per_visit < 3).sum())
    kept = since_change(store, s, 6)
    for region in range(6):
        changes = [v for v in range(7) if s["change"][region, v]]
        first = changes[-1] if changes else 0
        visits = kept.rows["visit"][kept.rows["region"] == region]
        assert all(first <= int(v) < 6 for v in visits)
        all_here = store.rows["visit"][store.rows["region"] == region]
        assert len(visits) == int(((all_here >= first) & (all_here < 6)).sum())


def test_observer_agrees_with_counting_every_history():
    """The filter against a sum over every possible history of rules in a short run."""
    import itertools
    gen, rate, V = torch.Generator().manual_seed(6), .2, 5
    like = torch.rand(1, V, 6, generator=gen, dtype=torch.float64).log()
    for swaps in (False, True):
        total = torch.zeros(6, dtype=torch.float64)
        for seq in itertools.product(range(6), repeat=V + 1):
            w = 1 / 6
            for a, b in zip(seq, seq[1:]):
                if swaps: w *= (1 - rate) * (b == a) + rate * (b == a ^ 1)  # STATES lists each trait's two berries side by side
                else: w *= (1 - rate) * (b == a) + rate / 6
            if not w: continue
            for v in range(V): w *= float(like[0, v, seq[v]].exp())
            total[seq[V]] += w
        assert torch.allclose(beliefs(like, rate, swaps)[0, V], total / total.sum())
