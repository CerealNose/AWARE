"""Stage 4: the helped agents in the ceiling check are told the truth, and only that changes."""
import torch

from aware_mind import stage4
from aware_mind.core import Core
from aware_mind.world import MIRROR, MOVES, TRAIN, Valley


def walked(w, steps=40, seed=3):
    """Move about at random so that positions and berries are varied."""
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps): w.step(torch.randint(0, 5, (w.n,), generator=g))
    return w


def test_outcomes_are_what_each_move_really_brings():
    for rules in (TRAIN, MIRROR):
        w = walked(Valley(64, rules, seed=1))
        told, before = stage4.outcomes(w), {k: v.clone() for k, v in w.state().items() if k != "t"}
        t = w.t
        for move in range(5):
            _, r, _, _ = w.step(torch.full((w.n,), move))
            assert torch.equal(r.sign().long(), told[:, move])
            w.restore(dict({k: v.clone() for k, v in before.items()}, t=t))


def corridor():
    """One world, emptied: a good berry three moves to the right, with a bad one in the straight line."""
    w = Valley(1, TRAIN, seed=0)
    w.grid[:] = 1
    w.grid[:, 2:-2, 2:-2] = 0
    w.pos[0] = torch.tensor([6, 5])
    w.good[0] = 2
    w.grid[0, 6, 7] = 2
    w.grid[0, 6, 6] = 3
    return w


def test_the_way_goes_round_a_bad_berry():
    w = corridor()
    assert stage4.steps_to_good(w)[0, 6, 5] == 4
    may = stage4.allowed(w, "way")[0].tolist()
    assert may == [True, True, False, False, False]  # up or down, never through the bad berry


def test_a_way_is_shortest_and_ends_on_the_berry():
    w = walked(Valley(128, TRAIN, seed=2))
    d = stage4.steps_to_good(w)
    far = w.w * w.w
    here = d[w.row, w.pos[:, 0], w.pos[:, 1]]
    may = stage4.allowed(w, "way")
    reach = here < far
    assert reach.any()
    for move in range(4):
        to = w.pos + MOVES[move]
        assert torch.equal(d[w.row, to[:, 0], to[:, 1]][reach & may[:, move]], here[reach & may[:, move]] - 1)


def test_unhelped_lives_ignore_the_truth_and_help_never_hurts_the_good_share():
    torch.manual_seed(0)
    core = Core(32, 32).eval()
    plain = stage4.lives(core, TRAIN, 64, 5, "plain")
    one = stage4.lives(core, TRAIN, 64, 5, "one step")
    way = stage4.lives(core, TRAIN, 64, 5, "way")
    assert plain == stage4.lives(core, TRAIN, 64, 5, "plain")
    assert one["right"] > plain["right"] and way["energy"] > plain["energy"]


def test_without_the_ban_only_a_feeding_move_or_a_way_to_one_narrows_the_choice():
    w = corridor()
    assert stage4.allowed(w, "one step, no ban")[0].all()
    assert stage4.allowed(w, "way, no ban")[0].tolist() == [True, True, False, False, False]
    w.grid[0, 6, 7] = 0
    assert stage4.allowed(w, "way, no ban")[0].all()
    assert stage4.allowed(w, "way")[0].tolist() == [True, True, True, False, True]
