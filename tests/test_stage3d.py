import json

import torch

from aware_mind import baselines, learn, stage3c, stage3d
from aware_mind.core import Core
from aware_mind.world import CELLS, MIRROR, TRAIN, Valley


def small(seed=1):
    torch.manual_seed(seed)
    return Core(32, 32).eval()


def test_the_seeds_are_new_and_the_share_is_one_that_was_practised():
    c = json.loads(stage3d.CONFIG.read_text(encoding="utf-8"))
    assert not set(c["seeds"]) & {11, 12, 13, 14, 15, c["practice_seed"]}
    assert c["share"] is None or c["share"] in c["practice_shares"]
    scored = {c["test_seed"] + 10 * s for s in c["seeds"]}
    assert c["practice_test_seed"] not in scored and not scored & set(range(1_600_000, 1_900_000))


def test_with_next_to_no_random_moves_the_store_is_3cs():
    net = small()
    old, new = stage3d.store(net, 8, 5, 0), stage3d.store(net, 8, 5, 1e-12)
    assert torch.equal(old["obs"], new["obs"]) and torch.equal(old["a"], new["a"])
    assert all(torch.allclose(old[k], new[k]) for k in ("policy", "value", "see", "feel"))


def test_random_moves_are_stored_with_what_the_network_would_have_done():
    net = small()
    with torch.no_grad(): net.act[-1].bias += torch.tensor([30., 0, 0, 0, 0])  # on its own it would only ever go up
    kept = stage3d.store(net, 16, 5, .4)
    taken = torch.bincount(kept["a"].flatten(), minlength=5) / kept["a"].numel()
    assert abs(float(taken[0]) - .68) < .03 and all(abs(float(x) - .08) < .02 for x in taken[1:])
    assert (kept["policy"].exp()[..., 0] > .99).all()  # the target is its own choice, not the random move
    assert abs(float(stage3c.rehearsal(kept, 1., 0, {**learn.HYPER, "worlds": 16})(net, 0, 0))) < 1e-5


def test_both_worlds_mirrors_the_odd_valleys_only_and_senses_the_chosen_move():
    mixed, plain, flipped = stage3d.BothWorlds(64, TRAIN, 3), Valley(64, TRAIN, 3), Valley(64, MIRROR, 3)
    a = torch.randint(0, 5, (64,), generator=torch.Generator().manual_seed(0))
    obs = mixed.step(a)[0]
    plain.step(a); flipped.step(a)
    assert torch.equal(mixed.pos[0::2], plain.pos[0::2]) and torch.equal(mixed.pos[1::2], flipped.pos[1::2])
    assert not torch.equal(plain.pos[1::2], flipped.pos[1::2])
    assert torch.equal(obs[:, CELLS * 3:CELLS * 3 + 5].argmax(1), a)


class Foreseer:
    """Stands in for a network that moves at random and foresees the next view exactly, by the plain rule or the mirrored one."""
    def __init__(s, mirrored): s.mirrored = mirrored
    def eval(s): return s
    def start(s, n, device="cpu"): return torch.zeros(1, n, 1)
    def __call__(s, obs, h): return obs, h
    def act(s, y): return torch.zeros(*y.shape[:-1], 5)
    def value(s, y): return torch.zeros(*y.shape[:-1], 1)

    def foresee(s, y, a):
        view = (y[..., :CELLS * 3].reshape(-1, CELLS, 3) * torch.tensor([1., 2., 3.])).sum(-1).long()
        moved = torch.where(a.flatten() < 4, a.flatten() ^ 1, a.flatten()) if s.mirrored else a.flatten()
        see = torch.nn.functional.one_hot(baselines.shifted(view, moved).clamp_min(0), 4).float()
        return see.reshape(*a.shape, CELLS, 4), torch.zeros(*a.shape, 3)


def test_the_expected_world_is_read_from_the_predictions():
    for mirrored, world, wrong in ((False, TRAIN, 0.), (True, TRAIN, 1.), (True, MIRROR, 0.), (False, MIRROR, 1.)):
        share, told, energy = stage3d.expected(Foreseer(mirrored), world, 32, 7)
        assert (told >= 5).all()
        found = stage3d.which_world(share, told, energy, "mirrored" if world.mirrored else "first")
        assert found["wrong"] == wrong and found["unsure"] == 0 and found["untold"] == 0


def fake(out, tag, seed, kept, mirrored, wrong):
    world = lambda energy, w: dict(energy=energy, after_change=.8, outcome=.8, wrong=w, unsure=0., untold=0.)
    at = dict(first=world(40 * kept, wrong), mirrored=world(40 * mirrored, 0.))
    (out / f"{tag}_{seed}.json").write_text(json.dumps(dict(seed=seed, card="x", before=dict(first=world(40., 0.), mirrored=world(0., 1.)), middle=at, end=at)))


def test_the_report_judges_random_moves_against_own_moves(tmp_path):
    c = json.loads(stage3d.CONFIG.read_text(encoding="utf-8"))
    for i, seed in enumerate(c["seeds"]):
        fake(tmp_path, "narrow", seed, .6 + .01 * i, .9, .3)
        fake(tmp_path, "wider", seed, .9 + .01 * i, .7, .05)
        fake(tmp_path, "both", seed, .95, .95, 0.)
    assert stage3d.finished(c, tmp_path)
    D = stage3d.report(c, tmp_path)
    assert [x["result"] for x in D["criteria"]] == ["pass", "fail", "pass"] and not D["passed"]
    assert abs(D["gain"]["mean"] - .3) < 1e-9 and D["prediction"]["held"]


def test_the_share_is_chosen_by_the_weaker_result(tmp_path):
    c = json.loads(stage3d.CONFIG.read_text(encoding="utf-8"))
    said = []
    for arm, kept, mirrored in (("0", .7, .95), ("0.2", .9, .81), ("0.4", .97, .5), ("both", 1., 1.)):
        world = lambda e: dict(energy=e, wrong=0.)
        at = dict(first=world(40 * kept), mirrored=world(40 * mirrored))
        (tmp_path / f"{stage3d.practice_tag(arm)}.json").write_text(json.dumps(dict(before=dict(first=world(40.)), middle=at, end=at, seconds=60, card="x")))
    result = stage3d.practice_summary(c, tmp_path, said.append)
    assert result["chosen"] == .2 and result["pass_possible"]
