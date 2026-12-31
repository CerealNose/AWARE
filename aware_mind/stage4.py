"""Stage 4: does looking ahead before moving beat acting on habit?

Step 1, the ceiling. The stage 1b agent (version B) is given true knowledge that no planner could have, including which berry
is good at this moment, to see the most that looking ahead could gain in the training world.

    one step   it takes a move that feeds it when one does, and otherwise never a move that harms it
    way        as above, but with a good berry in view it takes a shortest way to it, round walls and bad berries

Everything else is its own habit, on the same lives. Stop rule, fixed before the first run: unless one of the two gains at
least 10% energy over the agent unaided (mean over the five networks), stage 4 stops.

    python -m aware_mind.stage4 ceiling
"""
import argparse
import json
import pathlib
import time

import torch

from . import learn
from .stage3 import digest
from .world import R, TRAIN, Valley

ROOT = pathlib.Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "mind_stage4.json"
OUT = ROOT / "results" / "mind_stage4"
T95 = 2.776  # two-sided 95% t value for five networks
MODES = ("plain", "one step", "way")
# Added after the first run showed the two above making the agent hover by berries it was forbidden to taste. The same
# knowledge with no ban on harmful moves. Reported beside the rule's two; the rule and its verdict stay as fixed.
ADDED = ("one step, no ban", "way, no ban")


def outcomes(w):
    """For each of the five moves, what taking it now would bring: -1 harmed, 0 nothing, 1 fed."""
    if w.rules.drift or w.rules.reliable < 1: raise ValueError("outcomes are only certain where moves and berries are reliable")
    go = torch.arange(5, device=w.dev)
    if w.rules.mirrored: go = torch.where(go < 4, go ^ 1, go)
    to = w.pos[:, None] + w.moves[go]
    there = w.grid[w.row[:, None], to[..., 0], to[..., 1]]
    return torch.where(there >= 2, torch.where(there == w.good[:, None], 1, -1), 0)


def steps_to_good(w):
    """For every cell, the number of moves to the nearest good berry that is in view, going round walls and bad berries."""
    far = w.w * w.w
    rows, cols = w.pos[:, 0], w.pos[:, 1]
    y, x = torch.meshgrid(torch.arange(w.w, device=w.dev), torch.arange(w.w, device=w.dev), indexing="ij")
    seen = ((y - rows[:, None, None]).abs() <= R) & ((x - cols[:, None, None]).abs() <= R)
    good = w.grid == w.good[:, None, None]
    open_ = (w.grid == 0) | good
    d = torch.where(good & seen, 0, far)
    while True:
        near = d.clone()
        near[:, 1:] = torch.minimum(near[:, 1:], d[:, :-1] + 1)
        near[:, :-1] = torch.minimum(near[:, :-1], d[:, 1:] + 1)
        near[:, :, 1:] = torch.minimum(near[:, :, 1:], d[:, :, :-1] + 1)
        near[:, :, :-1] = torch.minimum(near[:, :, :-1], d[:, :, 1:] + 1)
        near = torch.where(open_, torch.minimum(near, d), d)
        if torch.equal(near, d): return d
        d = near


def allowed(w, mode):
    """Which moves the helped agent may choose among: a true or false for each of the five."""
    o = outcomes(w)
    free = mode.endswith("no ban")
    ok = torch.where((o == 1).any(1, keepdim=True), o == 1, torch.ones_like(o, dtype=torch.bool) if free else o >= 0)
    ok = torch.where(ok.any(1, keepdim=True), ok, torch.ones_like(ok))
    if mode.startswith("one step"): return ok
    go = torch.arange(4, device=w.dev)
    if w.rules.mirrored: go = go ^ 1
    to = w.pos[:, None] + w.moves[go]
    far = w.w * w.w
    d = steps_to_good(w)[w.row[:, None], to[..., 0], to[..., 1]]
    best = d.min(1, keepdim=True).values
    way = torch.cat([d == best, torch.zeros_like(best, dtype=torch.bool)], 1)
    return torch.where(best < far, way, ok)


@torch.no_grad()
def lives(core, rules, n, seed, mode, device="cpu"):
    """Whole lives, the agent choosing by its own habit among the moves that `mode` leaves open. Returns energy, meals and
    the share of meals that were of the good kind."""
    w, rng = Valley(n, rules, seed, device), torch.Generator(device=device).manual_seed(seed + 7)
    obs, h, done, rs, ates, goods = w.observe(), core.start(n, device), False, [], [], []
    while not done:
        y, h = core(obs[:, None], h)
        p = core.act(y[:, 0]).softmax(-1)
        if mode != "plain":
            ok = allowed(w, mode)
            p = p * ok + 1e-9 * ok
        goods.append(w.good)
        obs, r, ate, done = w.step(torch.multinomial(p, 1, generator=rng)[:, 0])
        rs.append(r); ates.append(ate)
    r, ate, good = (torch.stack(z, 1) for z in (rs, ates, goods))
    return dict(energy=float(r.sum(1).mean()), meals=float((ate > 0).sum(1).float().mean()), right=float((ate == good)[ate > 0].float().mean()))


def interval(values):
    x = torch.tensor(values, dtype=torch.float64)
    half = T95 * float(x.std()) / len(x) ** .5
    return dict(mean=float(x.mean()), low=float(x.mean()) - half, high=float(x.mean()) + half)


def ceiling(c, device="cpu", say=print):
    t0, per = time.time(), {}
    for seed in c["seeds"]:
        core, _ = learn.load(ROOT / c["network"].format(seed=seed), device)
        per[seed] = {m: lives(core, TRAIN, c["lives"], c["ceiling_seed"] + seed, m, device) for m in MODES + ADDED}
        say(f"network {seed}: " + ", ".join(f"{m} {per[seed][m]['energy']:.1f}" for m in MODES + ADDED))
    gains = {m: interval([per[s][m]["energy"] / per[s]["plain"]["energy"] - 1 for s in c["seeds"]]) for m in MODES[1:] + ADDED}
    best = max(gains[m]["mean"] for m in MODES[1:])  # the rule's two only
    result = dict(lives=c["lives"], seed=c["ceiling_seed"], networks=per, gains=gains, mark=c["criteria"]["ceiling_gain"],
                  verdict="continue" if best >= c["criteria"]["ceiling_gain"] else "stop", added_after_first_run=list(ADDED), seconds=round(time.time() - t0, 1),
                  code={f: digest(f) for f in ("aware_mind/world.py", "aware_mind/core.py", "aware_mind/stage4.py", "configs/mind_stage4.json")})
    for m, g in gains.items(): say(f"gain with {m}: {g['mean']:+.1%} [{g['low']:+.1%}, {g['high']:+.1%}]")
    say(f"mark {result['mark']:.0%}: {result['verdict']}")
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["ceiling"])
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    c = json.loads(CONFIG.read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ceiling.json").write_text(json.dumps(ceiling(c, a.device), indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__": main()
