"""Measure the 15 saved stage 1b cores again and compare with the saved figures.

The network and the valley come from aware_mind; every score is computed here, without aware_mind.stage1, stage1b or the scoring
functions in evaluate. Same graphics card and seeds give the same lives. Writes results/mind_stage1b/verify.json.

    python tools/verify_stage1b.py

Not measured again: retention and the mirrored-world test (reported only; the second needs further training).
"""
import json
import pathlib
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aware_mind import baselines, evaluate, learn  # noqa: E402
from aware_mind.world import HELD_OUT, TRAIN, Valley  # noqa: E402

OUT = ROOT / "results" / "mind_stage1b"
CONF = json.loads((ROOT / "configs" / "mind_stage1b.json").read_text())
WORLDS = {"same rules": TRAIN, **HELD_OUT}
NAMES = [*CONF["versions"], "no-memory"]
DEV = "cuda" if torch.cuda.is_available() else "cpu"
worst = {"rate": [0., ""], "energy": [0., ""]}


def check(kind, where, mine, saved):
    d = 0. if np.isnan(mine) and np.isnan(saved) else abs(mine - saved)  # nan: no meal qualified, in both
    if d > worst[kind][0]: worst[kind] = [d, where]
    return d <= (.05 if kind == "energy" else 1e-3)


def since_change(ate, good):
    """Meals eaten since the rule last changed, including this step's, and whether it has changed yet."""
    new = torch.zeros_like(good, dtype=torch.bool)
    new[:, 1:] = good[:, 1:] != good[:, :-1]
    meals = (ate > 0).long().cumsum(1)
    before = torch.cat([torch.zeros_like(meals[:, :1]), meals[:, :-1]], 1)
    base = torch.where(new, before, 0).cummax(1).values
    return meals - base, new.long().cumsum(1) > 0


def adapted(L):
    k, changed = since_change(L["ate"], L["good"])
    m = (L["ate"] > 0) & changed & (k >= 3) & (k <= 10)
    return float((L["ate"] == L["good"])[m].double().mean())


def energy(L): return float(L["r"].double().sum(1).mean())


def balanced(says, truth): return float((says[truth].mean() + (~says)[~truth].mean()) / 2)


def area(score, truth):
    """Area under the ROC curve from average ranks."""
    _, inverse, counts = np.unique(score, return_inverse=True, return_counts=True)
    rank = (np.cumsum(counts) - (counts - 1) / 2)[inverse]
    n1, n0 = truth.sum(), (~truth).sum()
    return float((rank[truth].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def observer(ate, r):
    """The two predictors that learn nothing: 'the last meal told me', and one that knows every rule of the training valley."""
    ate, r = ate.cpu().numpy(), r.cpu().numpy()
    start, stop = TRAIN.changes[0]
    first = np.repeat([2, 3], stop - start)
    when = np.tile(np.arange(start, stop), 2)
    alive = np.ones((len(ate), len(when)), bool)
    belief = np.zeros(len(ate), int)
    p, told = np.zeros(ate.shape), np.zeros(ate.shape, bool)
    for t in range(ate.shape[1]):
        good = np.where(when <= t, 5 - first, first)
        match = good[None] == ate[:, t, None]
        p[:, t] = (alive & match).sum(1) / alive.sum(1)
        told[:, t] = ate[:, t] == belief
        meal = ate[:, t] > 0
        alive[meal] &= match[meal] == (r[meal, t] > 0)[:, None]
        belief = np.where(r[:, t] > 0, ate[:, t], np.where(r[:, t] < 0, 5 - ate[:, t], belief))
    meal = ate > 0
    q, truth = p[meal], r[meal] > 0
    return dict(last_meal=balanced(told[meal], truth), ideal=balanced(q > .5, truth), ideal_leaning=balanced(q >= truth.mean(), truth), ideal_auc=area(q, truth), harmed_share=float(1 - truth.mean()))


@torch.no_grad()
def own_life(core, rules, n, s):
    L = learn.live(core, Valley(n, rules, s, DEV), rng=torch.Generator(device=DEV).manual_seed(s + 7))
    y, _ = core(L["obs"], core.start(n, DEV))
    see = core.foresee(y, L["a"])[0].argmax(-1).flatten(0, 1)
    view, nxt = L["view"].flatten(0, 1), L["next"].flatten(0, 1)
    new = baselines.shifted(view, L["a"].flatten()) < 0
    return dict(score=energy(L), adapted=adapted(L), view_core=float((see == nxt).double().mean()), view_same=float((view == nxt).double().mean()),
                new_core=float((see == nxt)[new].double().mean()), new_empty=float((nxt == 0)[new].double().mean()))


@torch.no_grad()
def shared_lives(core, L):
    y, _ = core(L["obs"], core.start(len(L["obs"]), DEV))
    see, feel = core.foresee(y, L["a"])
    p, meal = feel.softmax(-1), L["ate"] > 0
    q = (p[..., 2] / (p[..., 0] + p[..., 2]))[meal].cpu().numpy()
    truth = (L["r"] > 0)[meal].cpu().numpy()
    k, changed = since_change(L["ate"], L["good"])
    late = (changed & (k >= 3))[meal].cpu().numpy()
    says = q > .5
    return dict(outcome=balanced(says, truth), outcome_settled=balanced(says[late], truth[late]), auc=area(q, truth), fed_right=float(says[truth].mean()),
                harmed_right=float((~says)[~truth].mean()), brier=float(((q - truth) ** 2).mean()), view=float((see.argmax(-1) == L["next"]).double().mean()))


@torch.no_grad()
def mute_right(core, n, s):
    """Share of meals that were the good kind when the agent never feels what it ate."""
    w, rng = Valley(n, TRAIN, s, DEV), torch.Generator(device=DEV).manual_seed(s + 7)
    obs, h, done, right, meals = w.observe(), core.start(n, DEV), False, 0, 0
    while not done:
        obs = torch.cat([obs[:, :-3], torch.zeros_like(obs[:, -3:])], 1)
        y, h = core(obs[:, None], h)
        good = w.good
        obs, _, ate, done = w.step(torch.multinomial(core.act(y[:, 0]).softmax(-1), 1, generator=rng)[:, 0])
        right, meals = right + int(((ate > 0) & (ate == good)).sum()), meals + int((ate > 0).sum())
    return right / meals


def main():
    n, seeds = CONF["lives"], CONF["seeds"]
    print(f"checking on {torch.cuda.get_device_name() if DEV == 'cuda' else 'processor'}, {n} lives, seeds {seeds}", flush=True)
    out, bad = {"device": DEV, "runs": {}, "baselines": {}, "references": []}, 0
    for name in NAMES:
        for seed in seeds:
            run = json.loads((OUT / f"{name}_{seed}.json").read_text())
            core, extra = learn.load(OUT / f"{name}_{seed}.pt", DEV)
            count = sum(p.numel() for p in core.parameters())
            facts = extra["seed"] == seed and extra["version"].replace(" ", "-") == name and count == run["weights"] and len(run["history"]) == CONF["updates"] and run["device"] == "cuda"
            s, fails, mine = CONF["test_seed"] + seed, [] if facts else ["core or run file does not match its name"], {"weights": count, "worlds": {}}
            for k, rules in WORLDS.items():
                own, shared = own_life(core, rules, n, s), shared_lives(core, evaluate.hand_written_lives(rules, n, s + 50_000, DEV))
                saved, pred = run["test"][k], run["test"][k]["prediction"]
                pairs = [("energy", "score", own["score"], saved["score"]), ("rate", "adapted", own["adapted"], saved["adapted"]),
                         ("rate", "view_core", own["view_core"], pred["all"]["core"]), ("rate", "view_same", own["view_same"], pred["all"]["stays_the_same"]),
                         ("rate", "new_core", own["new_core"], pred["newly_seen"]["core"]), ("rate", "new_empty", own["new_empty"], pred["newly_seen"]["always_empty"])]
                pairs += [("rate", f"shared {m}", x, saved["shared"][m]) for m, x in shared.items()]
                fails += [f"{k} {m}" for kind, m, x, y in pairs if not check(kind, f"{name} {seed} {k} {m}", x, y)]
                mine["worlds"][k] = dict(own, shared=shared)
            mine["mute_right"] = mute_right(core, n, s)
            if not check("rate", f"{name} {seed} mute", mine["mute_right"], run["extra"]["mute"]["right"]): fails.append("mute")
            out["runs"][f"{name}_{seed}"] = mine
            bad += len(fails)
            m = mine["worlds"]["same rules"]
            print(f"{'same' if not fails else 'DIFFERENT':9s} {name} {seed}: outcome {m['shared']['outcome']:.1%}, AUC {m['shared']['auc']:.3f}, energy {m['score']:.1f}, taste off {mine['mute_right']:.1%} {'; '.join(fails[:6])}", flush=True)
    saved_base = json.loads((OUT / "baselines.json").read_text())
    for k, rules in WORLDS.items():
        out["baselines"][k] = {}
        for who, cls in (("random", baselines.Random), ("rules", baselines.Rules)):
            rows = [evaluate.rule_lives(cls, n, rules, CONF["test_seed"] + s, DEV) for s in seeds]
            out["baselines"][k][who] = [dict(score=energy(L), adapted=adapted(L)) for L in rows]
            for i, x in enumerate(out["baselines"][k][who]):
                ok = check("energy", f"{who} {k} {seeds[i]} score", x["score"], saved_base[k][who][i]["score"]) and check("rate", f"{who} {k} {seeds[i]} adapted", x["adapted"], saved_base[k][who][i]["adapted"])
                bad += not ok
    for seed in seeds:
        L = evaluate.hand_written_lives(TRAIN, n, CONF["test_seed"] + seed + 50_000, DEV)
        mine = observer(L["ate"], L["r"])
        saved = json.loads((OUT / f"A_{seed}.json").read_text())["references"]
        bad += sum(not check("rate", f"reference {seed} {m}", x, saved[m]) for m, x in mine.items())
        out["references"].append(mine)
    out["largest_difference"] = worst
    out["different"] = bad
    (OUT / "verify.json").write_text(json.dumps(out, indent=1))
    print(f"largest difference in a rate {worst['rate'][0]:.2g} ({worst['rate'][1]}), in energy {worst['energy'][0]:.2g} ({worst['energy'][1]})")
    print(f"{len(out['runs'])} cores checked, {bad} figures different")
    raise SystemExit(bool(bad))


if __name__ == "__main__": main()
