"""Work out every stage 3a figure again from the saved networks, readers and stores, and compare with the saved ones.

The network, the valley and the reader's weights come from the files. Everything else is written out again here without
aware_mind.stage3, memory or learn.live: the life loop, how a store is read, the shuffle, the measures and the pass rules.
The same graphics card and seeds give the same lives. Writes results/mind_stage3/verify.json.

    python tools/verify_stage3.py
    python tools/verify_stage3.py --rehearsal FOLDER     the same on the folder a rehearsal of aware_mind.stage3 filled
"""
import json
import pathlib
import sys

import numpy as np
import torch
from torch import nn

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aware_mind import learn  # noqa: E402  (only to load a saved network)
from aware_mind.world import TRAIN, Valley  # noqa: E402

OUT = ROOT / "results" / "mind_stage3"
CONF = json.loads((ROOT / "configs" / "mind_stage3.json").read_text(encoding="utf-8"))
DEV = "cuda" if torch.cuda.is_available() else "cpu"
T975_4 = 2.776445  # 97.5th centile of t with 4 degrees of freedom


def reader_from(path):
    saved = torch.load(path, map_location=DEV, weights_only=True)
    w = saved["weights"]
    net = nn.Sequential(nn.Linear(saved["k"] * 4, saved["width"]), nn.SiLU(), nn.Linear(saved["width"], saved["width"]), nn.SiLU(), nn.Linear(saved["width"], saved["state"])).to(DEV)
    net.load_state_dict({k.removeprefix("net."): v for k, v in w.items()})
    assert saved["format"] == 1
    net.eval()

    @torch.no_grad()
    def read(meals):
        x = torch.tensor(np.asarray(meals, np.float32)).flatten(1).to(DEV)
        return (torch.tanh(net(x)) * (x.abs().sum(1, keepdim=True) > 0))[None]
    return read


def meals_of(rows, places, k):
    """The latest k meals of each place as (harmed or fed) by kind, oldest first, blank rows before."""
    by = {p: [] for p in range(places)}
    for p, berry, outcome in zip(rows["place"].tolist(), rows["berry"].tolist(), rows["outcome"].tolist()):
        if p in by: by[p].append([berry == 2, berry == 3, outcome > 0, outcome < 0])
    return [[[0, 0, 0, 0]] * (k - len(by[p][-k:])) + by[p][-k:] for p in range(places)]


def shuffled(rows, seed):
    """Every place is given another place's meals: one cycle through all places, in an order set by the seed."""
    ids = sorted(set(rows["place"].tolist()))
    order = torch.randperm(len(ids), generator=torch.Generator().manual_seed(seed)).tolist()
    ring = [ids[i] for i in order]
    to = {a: b for a, b in zip(ring, ring[1:] + ring[:1])}
    return dict(rows, place=torch.tensor([to[p] for p in rows["place"].tolist()]))


def with_visit(rows, first_place, lived, visit):
    add = {k: [] for k in ("place", "life", "step", "berry", "outcome")}
    ate, r = lived["ate"].cpu().numpy(), lived["r"].cpu().numpy()
    for i in range(len(ate)):
        for t in np.nonzero(ate[i])[0]:
            add["place"].append(first_place + i); add["life"].append(visit); add["step"].append(int(t)); add["berry"].append(int(ate[i, t])); add["outcome"].append(float(r[i, t]))
    return {k: torch.cat([rows[k], torch.tensor(add[k], dtype=rows[k].dtype)]) for k in add}


@torch.no_grad()
def live(core, n, seed, born=None, h=None):
    w = Valley(n, TRAIN, seed, DEV)
    obs = w.reset()
    if born is not None: w.good = born.clone()
    h = core.start(n, DEV) if h is None else h
    rng = torch.Generator(device=DEV).manual_seed(seed + 7)
    ate, r, good, done = [], [], [], False
    while not done:
        y, h = core(obs[:, None], h)
        a = torch.multinomial(core.act(y[:, 0]).softmax(-1), 1, generator=rng)[:, 0]
        good.append(w.good.clone())
        obs, out, kind, done = w.step(a)
        ate.append(kind); r.append(out)
    return dict(ate=torch.stack(ate, 1), r=torch.stack(r, 1), good=torch.stack(good, 1)), w.good.clone()


def measures(L, early):
    ate, r, good = (L[k].cpu().numpy() for k in ("ate", "r", "good"))
    first = [np.nonzero(row)[0] for row in ate]
    who = [i for i in range(len(ate)) if len(first[i])]
    return dict(first_meal_right=float(np.mean([ate[i, first[i][0]] == good[i, first[i][0]] for i in who])), ate=len(who) / len(ate),
                first_meal_before_change=float(np.mean([first[i][0] < TRAIN.changes[0][0] for i in who])),
                early=float(r[:, :early].astype(np.float64).sum(1).mean()), energy=float(r.astype(np.float64).sum(1).mean()), places=len(ate))


def figures(core, read, seed):
    n, k, early, base = CONF["places"], CONF["meals_shown"], CONF["early_steps"], CONF["test_seed"] + 10 * seed
    stored = torch.load(OUT / f"store_{seed}.pt", weights_only=True)
    assert stored.pop("format") == 1
    first, born = live(core, n, base + 1)
    empty = {key: v[:0] for key, v in stored.items()}
    relived = with_visit(empty, 0, first, 1)
    same_store = all(torch.equal(relived[key], stored[key]) for key in stored)

    def recall(rows, good, s):
        return live(core, n, s, born=good, h=read(meals_of(rows, n, k)))

    out = {"first_visit": measures(first, early)}
    for name, rows in (("true", stored), ("empty", empty), ("shuffled", shuffled(stored, seed))):
        out[name] = measures(recall(rows, born, base + 2)[0], early)
    last = meals_of(stored, n, 1)
    said = np.array([(2 if m[-1][0] else 3) if m[-1][2] else (3 if m[-1][0] else 2) if m[-1][3] else 0 for m in last])
    out["store_alone"] = float((said == born.cpu().numpy())[said > 0].mean())
    changed = 5 - born
    stale, after = recall(stored, changed, base + 3)
    out["changed_stale"] = measures(stale, early)
    out["changed_updated"] = measures(recall(with_visit(stored, 0, stale, 2), after, base + 4)[0], early)
    others, _ = live(core, CONF["other_places"], base + 5)
    out["crowded"] = measures(recall(with_visit(stored, n, others, 2), born, base + 2)[0], early)
    return out, same_store


def interval(x):
    x = np.array(x, float)
    half = T975_4 * x.std(ddof=1) / len(x) ** .5
    return x.mean(), x.mean() - half, x.mean() + half


def verdicts(R):
    g = CONF["criteria"]
    col = lambda name, key: np.array([r[name][key] for r in R])
    m, lo, _ = interval(col("true", "first_meal_right"))
    v = {"S1": bool(m >= g["first_meal_right"] and lo > g["first_meal_right_lower_limit"])}
    for rule, name in (("S2", "empty"), ("S3", "shuffled")):
        v[rule] = bool(g["control_low"] <= col(name, "first_meal_right").mean() <= g["control_high"])
    v["S4"] = bool(interval(col("true", "early") - col("empty", "early"))[1] > 0)
    v["S5"] = bool((col("true", "energy") - col("empty", "energy")).mean() >= 0)
    return v


def main():
    global OUT
    if "--rehearsal" in sys.argv:  # the rehearsal's own small sizes and seeds
        OUT = pathlib.Path(sys.argv[sys.argv.index("--rehearsal") + 1])
        CONF.update(test_seed=990_000, places=64, other_places=10)
    print(f"checking on {torch.cuda.get_device_name() if DEV == 'cuda' else 'processor'}, seeds {CONF['seeds']}", flush=True)
    mine, worst, where, different, total = [], 0., "", [], 0
    for seed in CONF["seeds"]:
        core, _ = learn.load(ROOT / CONF["network"].format(seed=seed), DEV)
        out, same_store = figures(core, reader_from(OUT / f"reader_{seed}.pt"), seed)
        saved = json.loads((OUT / f"seed_{seed}.json").read_text())
        if not same_store: different.append(f"{seed}: the first visit lived again does not give the saved store")
        for name, v in out.items():
            for key, x in (v.items() if isinstance(v, dict) else [(None, v)]):
                y = saved[name][key] if key else saved[name]
                total += 1
                d = abs(x - y)
                if d > worst: worst, where = d, f"seed {seed} {name} {key}"
                if d > (.01 if key in ("early", "energy") else 1e-3): different.append(f"{seed} {name} {key}: {x} against {y}")
        mine.append(out)
        print(f"seed {seed}: first meal right {out['true']['first_meal_right']:.1%} true, {out['empty']['first_meal_right']:.1%} empty, {out['shuffled']['first_meal_right']:.1%} shuffled; store as saved: {same_store}", flush=True)
    v = verdicts(mine)
    summary = OUT / "summary.json"
    if summary.exists():
        theirs = {x["id"].split()[0]: x["result"] == "pass" for x in json.loads(summary.read_text())["criteria"]}
        for rule, ok in v.items():
            if theirs[rule] != ok: different.append(f"{rule}: {ok} here, {theirs[rule]} in the summary")
    (OUT / "verify.json").write_text(json.dumps(dict(device=DEV, figures=total, largest_difference=worst, where=where, different=different, rules=v), indent=1))
    print(f"{total} figures compared, largest difference {worst:.2g} {where}")
    print("rules S1 to S5: " + ", ".join(f"{k} {'pass' if ok else 'fail'}" for k, ok in v.items()))
    print(f"{len(different)} differences" + "".join(f"\n  {x}" for x in different[:20]))
    raise SystemExit(bool(different))


if __name__ == "__main__": main()
