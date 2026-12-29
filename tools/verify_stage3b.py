"""Work out every stage 3b figure again from the saved networks, readers and claims, and compare with the saved ones.

The network, the valley and the reader's weights come from the files. Everything else is written out again here without
aware_mind.stage3b, semantic or learn.live: the regions and their places, the life loop, the counting of claims, what the
reader is shown, the plain rule, the shuffle, the measures and the pass rules. The same graphics card and seeds give the
same lives. Writes results/mind_stage3b/verify.json.

    python tools/verify_stage3b.py
    python tools/verify_stage3b.py --rehearsal FOLDER     the same on the folder a rehearsal of aware_mind.stage3b filled
"""
import json
import pathlib
import sys
from dataclasses import replace

import numpy as np
import torch
from torch import nn

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aware_mind import learn  # noqa: E402  (only to load a saved network)
from aware_mind.world import TRAIN, Valley  # noqa: E402

OUT = ROOT / "results" / "mind_stage3b"
CONF = json.loads((ROOT / "configs" / "mind_stage3b.json").read_text(encoding="utf-8"))
DEV = "cuda" if torch.cuda.is_available() else "cpu"
STILL = replace(TRAIN, changes=((1000, 1001),))  # no berry swap within a visit
T975_4 = 2.776445  # 97.5th centile of t with 4 degrees of freedom
FIELDS = ("region", "place", "visit", "t0", "t1", "t2", "berry", "outcome")


def reader_from(path):
    saved = torch.load(path, map_location=DEV, weights_only=True)
    assert saved["format"] == 1
    w, width, state = saved["weights"], saved["width"], saved["state"]
    trait = nn.Sequential(nn.Linear(8, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU())
    trust = nn.Linear(width, 1)
    out = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, state))
    for name, net in (("trait", trait), ("trust", trust), ("out", out)):
        net.load_state_dict({k.removeprefix(name + "."): v for k, v in w.items() if k.startswith(name + ".")})
        net.to(DEV).eval()

    @torch.no_grad()
    def read(shown):
        x = torch.tensor(shown).to(DEV)
        e = trait(x)
        share = trust(e)[..., 0].softmax(1)
        h = torch.tanh(out((share[..., None] * e).sum(1))) * (x.abs().sum((1, 2)) > 0)[:, None]
        return h[None], share.argmax(1).cpu().numpy()
    return read


def regions(base):
    """The scored regions of one network, drawn again in the same order from the same seed."""
    n, visited, new, later = CONF["regions"], CONF["visited"], CONF["new"], max(CONF["after_change"])
    g = torch.Generator().manual_seed(base)
    deciding = torch.randint(0, 3, (n,), generator=g).numpy()
    first = torch.randint(2, 4, (n,), generator=g).numpy()

    def lay(codes, firsts):
        codes = np.asarray(codes)
        rows = [dict(region=r, traits=[(int(c) >> i) & 1 for i in range(3)], visit=v) for r in range(n) for v, c in enumerate(codes[r])]
        for p in rows: p["good"] = int(firsts[p["region"]] if p["traits"][deciding[p["region"]]] == 0 else 5 - firsts[p["region"]])
        return rows

    old = lay(torch.randint(0, 8, (n, visited), generator=g), first)
    balanced = torch.arange(8).repeat(new // 8)
    never = lay(torch.stack([balanced[torch.randperm(new, generator=g)] for _ in range(n)]), first)
    after = lay(torch.randint(0, 8, (n, later), generator=g), 5 - first)
    for i, p in enumerate(old): p["place"] = i
    for i, p in enumerate(after): p["place"], p["visit"] = len(old) + i, p["visit"] + visited
    return deciding, old, never, after


@torch.no_grad()
def live(core, born, seed, h=None):
    """One visit to each place; `born` is the good berry there."""
    n = len(born)
    w = Valley(n, STILL, seed, DEV)
    obs = w.reset()
    w.good = torch.tensor(born, device=DEV)
    h = core.start(n, DEV) if h is None else h
    rng = torch.Generator(device=DEV).manual_seed(seed + 7)
    ate, r, done = [], [], False
    while not done:
        y, h = core(obs[:, None], h)
        a = torch.multinomial(core.act(y[:, 0]).softmax(-1), 1, generator=rng)[:, 0]
        obs, out, kind, done = w.step(a)
        ate.append(kind); r.append(out)
    return torch.stack(ate, 1).cpu().numpy(), torch.stack(r, 1).cpu().numpy()


def measures(lived, born):
    ate, r = lived
    meals = [np.nonzero(row)[0] for row in ate]
    who = [i for i in range(len(ate)) if len(meals[i])]
    return dict(first_meal_right=float(np.mean([ate[i, meals[i][0]] == born[i] for i in who])), ate=len(who) / len(ate),
                early=float(r[:, :CONF["early_steps"]].astype(np.float64).sum(1).mean()), energy=float(r.astype(np.float64).sum(1).mean()), places=len(ate))


def meals_from(where, lived):
    """One row for every meal of one visit to each place."""
    ate, r = lived
    return [(p["region"], p["place"], p["visit"], *p["traits"], int(ate[i, t]), float(r[i, t])) for i, p in enumerate(where) for t in np.nonzero(ate[i])[0]]


def saved_meals(path):
    d = torch.load(path, map_location="cpu", weights_only=True)
    assert d["format"] == 1
    return list(zip(*(d[k].tolist() for k in FIELDS)))


def counts(meals, half_life):
    n = CONF["regions"]
    latest = [0] * n
    for m in meals: latest[m[0]] = max(latest[m[0]], m[2])
    out = np.zeros((n, 3, 2, 4))
    for region, _, visit, t0, t1, t2, berry, outcome in meals:
        weight = 1. if half_life is None else .5 ** ((latest[region] - visit) / half_life)
        kind = (berry == 3) * 2 + (outcome < 0)
        for i, value in enumerate((t0, t1, t2)): out[region, i, value, kind] += weight
    return out.astype(np.float32)


def shown(table, where):
    """For each place and trait: net opinion and amount of evidence about each berry, for the place's value and then the other."""
    x = np.zeros((len(where), 3, 8), np.float32)
    for j, p in enumerate(where):
        for i, v in enumerate(p["traits"]):
            for at, value in ((0, v), (4, 1 - v)):
                c = table[p["region"], i, value]
                for berry in (0, 1):
                    fed, harmed = c[2 * berry], c[2 * berry + 1]
                    x[j, i, at + berry] = (fed - harmed) / (fed + harmed + np.float32(1))
                    x[j, i, at + 2 + berry] = np.log1p(fed + harmed) / np.float32(5)
    return x


def plain_rule(x, born):
    """No agent: the trait whose two values disagree most decides. Ties and silence count half."""
    right = []
    for j in range(len(x)):
        here = x[j, :, 0] - x[j, :, 1]
        other = x[j, :, 4] - x[j, :, 5]
        lean = here[np.argmax(np.abs(here - other))]
        right.append(.5 if lean == 0 else float((2 if lean > 0 else 3) == born[j]))
    return float(np.mean(right))


def shuffled(meals, seed):
    """Within a region, every place's meals are filed under the traits of the next place of one random cycle."""
    g = torch.Generator().manual_seed(seed)
    out = list(meals)
    for region in sorted({m[0] for m in meals}):
        names = sorted({m[1] for m in meals if m[0] == region})
        if len(names) < 2: continue
        order = [names[i] for i in torch.randperm(len(names), generator=g).tolist()]
        traits = {p: next(m[3:6] for m in meals if m[1] == p) for p in names}
        takes = {a: traits[b] for a, b in zip(order, order[1:] + order[:1])}
        for j, m in enumerate(meals):
            if m[0] == region: out[j] = (*m[:3], *takes[m[1]], *m[6:])
    return out


def figures(core, read, seed):
    base = CONF["test_seed"] + 10 * seed
    deciding, old, never, after = regions(base)
    born_old, born_new, born_after = (np.array([p["good"] for p in w]) for w in (old, never, after))
    first = live(core, born_old, base + 1)
    store = meals_from(old, first)
    changed = store + meals_from(after, live(core, born_after, base + 2))
    same = store == saved_meals(OUT / f"claims_{seed}.pt") and changed == saved_meals(OUT / f"claims_{seed}_changed.pt")

    def score(meals, half_life, born):
        x = shown(counts(meals, half_life), never)
        h, share = read(x)
        m = measures(live(core, born, base + 3, h=h), born)
        m["rule_of_thumb"] = plain_rule(x, born)
        return m, share

    half = CONF["half_life"]
    out = {"visited": measures(first, born_old)}
    out["true"], share = score(store, half, born_new)
    out["leaned_on_deciding_trait"] = float(np.mean([share[j] == deciding[p["region"]] for j, p in enumerate(never)]))
    out["empty"] = score([], half, born_new)[0]
    out["shuffled"] = score(shuffled(store, base), half, born_new)[0]
    flipped = 5 - born_new
    out["changed_after_0"] = score(store, half, flipped)[0]
    for k in CONF["after_change"]:
        then = [m for m in changed if m[2] < CONF["visited"] + k]
        out[f"changed_after_{k}"] = score(then, half, flipped)[0]
        out[f"changed_after_{k}_kept"] = score(then, None, flipped)[0]
    return out, same


def interval(x):
    x = np.array(x, float)
    half = T975_4 * x.std(ddof=1) / len(x) ** .5
    return x.mean(), x.mean() - half, x.mean() + half


def verdicts(R):
    g = CONF["criteria"]
    col = lambda name, key: np.array([r[name][key] for r in R])
    true = col("true", "first_meal_right").mean()
    v = {"T1": bool(true >= g["first_meal_right"])}
    for rule, name in (("T2", "empty"), ("T3", "shuffled")):
        v[rule] = bool(g["control_low"] <= col(name, "first_meal_right").mean() <= g["control_high"])
    v["T4"] = bool(interval(col("true", "early") - col("empty", "early"))[1] > 0)
    v["T5"] = bool(col(f"changed_after_{max(CONF['after_change'])}", "first_meal_right").mean() >= true - g["recovery_within"])
    return v


def main():
    global OUT
    if "--rehearsal" in sys.argv:  # the rehearsal's own small sizes and seeds
        OUT = pathlib.Path(sys.argv[sys.argv.index("--rehearsal") + 1])
        CONF.update(test_seed=990_000, regions=4)
    print(f"checking on {torch.cuda.get_device_name() if DEV == 'cuda' else 'processor'}, seeds {CONF['seeds']}", flush=True)
    mine, worst, where, different, total = [], 0., "", [], 0
    for seed in CONF["seeds"]:
        core, _ = learn.load(ROOT / CONF["network"].format(seed=seed), DEV)
        out, same = figures(core, reader_from(OUT / f"reader_{seed}.pt"), seed)
        saved = json.loads((OUT / f"seed_{seed}.json").read_text())
        if not same: different.append(f"{seed}: the visits lived again do not give the saved claims")
        for name, v in out.items():
            for key, x in (v.items() if isinstance(v, dict) else [(None, v)]):
                y = saved[name][key] if key else saved[name]
                total += 1
                d = abs(x - y)
                if d > worst: worst, where = d, f"seed {seed} {name} {key}"
                if d > (.01 if key in ("early", "energy") else 1e-3): different.append(f"{seed} {name} {key}: {x} against {y}")
        mine.append(out)
        print(f"seed {seed}: first meal right at new places {out['true']['first_meal_right']:.1%} true, {out['empty']['first_meal_right']:.1%} empty, {out['shuffled']['first_meal_right']:.1%} shuffled; claims as saved: {same}", flush=True)
    v = verdicts(mine)
    summary = OUT / "summary.json"
    if summary.exists():
        theirs = {x["id"].split()[0]: x["result"] == "pass" for x in json.loads(summary.read_text())["criteria"]}
        for rule, ok in v.items():
            if theirs[rule] != ok: different.append(f"{rule}: {ok} here, {theirs[rule]} in the summary")
    (OUT / "verify.json").write_text(json.dumps(dict(device=DEV, figures=total, largest_difference=worst, where=where, different=different, rules=v), indent=1))
    print(f"{total} figures compared, largest difference {worst:.2g} {where}")
    print("rules T1 to T5: " + ", ".join(f"{k} {'pass' if ok else 'fail'}" for k, ok in v.items()))
    print(f"{len(different)} differences" + "".join(f"\n  {x}" for x in different[:20]))
    raise SystemExit(bool(different))


if __name__ == "__main__": main()
