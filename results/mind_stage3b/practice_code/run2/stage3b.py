"""Stage 3b: can facts about traits, learned at some places, help at places never visited? One reader is trained for each frozen
version-B network, then judged by docs/mind/STAGE3B.md and configs/mind_stage3b.json.

    python -m aware_mind.stage3b              run or resume everything, then report
    python -m aware_mind.stage3b --report     recompute the summary from saved results
    python -m aware_mind.stage3b --reload     recompute the scored visits from the saved claims and readers (a fresh process: the restart test)
    python -m aware_mind.stage3b --rehearse   a tiny pass through the whole path in a scratch folder, to find crashes before the real one
"""
import argparse
import json
import pathlib
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch

from . import learn
from .semantic import NO_SWAP, ClaimReader, Claims, evidence, load_reader, places, rule_of_thumb, rules, save_reader, swapped
from .stage1 import interval
from .stage3 import card_is_free, digest, measures
from .world import Places

ROOT = pathlib.Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "mind_stage3b.json"
FILES = ("configs/mind_stage3b.json", *(f"aware_mind/{f}.py" for f in ("world", "core", "learn", "semantic", "stage3", "stage3b")))


def figures(lived, early):
    m = measures(lived, early)
    del m["first_meal_before_change"]  # nothing changes during a visit here
    return m


def visit(core, born, seed, device, h=None):
    """One visit to each place. The same seed gives the same layouts, whatever the starting state."""
    w = Places(len(born), NO_SWAP, seed, device)
    w.born = born.to(device)
    return learn.live(core, w, rng=torch.Generator(device=device).manual_seed(seed + 7), h=h)


def practice(rule, c, made):
    """The visits that fill one practice store. Every region has its visited places, then between none and as many further visits
    as the longest change test. In some regions the rule has changed before the further visits, so that the reader practises on
    claims that disagree with each other. Returns the places to visit, the visit number each region's store stops before, and the
    rule that holds now."""
    n, extra = len(rule["trait"]), max(c["after_change"])
    changed = torch.rand(n, generator=made) < c["practice_changed_share"]
    now = dict(trait=rule["trait"], first=torch.where(changed, 5 - rule["first"], rule["first"]))
    old, further = places(rule, c["visited"], made), places(now, extra, made)
    further["visit"] = further["visit"] + c["visited"]
    further["place"] = further["place"] + len(old["place"])
    shown = torch.randint(0, extra + 1, (n,), generator=made)
    shown = torch.where(changed, shown.clamp(min=1), shown)  # a change with no visit since could not be known
    return {k: torch.cat([old[k], further[k]]) for k in old}, c["visited"] + shown, now


def train_reader(core, reader, seed, c, device="cpu", updates=300, worlds=256, hp=None, log=None):
    """Only the reader learns. Each update: new regions; blank-state visits that fill a store (see `practice`); then visits to
    other places of the same regions that start from what the reader makes of the claims. Losses and settings are those of
    version B."""
    hp = {**learn.HYPER, "balance_meals": True, **(hp or {})}
    torch.manual_seed(seed)
    core.requires_grad_(False).train()  # a GPU passes gradients back through a GRU only in training mode; nothing in the core is updated
    n = max(1, worlds // c["visited"])
    made = torch.Generator().manual_seed(60_000 + seed)
    rng = torch.Generator(device=device).manual_seed(50_000 + seed)
    first, second = Places(n * (c["visited"] + max(c["after_change"])), NO_SWAP, 30_000 + seed, device), Places(n * c["new"], NO_SWAP, 40_000 + seed, device)
    opt, hist, t0 = torch.optim.Adam(reader.parameters(), lr=hp["lr"], eps=1e-5), [], time.time()
    for u in range(updates):
        for g in opt.param_groups: g["lr"] = hp["lr"] * (1 - .9 * u / updates)
        rule = rules(n, made)
        where, until, now = practice(rule, c, made)
        new = places(now, c["new"], made, balanced=True)
        first.born, second.born = where["good"].to(device), new["good"].to(device)
        store = Claims(); store.add(where, learn.live(core, first, rng=rng))
        keep = store.rows["visit"] < until[store.rows["region"]]
        store = Claims({k: v[keep] for k, v in store.rows.items()})
        x = evidence(store.counts(n, c["half_life"]), new["region"], new["traits"]).to(device)
        with torch.no_grad(): h = reader(x)
        B = learn.live(core, second, rng=rng, h=h)
        T = B["r"].shape[1]
        adv, last = torch.zeros_like(B["r"]), 0.
        for t in reversed(range(T)):
            nv = B["val"][:, t + 1] if t + 1 < T else 0.
            last = B["r"][:, t] + hp["gamma"] * nv - B["val"][:, t] + hp["gamma"] * hp["lam"] * last
            adv[:, t] = last
        B["ret"] = adv + B["val"]
        B["adv"] = (adv - adv.mean()) / (adv.std() + 1e-8)
        for _ in range(hp["epochs"]):
            for i in torch.randperm(len(x), generator=rng, device=device).chunk(hp["parts"]):
                total, _ = learn.losses(core, {k: v[i] for k, v in B.items()}, (1., 1.), hp, h=reader(x[i]))
                opt.zero_grad(); total.backward()
                torch.nn.utils.clip_grad_norm_(reader.parameters(), hp["max_grad"])
                opt.step()
        m = figures(B, c["early_steps"])
        rec = dict(update=u + 1, first_meal_right=m["first_meal_right"], early=m["early"], energy=m["energy"], seconds=round(time.time() - t0, 1))
        hist.append(rec)
        if log: log(rec)
    core.eval()
    return reader.eval(), hist


def regions_for(seed, c):
    """The scored regions of one network: their rules, the places visited, the places never visited, and the visits after the change."""
    base = c["test_seed"] + 10 * seed
    made = torch.Generator().manual_seed(base)
    rule = rules(c["regions"], made)
    old, new = places(rule, c["visited"], made), places(rule, c["new"], made, balanced=True)
    later = places(swapped(rule), max(c["after_change"]), made)
    later["visit"] = later["visit"] + c["visited"]
    later["place"] = later["place"] + len(old["place"])
    return base, rule, old, new, later


def gather(core, seed, c, device):
    """The visits that fill the store: to the visited places, and then to further places after the rule has changed."""
    base, _, old, _, later = regions_for(seed, c)
    lived = visit(core, old["good"], base + 1, device)
    store = Claims(); store.add(old, lived)
    changed = Claims(dict(store.rows)); changed.add(later, visit(core, later["good"], base + 2, device))
    return store, changed, figures(lived, c["early_steps"])


@torch.no_grad()
def judge(core, reader, seed, c, device, store, changed):
    """Every scored visit for one network, from what is in the two stores."""
    base, rule, _, new, _ = regions_for(seed, c)
    n, half, early = c["regions"], c["half_life"], c["early_steps"]
    flipped = swapped(rule)
    goods = dict(before=new["good"], after=5 - new["good"])

    def score(claims, half_life, born):
        x = evidence(claims.counts(n, half_life), new["region"], new["traits"]).to(device)
        out = figures(visit(core, born, base + 3, device, h=reader(x)), early)
        said = rule_of_thumb(x).cpu()
        out["rule_of_thumb"] = float(torch.where(said == 0, .5, (said == born).float()).mean())
        return out, x

    out = {}
    out["true"], x = score(store, half, goods["before"])
    out["leaned_on_deciding_trait"] = float((reader.leaned(x).argmax(1).cpu() == rule["trait"][new["region"]]).float().mean())
    empty, _ = score(Claims(), half, goods["before"])
    out["empty"] = empty
    out["shuffled"], _ = score(store.shuffled(base), half, goods["before"])
    assert torch.equal(flipped["trait"], rule["trait"])
    out["changed_after_0"], _ = score(store, half, goods["after"])
    for k in c["after_change"]:
        claims = changed.before(c["visited"] + k)
        out[f"changed_after_{k}"], _ = score(claims, half, goods["after"])
        out[f"changed_after_{k}_kept"], _ = score(claims, None, goods["after"])
    return out


def one(c, out, dev, say, seed):
    """Train one reader, then every visit. Skipped if its result is already saved."""
    f = out / f"seed_{seed}.json"
    if f.exists(): return
    t = time.time()
    core, _ = learn.load(ROOT / c["network"].format(seed=seed), dev)
    before = {k: v.clone() for k, v in core.state_dict().items()}
    torch.manual_seed(seed)
    reader = ClaimReader(state=core.size).to(dev)
    reader, hist = train_reader(core, reader, seed, c, dev, c["updates"], c["worlds"], log=lambda r: r["update"] % 25 == 0 and say(f"seed {seed}: update {r['update']}, first meal right {r['first_meal_right']:.0%}, early energy {r['early']:.2f}, energy {r['energy']:.1f}"))
    if any(not torch.equal(v, before[k]) for k, v in core.state_dict().items()): raise RuntimeError("the frozen core changed")
    save_reader(out / f"reader_{seed}.pt", reader, dict(seed=seed, updates=c["updates"]))
    store, changed, visited = gather(core, seed, c, dev)
    store.save(out / f"claims_{seed}.pt"); changed.save(out / f"claims_{seed}_changed.pt")
    result = judge(core, reader, seed, c, dev, store, changed)
    f.write_text(json.dumps(dict(seed=seed, device=str(dev), history=hist, meals_stored=len(store), visited=visited, **result)))
    say(f"seed {seed} done in {(time.time() - t) / 60:.1f} min: first meal right at new places {result['true']['first_meal_right']:.1%} with claims, {result['empty']['first_meal_right']:.1%} empty, {result['shuffled']['first_meal_right']:.1%} shuffled, {result['changed_after_16']['first_meal_right']:.1%} 16 visits after the change")


def reload(c, out, dev, say):
    """Run in a new process: claims and readers are read back from disk and every scored visit is lived again."""
    D = {}
    for seed in c["seeds"]:
        core, _ = learn.load(ROOT / c["network"].format(seed=seed), dev)
        reader, _ = load_reader(out / f"reader_{seed}.pt", dev)
        result = judge(core, reader, seed, c, dev, Claims.load(out / f"claims_{seed}.pt"), Claims.load(out / f"claims_{seed}_changed.pt"))
        saved = json.loads((out / f"seed_{seed}.json").read_text())
        gaps = [abs(v[k] - saved[name][k]) if isinstance(v, dict) else abs(v - saved[name]) for name, v in result.items() for k in (v if isinstance(v, dict) else [None])]
        D[str(seed)] = dict(figures=len(gaps), largest_difference=max(gaps))
        say(f"seed {seed} reloaded: {len(gaps)} figures, largest difference {max(gaps):.2g}")
    (out / "reload.json").write_text(json.dumps(D, indent=1))
    return D


def report(c, out):
    g, seeds = c["criteria"], c["seeds"]
    R = [json.loads((out / f"seed_{s}.json").read_text()) for s in seeds]
    get = lambda name, k: np.array([r[name][k] for r in R], float)
    rows = []
    def add(i, found, ok): rows.append(dict(id=i, found=found, result="pass" if ok else "fail"))
    show = lambda q, pct=True: f"{q['mean']:.1%} [{q['low']:.1%}, {q['high']:.1%}]" if pct else f"{q['mean']:+.2f} [{q['low']:+.2f}, {q['high']:+.2f}]"
    q = interval(get("true", "first_meal_right"))
    add("T1 first meal right at new places, true claims", show(q), q["mean"] >= g["first_meal_right"])
    for i, name in (("T2 first meal right, empty claims", "empty"), ("T3 first meal right, trait-shuffled claims", "shuffled")):
        q = interval(get(name, "first_meal_right"))
        add(i, show(q), g["control_low"] <= q["mean"] <= g["control_high"])
    q = interval(get("true", "early") - get("empty", "early")); add("T4 early energy, true minus empty", show(q, False), q["low"] > 0)
    last = max(c["after_change"])
    before, after = interval(get("true", "first_meal_right")), interval(get(f"changed_after_{last}", "first_meal_right"))
    add(f"T5 first meal right {last} visits after the rule changes", f"{show(after)} against {before['mean']:.1%} before", after["mean"] >= before["mean"] - g["recovery_within"])
    r = out / "reload.json"
    worst = max(x["largest_difference"] for x in json.loads(r.read_text()).values()) if r.exists() else None
    add("T6 identical after restart", "not run" if worst is None else f"largest difference {worst:.2g}", worst is not None and worst <= g["identical_within"])
    names = [n for n, v in R[0].items() if isinstance(v, dict) and "first_meal_right" in v]
    D = dict(criteria=rows, passed=all(x["result"] == "pass" for x in rows), measures={n: {k: interval(get(n, k)) for k in R[0][n]} for n in names}, leaned_on_deciding_trait=interval(np.array([r["leaned_on_deciding_trait"] for r in R], float)), devices=sorted({r["device"] for r in R}))
    (out / "summary.json").write_text(json.dumps(D, indent=1))
    return D


def show(D, say):
    for h in D["criteria"]: say(f"{h['id']}: {h['result'].upper()} {h['found']}")
    for n, m in D["measures"].items(): say(f"{n}: first meal right {m['first_meal_right']['mean']:.1%}, early energy {m['early']['mean']:.2f}, energy {m['energy']['mean']:.1f}" + (f", rule of thumb {m['rule_of_thumb']['mean']:.1%}" if "rule_of_thumb" in m else ""))
    say(f"the reader leaned most on the deciding trait at {D['leaned_on_deciding_trait']['mean']:.1%} of new places")
    say(f"all criteria passed: {D['passed']}")


def main():
    a = argparse.ArgumentParser()
    for x in ("--report", "--reload", "--rehearse"): a.add_argument(x, action="store_true")
    a.add_argument("--folder")  # used by the rehearsal's own restart test
    a = a.parse_args()
    c = json.loads(CONFIG.read_text(encoding="utf-8"))
    out = ROOT / "results" / "mind_stage3b"
    if a.rehearse or a.folder:  # other seeds for the regions, so that nothing is learned about the scored ones
        out = pathlib.Path(a.folder or tempfile.mkdtemp())
        c.update(test_seed=990_000, regions=4, updates=2, worlds=32)
    out.mkdir(parents=True, exist_ok=True)
    def say(x):
        line = f"{time.strftime('%H:%M:%S')} {x}"; print(line, flush=True)
        with open(out / "log.txt", "a", encoding="utf8") as f: f.write(line + "\n")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if a.report: return show(report(c, out), say)
    if a.reload: reload(c, out, dev, say); return
    if dev == "cuda" and not card_is_free(say): return say("the card is busy: nothing was started")
    say(f"stage 3b{' rehearsal' if a.rehearse else ''} on {torch.cuda.get_device_name() if dev == 'cuda' else 'processor'}, torch {torch.__version__}; files {[(f, digest(f)) for f in FILES]}")
    for seed in c["seeds"]: one(c, out, dev, say, seed)
    subprocess.run([sys.executable, "-m", "aware_mind.stage3b", "--reload", *(["--folder", str(out)] if a.rehearse else [])], cwd=ROOT, check=True)
    show(report(c, out), say)
    say("rehearsal finished" if a.rehearse else "stage 3b finished")


if __name__ == "__main__": main()
