"""Stage 3a: do meals stored by place help on the next visit? One reader is trained for each frozen version-B network, then judged
by docs/mind/STAGE3.md and configs/mind_stage3.json.

    python -m aware_mind.stage3              run or resume everything, then report
    python -m aware_mind.stage3 --report     recompute the summary from saved results
    python -m aware_mind.stage3 --reload     recompute the visits from the saved stores and readers (a fresh process: the restart test)
    python -m aware_mind.stage3 --rehearse   a tiny pass through the whole path in a scratch folder, to find crashes before the real one
"""
import argparse
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch

from . import learn
from .memory import K, Reader, Store, knows, load_reader, save_reader
from .stage1 import interval
from .world import TRAIN, Places

ROOT = pathlib.Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "mind_stage3.json"
CONDITIONS = ("true", "empty", "shuffled")
FILES = ("configs/mind_stage3.json", *(f"aware_mind/{f}.py" for f in ("world", "core", "learn", "memory", "stage3")))


def digest(f): return hashlib.sha256((ROOT / f).read_bytes().replace(bytes([13, 10]), bytes([10]))).hexdigest()[:12]


def card_is_free(say, most_used_mb=4000, most_busy=50):
    """So as not to compete with another experiment on the same card."""
    try:
        q = subprocess.run(["nvidia-smi", f"--id={os.environ.get('CUDA_VISIBLE_DEVICES') or 0}", "--query-gpu=name,utilization.gpu,memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True).stdout.strip()
        name, busy, used = (x.strip() for x in q.split(","))
        say(f"card before starting: {name}, {busy}% busy, {used} MB in use")
        return int(busy) <= most_busy and int(used) <= most_used_mb
    except (OSError, ValueError, subprocess.CalledProcessError) as e:
        say(f"could not read the card's load: {e}")
        return True


def from_meals(k=K):
    """The reader's input: the latest meals of each place on the first visit, read back through a store."""
    def feed(seen, born):
        places, store = torch.arange(len(born)), Store()
        store.add(places, seen, 1)
        return store.recent(places, k).to(born.device)
    return feed


def train_reader(core, reader, feed, seed, device="cpu", updates=300, worlds=256, hp=None, log=None):
    """Only the reader learns. Each update: a first visit with a blank state, then a second visit to the same places that starts from
    what the reader makes of `feed`. Losses and settings are those of version B. The core's weights never change."""
    hp = {**learn.HYPER, "balance_meals": True, **(hp or {})}
    torch.manual_seed(seed)
    core.requires_grad_(False).train()  # a GPU passes gradients back through a GRU only in training mode; nothing in the core is updated
    first, second = Places(worlds, TRAIN, 30_000 + seed, device), Places(worlds, TRAIN, 40_000 + seed, device)
    rng = torch.Generator(device=device).manual_seed(50_000 + seed)
    opt, hist, t0 = torch.optim.Adam(reader.parameters(), lr=hp["lr"], eps=1e-5), [], time.time()
    for u in range(updates):
        for g in opt.param_groups: g["lr"] = hp["lr"] * (1 - .9 * u / updates)
        seen = learn.live(core, first, rng=rng)
        second.born = first.good.clone()
        x = feed(seen, second.born)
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
            for i in torch.randperm(worlds, generator=rng, device=device).chunk(hp["parts"]):
                total, _ = learn.losses(core, {k: v[i] for k, v in B.items()}, (1., 1.), hp, h=reader(x[i]))
                opt.zero_grad(); total.backward()
                torch.nn.utils.clip_grad_norm_(reader.parameters(), hp["max_grad"])
                opt.step()
        m = measures(B, 50)
        rec = dict(update=u + 1, first_meal_right=m["first_meal_right"], early=m["early"], energy=m["energy"], seconds=round(time.time() - t0, 1))
        hist.append(rec)
        if log: log(rec)
    core.eval()
    return reader.eval(), hist


def measures(lived, early, keep=None):
    """Figures for one visit. `keep` leaves out places for which the condition could not be set up."""
    L = lived if keep is None else {k: v[keep] for k, v in lived.items()}
    meal = L["ate"] > 0
    ate, when, row = meal.any(1), meal.float().argmax(1), torch.arange(len(meal), device=meal.device)
    right = (L["ate"][row, when] == L["good"][row, when])[ate]
    return dict(first_meal_right=float(right.float().mean()), ate=float(ate.float().mean()), first_meal_before_change=float((when[ate] < TRAIN.changes[0][0]).float().mean()), early=float(L["r"][:, :early].sum(1).mean()), energy=float(L["r"].sum(1).mean()), places=int(len(meal)))


def visit(core, n, seed, device, born=None, h=None):
    """One visit to n places. The same seed gives the same layouts, whatever the starting state."""
    w = Places(n, TRAIN, seed, device)
    if born is not None: w.born = born.clone()  # applied when the life is started
    lived = learn.live(core, w, rng=torch.Generator(device=device).manual_seed(seed + 7), h=h)
    return lived, w.good.clone()


def recall(core, reader, store, born, seed, device, c):
    """A visit that starts from what the reader makes of the store."""
    meals = store.recent(torch.arange(len(born)), reader.k).to(device)
    with torch.no_grad(): h = reader(meals)
    lived, after = visit(core, len(born), seed, device, born=born, h=h)
    return lived, after, meals


@torch.no_grad()
def judge(core, reader, seed, c, device, store=None):
    """Every visit for one network. With `store` given (read from disk), the first visit is not lived again."""
    n, base, early = c["places"], c["test_seed"] + 10 * seed, c["early_steps"]
    places = torch.arange(n)
    first, born = visit(core, n, base + 1, device)
    fresh = Store(); fresh.add(places, first, 1)
    store = store or fresh
    out = {}
    for name, s in (("true", store), ("empty", Store()), ("shuffled", store.shuffled(seed))):
        lived, _, meals = recall(core, reader, s, born, base + 2, device, c)
        out[name] = measures(lived, early)
        if name == "true":
            said = knows(meals)
            out["store_alone"] = float((said == born)[said > 0].float().mean())
    out["first_visit"] = measures(first, early)
    # the place changes while the agent is away: the store is out of date at the next visit and has caught up at the one after
    changed = 5 - born
    stale, after, _ = recall(core, reader, store, changed, base + 3, device, c)
    updated = Store(dict(store.rows)); updated.add(places, stale, 2)
    out["changed_stale"] = measures(stale, early)
    out["changed_updated"] = measures(recall(core, reader, updated, after, base + 4, device, c)[0], early)
    # other places are visited and stored in between; a store filed by place with no size limit should not be affected
    others, _ = visit(core, c["other_places"], base + 5, device)
    crowded = Store(dict(store.rows)); crowded.add(torch.arange(n, n + c["other_places"]), others, 2)
    out["crowded"] = measures(recall(core, reader, crowded, born, base + 2, device, c)[0], early)
    return out, store


def one(c, out, dev, say, seed):
    """Train one reader, then every visit. Skipped if its result is already saved."""
    f = out / f"seed_{seed}.json"
    if f.exists(): return
    t = time.time()
    core, _ = learn.load(ROOT / c["network"].format(seed=seed), dev)
    before = {k: v.clone() for k, v in core.state_dict().items()}
    torch.manual_seed(seed)
    reader = Reader(c["meals_shown"], state=core.size).to(dev)
    reader, hist = train_reader(core, reader, from_meals(reader.k), seed, dev, c["updates"], c["worlds"], log=lambda r: r["update"] % 25 == 0 and say(f"seed {seed}: update {r['update']}, first meal right {r['first_meal_right']:.0%}, early energy {r['early']:.2f}, energy {r['energy']:.1f}"))
    if any(not torch.equal(v, before[k]) for k, v in core.state_dict().items()): raise RuntimeError("the frozen core changed")
    save_reader(out / f"reader_{seed}.pt", reader, dict(seed=seed, updates=c["updates"]))
    result, store = judge(core, reader, seed, c, dev)
    store.save(out / f"store_{seed}.pt")
    f.write_text(json.dumps(dict(seed=seed, device=str(dev), history=hist, meals_stored=len(store), **result)))
    say(f"seed {seed} done in {(time.time() - t) / 60:.1f} min: first meal right {result['true']['first_meal_right']:.1%} with the store, {result['empty']['first_meal_right']:.1%} empty, {result['shuffled']['first_meal_right']:.1%} shuffled")


def reload(c, out, dev, say):
    """Run in a new process: everything is read back from disk and every visit lived again."""
    D = {}
    for seed in c["seeds"]:
        core, _ = learn.load(ROOT / c["network"].format(seed=seed), dev)
        reader, _ = load_reader(out / f"reader_{seed}.pt", dev)
        result, _ = judge(core, reader, seed, c, dev, store=Store.load(out / f"store_{seed}.pt"))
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
    add("S1 first meal right, true store", show(q), q["mean"] >= g["first_meal_right"] and q["low"] > g["first_meal_right_lower_limit"])
    for i, name in (("S2 first meal right, empty store", "empty"), ("S3 first meal right, shuffled store", "shuffled")):
        q = interval(get(name, "first_meal_right"))
        add(i, show(q), g["control_low"] <= q["mean"] <= g["control_high"])
    q = interval(get("true", "early") - get("empty", "early")); add("S4 early energy, true minus empty", show(q, False), q["low"] > 0)
    q = interval(get("true", "energy") - get("empty", "energy")); add("S5 whole-life energy, true minus empty", show(q, False), q["mean"] >= 0)
    r = out / "reload.json"
    worst = max(x["largest_difference"] for x in json.loads(r.read_text()).values()) if r.exists() else None
    add("S6 identical after restart", "not run" if worst is None else f"largest difference {worst:.2g}", worst is not None and worst <= g["identical_within"])
    names = ("true", "empty", "shuffled", "first_visit", "changed_stale", "changed_updated", "crowded")
    D = dict(criteria=rows, passed=all(x["result"] == "pass" for x in rows), measures={n: {k: interval(get(n, k)) for k in ("first_meal_right", "ate", "first_meal_before_change", "early", "energy")} for n in names}, store_alone=interval(np.array([r["store_alone"] for r in R], float)), devices=sorted({r["device"] for r in R}))
    (out / "summary.json").write_text(json.dumps(D, indent=1))
    return D


def show(D, say):
    for h in D["criteria"]: say(f"{h['id']}: {h['result'].upper()} {h['found']}")
    for n, m in D["measures"].items(): say(f"{n}: first meal right {m['first_meal_right']['mean']:.1%}, early energy {m['early']['mean']:.2f}, energy {m['energy']['mean']:.1f}")
    say(f"the store's latest meal alone names the good berry in {D['store_alone']['mean']:.1%} of places")
    say(f"all criteria passed: {D['passed']}")


def main():
    a = argparse.ArgumentParser()
    for x in ("--report", "--reload", "--rehearse"): a.add_argument(x, action="store_true")
    a.add_argument("--folder")  # used by the rehearsal's own restart test
    a = a.parse_args()
    c = json.loads(CONFIG.read_text(encoding="utf-8"))
    out = ROOT / "results" / "mind_stage3"
    if a.rehearse or a.folder:  # other seeds for the lives, so that nothing is learned about the scored ones
        out = pathlib.Path(a.folder or tempfile.mkdtemp())
        c.update(test_seed=990_000, places=64, updates=2, worlds=8, other_places=10)
    out.mkdir(parents=True, exist_ok=True)
    def say(x):
        line = f"{time.strftime('%H:%M:%S')} {x}"; print(line, flush=True)
        with open(out / "log.txt", "a", encoding="utf8") as f: f.write(line + "\n")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if a.report: return show(report(c, out), say)
    if a.reload: reload(c, out, dev, say); return
    if dev == "cuda" and not card_is_free(say): return say("the card is busy: nothing was started")
    say(f"stage 3a{' rehearsal' if a.rehearse else ''} on {torch.cuda.get_device_name() if dev == 'cuda' else 'processor'}, torch {torch.__version__}; files {[(f, digest(f)) for f in FILES]}")
    for seed in c["seeds"]: one(c, out, dev, say, seed)
    subprocess.run([sys.executable, "-m", "aware_mind.stage3", "--reload", *(["--folder", str(out)] if a.rehearse else [])], cwd=ROOT, check=True)
    show(report(c, out), say)
    say("rehearsal finished" if a.rehearse else "stage 3a finished")


if __name__ == "__main__": main()
