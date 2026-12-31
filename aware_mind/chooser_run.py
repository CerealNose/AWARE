"""Places that break their region's rule, and a chooser that goes by whether a place agreed with its region last time. Judged by
docs/mind/CHOOSER.md and configs/mind_chooser.json. Only the saved networks of stages 1b, 3a and 3b are used: nothing is trained.

A second study (docs/mind/CHOOSER2.md, configs/mind_chooser2.json) runs the same comparisons with the facts reader that stage 3g
retrained on odd places. "today" then keeps the earlier reader, and one further comparison, with no pass mark, gives today's
chooser the new one. With the first configuration everything here behaves as before.

    python -m aware_mind.chooser_run              the scored round: run or resume, restart check, report
    python -m aware_mind.chooser_run --practice   the same on other lives, before the rules are published
    python -m aware_mind.chooser_run --rehearse   a tiny pass through the whole path in a scratch folder, to find crashes
    python -m aware_mind.chooser_run --report     recompute the summary from saved results
    python -m aware_mind.chooser_run --config configs/mind_chooser2.json ...   the second study, with any of the above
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
from .memory import load_reader
from .semantic import load_reader as load_fact_reader
from .stage1 import interval
from .stage3 import card_is_free, digest
from .together import BLANK, FACTS, PLACE, REVERSED, SCORED, WARM, Copies, Memory, Recall, journey

ROOT = pathlib.Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "mind_chooser.json"
MODULES = ("world", "core", "learn", "memory", "semantic", "together", "chooser_run")
# how each comparison chooses: which rule, whether it may use the place's meals and the region's facts, and whether what it reads is wrong
ARMS = dict(both=("new", True, True, False), today=("today", True, True, False), facts=("new", False, True, False),
            place=("new", True, False, False), none=("new", False, False, False), wrong=("new", True, True, True))
KEPT = ("ate", "right", "early", "energy", "route", "says")
BLOCK = 4  # visits to a region, for the curves after the reversal


def arms_of(c):
    """The comparisons a configuration calls for. A retrained facts reader adds today's chooser reading it."""
    if not c.get("earlier_fact_reader"): return ARMS
    return dict(ARMS, today_new_reader=("today_new_reader", True, True, False))


def networks(c, seed, device):
    core, _ = learn.load(ROOT / c["network"].format(seed=seed), device)
    place, _ = load_reader(ROOT / c["place_reader"].format(seed=seed), device)
    facts, _ = load_fact_reader(ROOT / c["fact_reader"].format(seed=seed), device)
    recalls = dict(new=Recall(place, facts, c["half_life"], by_agreement=True), today=Recall(place, facts, c["today_half_life"]))
    if c.get("earlier_fact_reader"):
        earlier, _ = load_fact_reader(ROOT / c["earlier_fact_reader"].format(seed=seed), device)
        recalls.update(today=Recall(place, earlier, c["today_half_life"]), today_new_reader=Recall(place, facts, c["today_half_life"]))
    return core, recalls


def memories(c): return [Memory(c["individuals"] * c["regions"]) for _ in arms_of(c)]


@torch.no_grad()
def live(core, recalls, mem, j, v, c, seed, device):
    """Visit number v for every individual, once for each comparison, on the same starting layouts."""
    n, starts, arms = c["individuals"], [], arms_of(c)
    for (rule, use_place, use_facts, wrong), m in zip(arms.values(), mem):
        starts.append(recalls[rule].start(m, j["place"][v], j["region"][v], j["traits"][v], use_place=use_place, use_facts=use_facts, meals_from=j["other_place"][v] if wrong else None))
    world = Copies(j["good"][v], len(arms), seed + v, device)
    lived = learn.live(core, world, rng=torch.Generator(device=device).manual_seed(seed + v + 500_000), h=torch.cat([h for h, _, _ in starts], 1))
    ate, r = lived["ate"].cpu(), lived["r"].cpu()
    meal = ate > 0
    first = ate[torch.arange(len(ate)), meal.float().argmax(1)]
    for a, ((arm, (_, _, _, wrong)), m) in enumerate(zip(arms.items(), mem)):
        if arm == "none": continue
        where = dict(place=j["place"][v], region=j["region"][v], visit=j["region_visit"][v], traits=j["wrong_traits"][v] if wrong else j["traits"][v])
        m.add(where, dict(ate=ate[a * n:(a + 1) * n], r=r[a * n:(a + 1) * n]), v)
    shape = lambda x: x.reshape(len(arms), n)
    return dict(ate=shape(meal.any(1)), right=shape(meal.any(1) & (first == j["good"][v].repeat(len(arms)))), early=shape(r[:, :c["early_steps"]].sum(1)), energy=shape(r.sum(1)),
                route=torch.stack([route for _, route, _ in starts]), says=torch.stack([says for _, _, says in starts]))


def walk(core, recalls, mem, j, visits, c, seed, device):
    """Records as (comparisons, visits, individuals)."""
    rows = [live(core, recalls, mem, j, v, c, seed, device) for v in visits]
    return {k: torch.stack([x[k] for x in rows], 1) for k in KEPT}


def parts(j):
    """The visit numbers before the reversal, and after it. Every individual changes phase at the same visit."""
    phase = j["phase"][:, 0]
    return (phase != REVERSED).nonzero()[:, 0].tolist(), (phase == REVERSED).nonzero()[:, 0].tolist()


def share(hit, among): return float(hit[among].float().mean()) if among.any() else None


def kinds_of(j):
    """The visits each figure is about. "new" means new places that follow their region's rule: nothing can foretell an odd one."""
    scored, back, odd = j["phase"] == SCORED, j["returned"], j["odd"]
    return dict(returns=scored & back, new=scored & ~back & ~odd, returns_odd=scored & back & odd, returns_usual=scored & back & ~odd, new_odd=scored & ~back & odd, all=scored)


def figures(rec, j, c):
    phase, back, visit, good, odd = j["phase"], j["returned"], j["region_visit"], j["good"], j["odd"]
    start_after = c["warmup"] + c["new"] + c["returns"]  # how often a region had been visited when its rule was reversed
    kinds, arms = kinds_of(j), arms_of(c)
    out = dict(kinds={}, plain_rule={}, warm={}, after_reversal={}, route={})
    for a, arm in enumerate(arms):
        ate, right = rec["ate"][a], rec["right"][a]
        out["kinds"][arm] = {k: dict(first_meal_right=share(right, m & ate), ate=share(ate, m), early=float(rec["early"][a][m].mean()), energy=float(rec["energy"][a][m].mean()), visits=int(m.sum())) for k, m in kinds.items()}
        out["warm"][arm] = [share(right, (phase == WARM) & (visit == i) & ate) for i in range(c["warmup"])]
        since = visit - start_after
        after = c["after_new"] + c["after_returns"]
        curves = dict(returns=back, returns_odd=back & odd, returns_usual=back & ~odd, new=~back & ~odd)
        out["after_reversal"][arm] = {k: [share(right, (phase == REVERSED) & m & (since >= lo) & (since < lo + BLOCK) & ate) for lo in range(0, after, BLOCK)] for k, m in curves.items()}
    both = list(arms).index("both")
    for k, m in kinds.items():
        says = rec["says"][both]
        out["plain_rule"][k] = dict(right=share(says == good, m & (says > 0)), says_something=share(says > 0, m))
        out["route"][k] = {name: share(rec["route"][both] == code, m) for name, code in (("blank", BLANK), ("place", PLACE), ("facts", FACTS))}
    return out


def one(c, out, device, say, seed):
    f = out / f"seed_{seed}.json"
    if f.exists(): return
    t = time.time()
    core, recalls = networks(c, seed, device)
    base = c["test_seed"] + 1000 * seed
    j = journey(c["individuals"], c, base)
    before, after = parts(j)
    mem = memories(c)
    first = walk(core, recalls, mem, j, before, c, base, device)
    torch.save([m.data() for m in mem], out / f"memory_{seed}.pt")  # what is remembered when the rules are reversed
    second = walk(core, recalls, mem, j, after, c, base, device)
    rec = {k: torch.cat([first[k], second[k]], 1) for k in KEPT}
    torch.save(rec, out / f"records_{seed}.pt")
    result = figures(rec, j, c)
    f.write_text(json.dumps(dict(seed=seed, device=str(device), meals_stored=len(mem[0].store), **result), indent=1))
    k = result["kinds"]
    say(f"seed {seed} done in {(time.time() - t) / 60:.1f} min: first meal right with both memories {k['both']['returns']['first_meal_right']:.1%} on returns, {k['both']['new']['first_meal_right']:.1%} at new places; facts only {k['facts']['returns']['first_meal_right']:.1%} on returns; none {k['none']['all']['first_meal_right']:.1%}; wrong {k['wrong']['all']['first_meal_right']:.1%}")


def reload(c, out, device, say):
    """Run in a new process: the memory is read back from disk and the visits after the reversal are lived again."""
    D = {}
    for seed in c["seeds"]:
        core, recalls = networks(c, seed, device)
        base = c["test_seed"] + 1000 * seed
        j = journey(c["individuals"], c, base)
        after = parts(j)[1]
        mem = [Memory.from_data(d) for d in torch.load(out / f"memory_{seed}.pt", map_location="cpu", weights_only=True)]
        again = walk(core, recalls, mem, j, after, c, base, device)
        saved = torch.load(out / f"records_{seed}.pt", map_location="cpu", weights_only=True)
        worst = max(float((again[k].float() - saved[k][:, after].float()).abs().max()) for k in KEPT)
        D[str(seed)] = dict(visits=len(after), figures=sum(again[k].numel() for k in KEPT), largest_difference=worst)
        say(f"seed {seed} reloaded: {D[str(seed)]['figures']} figures, largest difference {worst:.2g}")
    (out / "reload.json").write_text(json.dumps(D, indent=1))
    return D


def report(c, out):
    g, arms = c["criteria"], arms_of(c)
    R = [json.loads((out / f"seed_{s}.json").read_text()) for s in c["seeds"]]
    get = lambda arm, kind, k: np.array([r["kinds"][arm][kind][k] for r in R], float)
    last = (c["after_new"] + c["after_returns"]) // BLOCK - 1
    late = lambda arm: np.array([r["after_reversal"][arm]["returns"][last] for r in R], float)
    rows = []
    def add(i, found, ok): rows.append(dict(id=i, found=found, result="pass" if ok else "fail"))
    pct = lambda q: f"{q['mean']:.1%} [{q['low']:.1%}, {q['high']:.1%}]"
    points = lambda q: f"{100 * q['mean']:+.1f} points [{100 * q['low']:+.1f}, {100 * q['high']:+.1f}]"
    for i, kind in (("P1 first meal right on return visits", "returns"), ("P2 first meal right at new places that follow the rule", "new")):
        q = interval(get("both", kind, "first_meal_right"))
        add(i, pct(q), q["mean"] >= g["first_meal_right"])
    for i, arm in (("P3 first meal right with no memory", "none"), ("P4 first meal right with the wrong memory", "wrong")):
        q = interval(get(arm, "all", "first_meal_right"))
        add(i, pct(q), g["control_low"] <= q["mean"] <= g["control_high"])
    q = interval(get("both", "returns", "first_meal_right") - get("facts", "returns", "first_meal_right"))
    add("P5 return visits, both memories minus region facts alone", points(q), q["low"] > g["over_facts_low"])
    q = interval(late("both") - late("today"))
    add(f"P6 returns, visits {last * BLOCK + 1} to {(last + 1) * BLOCK} after the reversal, new chooser minus today's", points(q), q["mean"] >= g["after_flip_gain"])
    r = out / "reload.json"
    worst = max(x["largest_difference"] for x in json.loads(r.read_text()).values()) if r.exists() else None
    mean = lambda xs: None if any(x is None for x in xs) else interval(np.array(xs, float))
    kinds, curves = list(R[0]["kinds"]["both"]), list(R[0]["after_reversal"]["both"])
    D = dict(criteria=rows, passed=all(x["result"] == "pass" for x in rows), restart_difference=worst, restart_identical=worst is not None and worst <= g["identical_within"],
             kinds={a: {k: {m: interval(get(a, k, m)) for m in ("first_meal_right", "ate", "early", "energy")} for k in kinds} for a in arms},
             early_energy_over_none=interval(get("both", "all", "early") - get("none", "all", "early")),
             plain_rule={k: {m: mean([r["plain_rule"][k][m] for r in R]) for m in ("right", "says_something")} for k in kinds},
             route={k: {m: mean([r["route"][k][m] for r in R]) for m in ("blank", "place", "facts")} for k in kinds},
             warm={a: [mean([r["warm"][a][i] for r in R]) for i in range(c["warmup"])] for a in arms},
             after_reversal={a: {k: [mean([r["after_reversal"][a][k][i] for r in R]) for i in range(last + 1)] for k in curves} for a in arms},
             seeds=c["seeds"], individuals=c["individuals"], devices=sorted({r["device"] for r in R}))
    (out / "summary.json").write_text(json.dumps(D, indent=1))
    return D


def show(D, say):
    for h in D["criteria"]: say(f"{h['id']}: {h['result'].upper()} {h['found']}")
    pct = lambda q: "-" if q is None else f"{q['mean']:.1%}"
    for a, m in D["kinds"].items(): say(f"{a}: first meal right {pct(m['returns']['first_meal_right'])} on returns ({pct(m['returns_odd']['first_meal_right'])} at odd places), {pct(m['new']['first_meal_right'])} at new places; energy {m['all']['energy']['mean']:.2f} a visit, {m['all']['early']['mean']:.2f} in the first 50 steps")
    for k, m in D["plain_rule"].items(): say(f"a plain rule reading the same memory, {k}: right {pct(m['right'])}, says something in {pct(m['says_something'])}")
    for k, m in D["route"].items(): say(f"the new chooser, {k}: by the place {pct(m['place'])}, by the region {pct(m['facts'])}, blank {pct(m['blank'])}")
    say("both memories, by earlier visits to the region: " + " ".join(pct(x) for x in D["warm"]["both"]))
    for a in (x for x in ("both", "today", "today_new_reader", "facts", "place") if x in D["after_reversal"]): say(f"after the reversal, {a}, in blocks of 4 visits to a region: returns " + " ".join(pct(x) for x in D["after_reversal"][a]["returns"]) + "; new " + " ".join(pct(x) for x in D["after_reversal"][a]["new"]))
    say(f"restart check: largest difference {D['restart_difference']}")
    say(f"all pass marks met: {D['passed']}")


def main():
    a = argparse.ArgumentParser()
    for x in ("--report", "--reload", "--rehearse", "--practice"): a.add_argument(x, action="store_true")
    a.add_argument("--folder")  # used by the rehearsal's own restart check
    a.add_argument("--config", default=str(CONFIG.relative_to(ROOT)))
    a = a.parse_args()
    c = json.loads((ROOT / a.config).read_text(encoding="utf-8"))
    out = ROOT / "results" / c.get("results", "mind_chooser")
    files = (pathlib.Path(a.config).as_posix(), *(f"aware_mind/{f}.py" for f in MODULES))
    if a.practice: c["test_seed"], out = c["practice_seed"], out / "practice"
    if a.rehearse: c.update(test_seed=c["practice_seed"] + 50_000, individuals=4, warmup=8, new=8, returns=8, after_new=8, after_returns=8)
    if a.rehearse or a.folder:
        out = pathlib.Path(a.folder or tempfile.mkdtemp())
        if a.folder: c.update(json.loads((out / "config.json").read_text()))
        else: (out / "config.json").write_text(json.dumps(c))
    out.mkdir(parents=True, exist_ok=True)
    def say(x):
        line = f"{time.strftime('%H:%M:%S')} {x}"; print(line, flush=True)
        with open(out / "log.txt", "a", encoding="utf8") as f: f.write(line + "\n")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.report: return show(report(c, out), say)
    if a.reload: return reload(c, out, device, say)
    if device == "cuda" and not card_is_free(say): return say("the card is busy: nothing was started")
    name = "rehearsal" if a.rehearse else "practice" if a.practice else "scored round"
    say(f"chooser, {name}, on {torch.cuda.get_device_name() if device == 'cuda' else 'processor'}, torch {torch.__version__}; files {[(f, digest(f)) for f in files]}")
    for seed in c["seeds"]: one(c, out, device, say, seed)
    extra = ["--folder", str(out)] if a.rehearse else ["--practice"] if a.practice else []
    subprocess.run([sys.executable, "-m", "aware_mind.chooser_run", "--reload", "--config", a.config, *extra], cwd=ROOT, check=True)
    show(report(c, out), say)
    say(f"{name} finished")


if __name__ == "__main__": main()
