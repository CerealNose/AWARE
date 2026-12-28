"""Stage 1 experiment: train every variant with every seed, measure on unseen worlds, and apply the criteria in docs/mind/HYPOTHESES.md.

    python -m aware_mind.stage1             run or resume; --variant NAME runs one variant, so that three can run side by side
    python -m aware_mind.stage1 --report    recompute the summary from saved results
"""
import argparse
import hashlib
import json
import pathlib
import time

import numpy as np
import torch

from . import baselines, evaluate, learn
from .world import HELD_OUT, TRAIN

ROOT = pathlib.Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "mind_stage1.json"
T95 = {4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def interval(x):
    """Mean with a 95% t interval over seeds."""
    x = np.asarray(x, float)
    h = T95[len(x) - 1] * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean()), float(x.mean() - h), float(x.mean() + h)


def fmt(t, d=2): return f"{t[0]:.{d}f} [{t[1]:.{d}f}, {t[2]:.{d}f}]"


def run(c, out, dev, say, variants=tuple(learn.VARIANTS)):
    for seed in c["seeds"]:  # seed by seed, so that an interrupted run still compares like with like
        for v in variants:
            f = out / f"{v.replace(' ', '_')}_{seed}.json"
            if f.exists(): continue
            t = time.time()
            core, hist = learn.train(v, seed, dev, hp=c["learning"], log=lambda r: r["update"] % 30 == 0 and say(f"{v}, seed {seed}: update {r['update']} of {c['learning']['updates']}, energy {r['score']:.1f}"))
            worlds = {"same rules": TRAIN, **HELD_OUT}
            m = {k: evaluate.measure(core, w, c["lives"], c["test_seed"] + seed, dev) for k, w in worlds.items()}
            learn.save(out / f"{f.stem}.pt", core, dict(variant=v, seed=seed, steps=hist[-1]["steps"], history=[{k: h[k] for k in ("steps", "score", "see", "feel", "grad", "entropy", "value")} for h in hist]))
            f.write_text(json.dumps(dict(variant=v, seed=seed, seconds=time.time() - t, weights=core.parameters_count(), history=hist, test=m)))
            say(f"{v}, seed {seed} done in {(time.time() - t) / 60:.1f} min: energy {m['same rules']['score']:.1f}, good choices after a change {m['same rules']['adapted']:.0%}")
    if not all((out / f"{v.replace(' ', '_')}_{s}.json").exists() for v in learn.VARIANTS for s in c["seeds"]): return False
    b = {}
    for k, w in {"same rules": TRAIN, **HELD_OUT}.items():
        for n, a in (("random", baselines.Random), ("rules", baselines.Rules)):
            x = [evaluate.rule_lives(a, c["lives"], w, c["test_seed"] + s, dev) for s in c["seeds"]]
            b.setdefault(k, {})[n] = [dict(score=float(L["r"].sum(1).mean()), **evaluate.choices(L)) for L in x]
    (out / "baselines.json").write_text(json.dumps(b))
    return True


def report(c, out):
    R = {v: [json.loads((out / f"{v.replace(' ', '_')}_{s}.json").read_text()) for s in c["seeds"]] for v in learn.VARIANTS}
    B, g = json.loads((out / "baselines.json").read_text()), c["criteria"]
    get = lambda v, f, w="same rules": np.array([f(r["test"][w]) for r in R[v]])
    base = lambda n, f, w="same rules": np.array([f(x) for x in B[w][n]])
    score, adapted = (lambda m: m["score"]), (lambda m: m["adapted"])
    H = []
    def add(i, claim, needed, found, ok): H.append(dict(id=i, claim=claim, needed=needed, found=found, result="pass" if ok else "fail"))
    gain = interval(get("core", score) - base("random", score))
    share = interval((get("core", score) - base("random", score)) / (base("rules", score) - base("random", score)))
    add("H1", "The core learns to gather energy", f"above random with interval above 0, and at least {g['share_of_rules']:.0%} of the way from random to the hand-written agent", f"{fmt(gain, 1)} above random; {share[0]:.0%} [{share[1]:.0%}, {share[2]:.0%}] of the way", gain[1] > 0 and share[0] >= g["share_of_rules"])
    P = lambda m: m["prediction"]
    p1 = interval(get("core", lambda m: P(m)["all"]["core"] - P(m)["all"]["stays_the_same"]))
    p2 = interval(get("core", lambda m: P(m)["newly_seen"]["core"] - P(m)["newly_seen"]["always_empty"]))
    p3 = interval(get("core", lambda m: P(m)["all"]["core"] - P(m)["all"]["slides"]))
    o = interval(get("core", lambda m: m["outcome"]["balanced"]))
    add("H2a", "The core predicts what its actions will do", f"next view better than 'nothing changes', newly seen cells better than 'always empty', and meal outcome right at least {g['outcome']:.0%} (chance 50%)", f"{fmt([100 * x for x in p1], 1)} and {fmt([100 * x for x in p2], 1)} points better; outcome {o[0]:.0%} [{o[1]:.0%}, {o[2]:.0%}]", p1[1] > 0 and p2[1] > 0 and o[0] >= g["outcome"] and o[1] > .5)
    add("H2b", "Its learned view prediction beats hand-written geometry", "better than sliding the old view by the move, interval above 0", f"{fmt([100 * x for x in p3], 1)} points", p3[1] > 0)
    a = interval(get("core", adapted) - get("no memory", adapted))
    add("H3", "It adapts within a life, and needs its memory to do so", f"good berry chosen at meals 3 to 10 after a change at least {g['memory_gain']:.2f} more often than without memory, interval above 0", f"{interval(get('core', adapted))[0]:.2f} against {interval(get('no memory', adapted))[0]:.2f}; difference {fmt(a)}", a[0] >= g["memory_gain"] and a[1] > 0)
    curve = lambda v: np.array([[h["score"] for h in r["history"]] for r in R[v]])
    area = interval(curve("core").mean(1) - curve("no prediction").mean(1))
    add("H4", "Learning to predict speeds up learning to act", "mean energy over the whole of training higher than without the prediction signal, interval above 0", f"difference {fmt(area)}", area[1] > 0)
    parts, ok = [], True
    for w in HELD_OUT:
        q = interval((get("core", score, w) - base("random", score, w)) / (base("rules", score, w) - base("random", score, w)))
        z = interval(get("core", adapted, w) - get("no memory", adapted, w))
        ok &= q[0] >= g["held_out_share"] and z[1] > 0
        parts.append(f"{w}: {q[0]:.0%} of the way, adapts {z[0]:+.2f}")
    add("H5", "What it learned carries over to worlds it never trained in", f"in each of three: at least {g['held_out_share']:.0%} of the way from random to hand-written, and better adaptation than without memory", "; ".join(parts), ok)
    mean = lambda x: np.mean(x, 0).tolist()
    D = dict(note=f"{len(c['seeds'])} seeds for each variant; {c['lives']:,} unseen lives per test. Intervals are 95% over seeds.", hypotheses=H, curves={v: dict(steps=[h["steps"] / 1e6 for h in R[v][0]["history"]][::2], mean=curve(v).mean(0).tolist()[::2]) for v in R},
             baselines={k: float(base(k, score).mean()) for k in ("rules", "random")}, adaptation={**{v: mean([r["test"]["same rules"]["by_meal_after_change"] for r in R[v]]) for v in R}, "rules": mean([x["by_meal_after_change"] for x in B["same rules"]["rules"]])},
             more=dict(newly_seen_minus_empty=p2, score={w: {**{v: interval(get(v, score, w)) for v in R}, **{n: interval(base(n, score, w)) for n in ("rules", "random")}} for w in B}, right={v: interval(get(v, lambda m: m["right"])) for v in R}, adapted={w: {**{v: interval(get(v, adapted, w)) for v in R}, "rules": interval(base("rules", adapted, w))} for w in B}, final_core_minus_no_prediction=interval(get("core", score) - get("no prediction", score)),
                       outcome={v: interval(get(v, lambda m: m["outcome"]["balanced"])) for v in R}, expects={v: {k: interval(get(v, lambda m: m["expects_right"][k])) for k in ("settled", "just_changed")} for v in R}, view={v: interval(get(v, lambda m: P(m)["all"]["core"])) for v in R}, slides=interval(get("core", lambda m: P(m)["all"]["slides"])), minutes=sum(r["seconds"] for v in R for r in R[v]) / 60, weights=R["core"][0]["weights"]))
    (out / "summary.json").write_text(json.dumps(D, indent=1))
    # The individual that lives on is the core of the first seed, not the best one.
    (out / "core.pt").write_bytes((out / f"core_{c['seeds'][0]}.pt").read_bytes())
    return D


def main():
    a = argparse.ArgumentParser(); a.add_argument("--report", action="store_true"); a.add_argument("--variant", choices=list(learn.VARIANTS)); a = a.parse_args()
    c = json.loads(CONFIG.read_text())
    out = ROOT / "results" / "mind_stage1"; out.mkdir(parents=True, exist_ok=True)
    def say(x):
        line = f"{time.strftime('%H:%M:%S')} {x}"; print(line, flush=True)
        with open(out / "log.txt", "a", encoding="utf8") as f: f.write(line + "\n")
    if not a.report:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        marks = {f: hashlib.sha256((ROOT / f).read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:16] for f in ("configs/mind_stage1.json", "docs/mind/HYPOTHESES.md", "aware_mind/world.py", "aware_mind/core.py", "aware_mind/learn.py", "aware_mind/evaluate.py", "aware_mind/baselines.py", "aware_mind/stage1.py")}
        say(f"stage 1 on {torch.cuda.get_device_name() if dev == 'cuda' else 'processor'}, torch {torch.__version__}; files {marks}")
        if not run(c, out, dev, say, (a.variant,) if a.variant else tuple(learn.VARIANTS)): return say(f"{a.variant} finished; other variants are still running")
    for h in report(c, out)["hypotheses"]: say(f"{h['id']} {h['result'].upper()}: {h['claim']}. Found: {h['found']}")


if __name__ == "__main__": main()
