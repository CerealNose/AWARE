"""Stage 1: every variant with every seed, measured on unseen worlds and on shared lives, judged by docs/mind/HYPOTHESES.md.

    python -m aware_mind.stage1 --worker 0 --of 4   run or resume one share of the runs
    python -m aware_mind.stage1 --report            recompute the summary from saved results
"""
import argparse
import hashlib
import json
import pathlib
import time

import numpy as np
import torch

from . import baselines, evaluate, learn
from .world import HELD_OUT, MIRROR, NEW_KIND, SAME_KIND, TRAIN

ROOT = pathlib.Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "mind_stage1.json"
WORLDS = {"same rules": TRAIN, **HELD_OUT}
MAIN = learn.PRINCIPAL
FROZEN = ("configs/mind_stage1.json", "docs/mind/HYPOTHESES.md", *(f"aware_mind/{f}.py" for f in ("world", "core", "learn", "evaluate", "baselines", "stage1")))


def tag(v, seed): return f"{v.replace(', ', '_').replace(' ', '-')}_{seed}"


def interval(x):
    """Mean with a 95% t interval over five seeds, and the two-sided p-value against zero (t with 4 degrees of freedom, exact)."""
    x = np.asarray(x, float)
    m, e = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
    if len(x) != 5: raise ValueError("written for five seeds")
    t = abs(m) / e if e > 0 else (np.inf if m else 0.)
    u = t / np.sqrt(4 + t * t) if np.isfinite(t) else 1.
    return dict(mean=float(m), low=float(m - 2.776 * e), high=float(m + 2.776 * e), p=float(1 - u * (1 + (1 - u * u) / 2)), seeds=x.tolist())


def holm(P):
    out, last = {}, 0.
    for i, (k, p) in enumerate(sorted(P.items(), key=lambda t: t[1])): last = max(last, min(1., p * (len(P) - i))); out[k] = last
    return out


def fmt(t, d=2, s=1): return f"{s * t['mean']:.{d}f} [{s * t['low']:.{d}f}, {s * t['high']:.{d}f}]"


def jobs_of(c):
    """Seed by seed, so that an interrupted run still compares like with like; the longer runs come last."""
    return [("main", v, s) for s in c["seeds"] for v in learn.VARIANTS] + [("long", v, s) for s in c["long_seeds"] for v in MAIN]


def file_of(out, kind, v, seed): return out / f"{'long_' if kind == 'long' else ''}{tag(v, seed)}"


def run(c, out, dev, say, jobs):
    (out / "checkpoints").mkdir(exist_ok=True)
    for kind, v, seed in jobs:
        f, name = file_of(out, kind, v, seed), f"{v}, seed {seed}{', long' if kind == 'long' else ''}"
        if f.with_name(f.name + ".json").exists(): continue
        t, n, s = time.time(), c["lives"], c["test_seed"] + seed
        def keep(core, opt, r):
            if r["update"] % 50 == 0: learn.save(out / "checkpoints" / f"{f.name}_u{r['update']}.pt", core, dict(variant=v, seed=seed, update=r["update"], steps=r["steps"]))
        hp = dict(c["learning"], **({"updates": c["long_updates"]} if kind == "long" else {}))
        core, hist = learn.train(v, seed, dev, hp=hp, keep=keep, log=lambda r: r["update"] % 50 == 0 and say(f"{name}: update {r['update']}, energy {r['score']:.1f}, good choices {r['right']:.0%}"))
        took = time.time() - t
        shared = lambda w: evaluate.foresight(core, evaluate.hand_written_lives(w, n, s + 50_000, dev))
        test = {k: dict(evaluate.measure(core, w, n, s, dev), shared=shared(w)) for k, w in (WORLDS if kind == "main" else {"same rules": TRAIN}).items()}
        learn.save(f.with_name(f.name + ".pt"), core, dict(variant=v, seed=seed, steps=hist[-1]["steps"], history=[{k: h[k] for k in ("steps", "score", "right", "see", "feel", "grad", "entropy", "value")} for h in hist]))
        extra = {}
        if kind == "main":
            extra = dict(mute=evaluate.habits(core, TRAIN, n, s, dev, mute=True), veto=evaluate.habits(core, TRAIN, n, s, dev, veto=True), retention=evaluate.retention(core, n, s, dev))
            # Forgetting: learn a world with mirrored moves, then return to the first. Nothing protects the old skill.
            extra["mirror_before"] = evaluate.habits(core, MIRROR, n, s, dev)
            after, h2 = learn.train(v, seed + 500, dev, rules=MIRROR, hp=dict(c["learning"], **c["forgetting"]), core=core)
            extra.update(mirror_after=evaluate.habits(after, MIRROR, n, s, dev), first_after=evaluate.habits(after, TRAIN, n, s, dev), mirror_curve=[h["score"] for h in h2])
        f.with_name(f.name + ".json").write_text(json.dumps(dict(kind=kind, variant=v, seed=seed, seconds=took, weights=core.parameters_count(), history=hist, test=test, extra=extra)))
        say(f"{name} done in {took / 60:.1f} min: energy {test['same rules']['score']:.1f}, good after a change {test['same rules']['adapted']:.0%}, outcome foreseen {test['same rules']['shared']['outcome']:.0%}")


def references(c, dev):
    return {k: {n: [dict(score=float(L["r"].sum(1).mean()), **evaluate.choices(L)) for L in (evaluate.rule_lives(a, c["lives"], w, c["test_seed"] + s, dev) for s in c["seeds"])] for n, a in (("random", baselines.Random), ("rules", baselines.Rules))} for k, w in WORLDS.items()}


def onset(h):
    """First update after which good choices, averaged over ten updates, stay at 55% or more. The last update plus one if never."""
    r = np.convolve([x["right"] for x in h], np.ones(10) / 10, "valid") >= .55
    bad = np.flatnonzero(~r)
    return int(bad[-1] + 11 if len(bad) else 10)


def report(c, out):
    J = lambda kind, v, s: json.loads((out / f"{file_of(out, kind, v, s).name}.json").read_text())
    R, G = {v: [J("main", v, s) for s in c["seeds"]] for v in learn.VARIANTS}, {v: [J("long", v, s) for s in c["long_seeds"]] for v in MAIN}
    B, g = json.loads((out / "baselines.json").read_text()), c["criteria"]
    get = lambda v, f, w="same rules": np.array([f(r["test"][w]) for r in R[v]], float)
    base = lambda n, f, w="same rules": np.array([f(x) for x in B[w][n]], float)
    X = lambda v, f: np.array([f(r["extra"]) for r in R[v]], float)
    score, adapted, right = (lambda m: m["score"]), (lambda m: m["adapted"]), (lambda m: m["right"])
    share = lambda v, w="same rules": interval((get(v, score, w) - base("random", score, w)) / (base("rules", score, w) - base("random", score, w)))
    shared = lambda k: (lambda m: m["shared"][k])
    P, H, passed = (lambda m: m["prediction"]), [], {}
    CLAIMS = {"H1": ("Learns to gather energy", f"at least {g['share_of_rules']:.0%} of the way from random to hand-written"), "H2a": ("Predicts what its actions do", f"next view and new cells better than simple guesses; meal outcome right {g['outcome']:.0%}"),
              "H3": ("Adapts within a life by remembering", f"good berry {g['memory_gain']:.2f} more often than without memory"), "H5a": ("Carries over: other sizes, amounts and timing", f"in all four worlds {g['held_out_share']:.0%} of the way, and adapts better than without memory"),
              "H5b": ("Carries over: worlds that work differently", f"in all three worlds {g['held_out_share']:.0%} of the way, and adapts better than without memory"), "H7": ("Remembers through 50 empty steps", f"still expects the right berry {g['retained']:.0%} of the time"),
              "H8": ("Keeps the first skill after learning a mirrored world", f"at least {g['kept_after_new_learning']:.0%} of its energy")}
    for v in MAIN:
        rows = []
        def add(i, found, ok): rows.append(dict(id=i, config=v, claim=CLAIMS[i][0], needed=CLAIMS[i][1], found=found, result="pass" if ok else "fail"))
        q = share(v); add("H1", f"{q['mean']:.0%}", q["mean"] >= g["share_of_rules"] and q["low"] > 0)
        a, b, o = interval(get(v, lambda m: P(m)["all"]["core"] - P(m)["all"]["stays_the_same"])), interval(get(v, lambda m: P(m)["newly_seen"]["core"] - P(m)["newly_seen"]["always_empty"])), interval(get(v, shared("outcome")))
        add("H2a", f"view +{100 * a['mean']:.0f}, new +{100 * b['mean']:.0f}, outcome {o['mean']:.0%}", a["low"] > 0 and b["low"] > 0 and o["mean"] >= g["outcome"] and o["low"] > .5)
        z = interval(get(v, adapted) - get("no memory", adapted)); add("H3", f"{z['mean']:+.2f} [{z['low']:.2f}, {z['high']:.2f}]", z["mean"] >= g["memory_gain"] and z["low"] > 0)
        for i, worlds in (("H5a", SAME_KIND), ("H5b", NEW_KIND)):
            parts, ok = [], True
            for w in worlds: q, z = share(v, w), interval(get(v, adapted, w) - get("no memory", adapted, w)); ok &= q["mean"] >= g["held_out_share"] and z["low"] > 0; parts.append(f"{w} {q['mean']:.0%} {z['mean']:+.2f}")
            add(i, "; ".join(parts), ok)
        q = interval(X(v, lambda e: e["retention"]["50"]["expects_right"])); add("H7", f"{q['mean']:.0%} [{q['low']:.0%}, {q['high']:.0%}]", q["mean"] >= g["retained"])
        q = interval(X(v, lambda e: e["first_after"]["score"]) / get(v, score)); add("H8", f"{q['mean']:.0%} [{q['low']:.0%}, {q['high']:.0%}]", q["mean"] >= g["kept_after_new_learning"])
        H += rows; passed[v] = all(r["result"] == "pass" for r in rows if r["id"] in ("H1", "H2a", "H3", "H5a"))
    diff = lambda a, b, f: interval(get(a, f) - get(b, f))
    C = {f"{v} minus standard, {n}": diff(v, "standard", f) for v in ("W0.1", "W0.03", "NoP") for n, f in (("energy", score), ("adaptation", adapted))}
    C |= {f"{v} minus NoP, {n} foreseen on shared lives": diff(v, "NoP", shared(k)) for v in ("W0.1", "W0.03") for n, k in (("view", "view"), ("outcome", "outcome"))}
    C |= {"W0.03 minus W0.1, energy": diff("W0.03", "W0.1", score), "W0.03 minus W0.1, view foreseen on shared lives": diff("W0.03", "W0.1", shared("view")), "outcome only minus standard, energy": diff("outcome only", "standard", score),
          "standard, large batch minus standard, energy": diff("standard, large batch", "standard", score), "NoP, large batch minus standard, large batch, energy": diff("NoP, large batch", "standard, large batch", score)}
    for k, p in holm({k: x["p"] for k, x in C.items()}).items(): C[k]["p_holm"] = p
    curve = lambda v, k: np.array([[h[k] for h in r["history"]] for r in R[v]])
    leak = {v: interval(X(v, lambda e: e["mute"]["right"])) for v in MAIN}
    honest = {v: abs(leak[v]["mean"] - .5) <= g["mute_margin"] for v in MAIN}
    t_big = 150 * c["solo_seconds_per_update"]["large batch"]; k_small = int(t_big / c["solo_seconds_per_update"]["small batch"])
    three = lambda x: dict(mean=float(np.mean(x)), values=[float(z) for z in x])
    more = dict(
        muted_right=leak, veto_energy={v: interval(X(v, lambda e: e["veto"]["score"]) - get(v, score)) for v in R}, veto_right={v: interval(X(v, lambda e: e["veto"]["right"]) - get(v, right)) for v in R}, veto_final={v: interval(X(v, lambda e: e["veto"]["score"])) for v in R},
        retention={v: {k: {m: interval(X(v, lambda e: e["retention"][k][m])) for m in ("expects_right", "first_meal_right")} for k in ("0", "10", "25", "50", "100")} for v in R},
        forgetting={v: dict(first_before=interval(get(v, score)), mirror_before=interval(X(v, lambda e: e["mirror_before"]["score"])), mirror_after=interval(X(v, lambda e: e["mirror_after"]["score"])), first_after=interval(X(v, lambda e: e["first_after"]["score"])), from_nothing_after_60=interval(curve(v, "score")[:, min(59, curve(v, "score").shape[1] - 1)])) for v in R},
        long={v: dict(energy=three([r["test"]["same rules"]["score"] for r in G[v]]), adapted=three([r["test"]["same rules"]["adapted"] for r in G[v]]), view=three([r["test"]["same rules"]["shared"]["view"] for r in G[v]]), outcome=three([r["test"]["same rules"]["shared"]["outcome"] for r in G[v]]), short_energy=three([r["test"]["same rules"]["score"] for r in R[v] if r["seed"] in c["long_seeds"]])) for v in MAIN},
        long_curves={v: dict(steps=[h["steps"] / 1e6 for h in G[v][0]["history"]][::5], mean=np.mean([[h["score"] for h in r["history"]] for r in G[v]], 0).tolist()[::5]) for v in MAIN},
        score={w: {**{v: interval(get(v, score, w)) for v in R}, **{n: interval(base(n, score, w)) for n in ("rules", "random")}} for w in WORLDS}, share={w: {v: share(v, w) for v in R} for w in WORLDS}, adapted={w: {**{v: interval(get(v, adapted, w)) for v in R}, "rules": interval(base("rules", adapted, w))} for w in WORLDS},
        right={v: interval(get(v, right)) for v in R}, meals={**{v: interval(get(v, lambda m: m["meals"])) for v in R}, "rules": interval(base("rules", lambda m: m["meals"]))},
        shared={k: {v: interval(get(v, shared(k))) for v in R} for k in ("view", "newly_seen", "view_loss", "outcome", "outcome_settled", "brier")}, own_view={v: interval(get(v, lambda m: P(m)["all"]["core"])) for v in R}, own_slides={v: interval(get(v, lambda m: P(m)["all"]["slides"])) for v in R}, own_outcome={v: interval(get(v, lambda m: m["outcome"]["balanced"])) for v in R},
        expects={v: {k: interval(get(v, lambda m: m["expects_right"][k])) for k in ("settled", "just_changed")} for v in R}, onset={v: [onset(r["history"]) for r in R[v]] for v in R}, mean_energy_in_training={v: interval(curve(v, "score").mean(1)) for v in R},
        pulls={v: {k: [float(np.mean([h["pulls"][k] for r in R[v] for h in r["history"][a:b]] or [0.])) for a, b in ((0, 30), (30, 100), (100, 300))] for k in ("size_act", "size_view", "size_outcome", "act_view", "act_outcome")} for v in R},
        equal_time=dict(small_updates=k_small, large_batch_energy=interval(curve("standard, large batch", "score")[:, -10:].mean(1)), standard_energy=interval(curve("standard", "score")[:, max(0, k_small - 10):k_small].mean(1))), minutes=sum(r["seconds"] for D in (R, G) for v in D for r in D[v]) / 60, weights=R["standard"][0]["weights"])
    # Which individual lives on: the rule in HYPOTHESES.md, which does not simply take the highest energy
    ok, chosen = [v for v in MAIN if passed[v] and honest[v]], None
    if ok:
        best = max(get(v, score).mean() for v in ok)
        chosen = max((v for v in ok if get(v, score).mean() >= (1 - g["energy_slack"]) * best), key=lambda v: get(v, shared("view")).mean() + get(v, shared("outcome")).mean())
    lives, mean = chosen or "standard", lambda x: np.mean(x, 0).tolist()
    D = dict(note=f"Five seeds for each configuration, {c['lives']:,} unseen lives per test. Criteria were fixed before the runs.", hypotheses=H, passed=passed, honest=honest, comparisons=C, chosen=chosen, individual=dict(variant=lives, seed=c["seeds"][0]),
             curves={v: dict(steps=[h["steps"] / 1e6 for h in R[v][0]["history"]][::3], mean=curve(v, "score").mean(0).tolist()[::3], right=curve(v, "right").mean(0).tolist()[::3]) for v in R}, baselines={k: float(base(k, score).mean()) for k in ("rules", "random")},
             adaptation={**{v: mean([r["test"]["same rules"]["by_meal_after_change"] for r in R[v]]) for v in R}, "rules": mean([x["by_meal_after_change"] for x in B["same rules"]["rules"]])}, more=more)
    (out / "summary.json").write_text(json.dumps(D, indent=1))
    (out / "core.pt").write_bytes((out / f"{tag(lives, c['seeds'][0])}.pt").read_bytes())  # the first seed, not the best one
    return D


def main():
    a = argparse.ArgumentParser(); a.add_argument("--report", action="store_true"); a.add_argument("--worker", type=int, default=0); a.add_argument("--of", type=int, default=1); a = a.parse_args()
    c = json.loads(CONFIG.read_text())
    out = ROOT / "results" / "mind_stage1"; out.mkdir(parents=True, exist_ok=True)
    def say(x):
        line = f"{time.strftime('%H:%M:%S')} {x}"; print(line, flush=True)
        with open(out / f"log_{a.worker}.txt", "a", encoding="utf8") as f: f.write(line + "\n")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if not a.report:
        say(f"stage 1 on {torch.cuda.get_device_name() if dev == 'cuda' else 'processor'}, torch {torch.__version__}; files {[(f, hashlib.sha256((ROOT / f).read_bytes().replace(bytes([13, 10]), bytes([10]))).hexdigest()[:12]) for f in FROZEN]}")
        jobs = jobs_of(c)
        run(c, out, dev, say, jobs[a.worker::a.of])
        if not all((out / f"{file_of(out, *j).name}.json").exists() for j in jobs): return say("this share is finished; others are still running")
        (out / "baselines.json").write_text(json.dumps(references(c, dev)))
    D = report(c, out)
    for h in D["hypotheses"]: say(f"{h['config']}: {h['id']} {h['result'].upper()} {h['found']}")
    for k, x in D["comparisons"].items(): say(f"{k}: {fmt(x, 3)}, Holm p {x['p_holm']:.3f}")
    say(f"chosen by the fixed rule: {D['chosen']}")


if __name__ == "__main__": main()
