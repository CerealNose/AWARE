"""Stage 1b: two versions of the longer Standard run against the unchanged 80% prediction mark, judged by docs/mind/STAGE1B.md and configs/mind_stage1b.json.

    python -m aware_mind.stage1b              run or resume everything, then report
    python -m aware_mind.stage1b --report     recompute the summary from saved results
    python -m aware_mind.stage1b --rehearse   a tiny pass through the whole path in a scratch folder, to find crashes before the real one
"""
import argparse
import hashlib
import json
import pathlib
import tempfile
import time

import numpy as np
import torch

from . import evaluate, learn, stage1
from .stage1 import WORLDS, holm, interval
from .world import MIRROR, NEW_KIND, SAME_KIND, TRAIN

ROOT = pathlib.Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "mind_stage1b.json"
CONTROL = "no memory"
T4 = {1: 2.7764, 2: 3.4954, 3: 3.9608, 4: 4.3147}  # two-sided 0.05 / k, four degrees of freedom
FILES = ("configs/mind_stage1b.json", "configs/mind_stage1.json", *(f"aware_mind/{f}.py" for f in ("world", "core", "learn", "evaluate", "baselines", "stage1", "stage1b")))


def digest(f): return hashlib.sha256((ROOT / f).read_bytes().replace(bytes([13, 10]), bytes([10]))).hexdigest()[:12]


def load_config():
    """The published Stage 1b configuration, put into the form the training code takes. The forgetting test is Stage 1's."""
    c = json.loads(CONFIG.read_text(encoding="utf-8"))
    if c["prediction_cutoff"] != .5 or c["correction"] != "Holm" or c["alpha"] != .05: raise ValueError("the runner implements cut-off 0.5 and Holm at 0.05 only")
    c["forgetting"] = json.loads((ROOT / "configs" / "mind_stage1.json").read_text(encoding="utf-8"))["forgetting"]
    for spec in (*c["versions"].values(), c["control"]): spec["learning"] = dict(updates=c["updates"], worlds=c["worlds"], balance_meals=spec["balanced_meals"])
    return c


def holm_intervals(C):
    """Holm-adjusted p values, and for each comparison a second interval at the level of its Holm step (held from the first non-rejection on)."""
    order, level, stopped = sorted(C, key=lambda k: C[k]["p"]), len(C), False
    for i, k in enumerate(order):
        if not stopped: level = len(C) - i
        stopped = stopped or C[k]["p"] > .05 / level
        half = (C[k]["high"] - C[k]["mean"]) * T4[level] / T4[1]
        C[k].update(low_holm=C[k]["mean"] - half, high_holm=C[k]["mean"] + half)
    for k, p in holm({k: x["p"] for k, x in C.items()}).items(): C[k]["p_holm"] = p
    return C


def auc(score, truth):
    """Chance that a meal which fed is ranked above a meal which harmed. Ties count half. No cut-off is involved."""
    _, place, counts = np.unique(score, return_inverse=True, return_counts=True)
    rank = (np.cumsum(counts) - (counts - 1) / 2)[place]
    good = int(truth.sum()); bad = len(truth) - good
    return float((rank[truth].sum() - good * (good + 1) / 2) / (good * bad))


@torch.no_grad()
def ranking(core, L):
    """AUC, and the share called right of the meals that fed and of the meals that harmed, at the fixed cut-off."""
    y, _ = core(L["obs"], core.start(len(L["obs"]), L["obs"].device))
    p, meal = core.foresee(y, L["a"])[1].softmax(-1), L["ate"] > 0
    q, truth = (p[..., 2] / (p[..., 0] + p[..., 2]))[meal].cpu().numpy(), (L["r"] > 0)[meal].cpu().numpy()
    return dict(auc=auc(q, truth), fed_right=float((q[truth] > .5).mean()), harmed_right=float((q[~truth] <= .5).mean()))


def beliefs(ate, r):
    """The chance of being fed at each meal, for an observer who knows every rule of the training valley."""
    when = torch.arange(*TRAIN.changes[0])
    first, change = torch.tensor([2, 3]).repeat_interleave(len(when)), when.repeat(2)
    weight, p = torch.ones(len(ate), len(change), dtype=torch.float64), torch.full(ate.shape, .5, dtype=torch.float64)
    for t in range(ate.shape[1]):
        meal, good = ate[:, t] > 0, torch.where(change <= t, 5 - first, first)
        fed = good[None] == ate[:, t, None]
        p[:, t] = torch.where(meal, (weight * fed).sum(1) / weight.sum(1), .5)
        weight = weight * torch.where(meal[:, None], fed == (r[:, t] > 0)[:, None], True)
    return p


def references(L):
    """What two predictors that learn nothing score on the given lives: the last meal remembered (expecting harm at a first meal), and the ideal observer."""
    ate, r = L["ate"].cpu(), L["r"].cpu()
    meal, last, memory = ate > 0, torch.zeros(len(ate), dtype=torch.long), torch.zeros_like(ate, dtype=torch.bool)
    for t in range(ate.shape[1]):
        memory[:, t] = ate[:, t] == last
        last = torch.where(r[:, t] > 0, ate[:, t], torch.where(r[:, t] < 0, 5 - ate[:, t], last))
    truth, p = (r > 0)[meal], beliefs(ate, r)[meal]
    bal = lambda says: float((says[truth].float().mean() + (~says)[~truth].float().mean()) / 2)
    return dict(last_meal=bal(memory[meal]), ideal=bal(p > .5), ideal_leaning=bal(p >= truth.float().mean()), ideal_auc=auc(p.numpy(), truth.numpy()), harmed_share=float(1 - truth.float().mean()))


def file_of(out, name, seed): return out / f"{name.replace(' ', '-')}_{seed}"


def done(out, name, seeds): return all(file_of(out, name, s).with_suffix(".json").exists() for s in seeds)


def one(c, out, dev, say, name, spec, seed):
    """Train one core, then every test on it. Skipped if its result is already saved."""
    f = file_of(out, name, seed)
    if f.with_suffix(".json").exists(): return
    t, n, s, v = time.time(), c["lives"], c["test_seed"] + seed, spec["variant"]
    def keep(core, opt, r):
        if r["update"] % 100 == 0: learn.save(out / "checkpoints" / f"{f.name}_u{r['update']}.pt", core, dict(variant=v, version=name, seed=seed, update=r["update"], steps=r["steps"]))
    core, hist = learn.train(v, seed, dev, hp=dict(spec["learning"]), keep=keep, log=lambda r: r["update"] % 50 == 0 and say(f"{name}, seed {seed}: update {r['update']}, energy {r['score']:.1f}, good choices {r['right']:.0%}"))
    took, test, refs = time.time() - t, {}, None
    for k, w in WORLDS.items():
        L = evaluate.hand_written_lives(w, n, s + 50_000, dev)
        test[k] = dict(evaluate.measure(core, w, n, s, dev), shared=dict(evaluate.foresight(core, L), **ranking(core, L)))
        if k == "same rules": refs = references(L)
    learn.save(f.with_suffix(".pt"), core, dict(variant=v, version=name, seed=seed, steps=hist[-1]["steps"], history=[{k: h[k] for k in ("steps", "score", "right", "see", "feel", "grad", "entropy", "value")} for h in hist]))
    extra = dict(mute=evaluate.habits(core, TRAIN, n, s, dev, mute=True), veto=evaluate.habits(core, TRAIN, n, s, dev, veto=True), retention=evaluate.retention(core, n, s, dev), mirror_before=evaluate.habits(core, MIRROR, n, s, dev))
    after, h2 = learn.train(v, seed + 500, dev, rules=MIRROR, hp=dict(spec["learning"], **c["forgetting"]), core=core)
    extra.update(mirror_after=evaluate.habits(after, MIRROR, n, s, dev), first_after=evaluate.habits(after, TRAIN, n, s, dev), mirror_curve=[h["score"] for h in h2])
    f.with_suffix(".json").write_text(json.dumps(dict(version=name, variant=v, seed=seed, seconds=took, device=str(dev), weights=core.parameters_count(), history=hist, test=test, references=refs, extra=extra)))
    say(f"{name}, seed {seed} done in {(time.time() - t) / 60:.1f} min: energy {test['same rules']['score']:.1f}, outcome foreseen {test['same rules']['shared']['outcome']:.1%}, ranking {test['same rules']['shared']['auc']:.3f}")


def report(c, out):
    g, seeds = c["criteria"], c["seeds"]
    J = lambda v: [json.loads(file_of(out, v, s).with_suffix(".json").read_text()) for s in seeds]
    R, ctl = {v: J(v) for v in c["versions"]}, J(CONTROL) if done(out, CONTROL, seeds) else None
    B = json.loads((out / "baselines.json").read_text())
    get = lambda runs, f, w="same rules": np.array([f(r["test"][w]) for r in runs], float)
    base = lambda n, f, w="same rules": np.array([f(x) for x in B[w][n]], float)
    X = lambda runs, f: np.array([f(r["extra"]) for r in runs], float)
    score, adapted = (lambda m: m["score"]), (lambda m: m["adapted"])
    share = lambda runs, w="same rules": interval((get(runs, score, w) - base("random", score, w)) / (base("rules", score, w) - base("random", score, w)))
    shared = lambda k: (lambda m: m["shared"][k])
    H, verdicts = [], {}
    for v, runs in R.items():
        rows = {}
        def add(i, found, ok): rows[i] = "not judged" if ok is None else ("pass" if ok else "fail"); H.append(dict(id=i, version=v, found=found, result=rows[i]))
        q = share(runs); add("H1", f"{q['mean']:.0%}", q["mean"] >= g["share_of_rules"] and q["low"] > 0)
        a = interval(get(runs, lambda m: m["prediction"]["all"]["core"] - m["prediction"]["all"]["stays_the_same"]))
        b = interval(get(runs, lambda m: m["prediction"]["newly_seen"]["core"] - m["prediction"]["newly_seen"]["always_empty"]))
        o = interval(get(runs, shared("outcome")))
        add("H2a", f"view +{100 * a['mean']:.0f}, new +{100 * b['mean']:.0f}, outcome {o['mean']:.1%} [{o['low']:.1%}, {o['high']:.1%}]", a["low"] > 0 and b["low"] > 0 and o["mean"] >= g["outcome"] and o["low"] > .5)
        if ctl:
            z = interval(get(runs, adapted) - get(ctl, adapted)); add("H3", f"{z['mean']:+.2f} [{z['low']:.2f}, {z['high']:.2f}]", z["mean"] >= g["memory_gain"] and z["low"] > 0)
            for i, worlds in (("H5a", SAME_KIND), ("H5b", NEW_KIND)):
                parts, ok = [], True
                for w in worlds: q, z = share(runs, w), interval(get(runs, adapted, w) - get(ctl, adapted, w)); ok &= q["mean"] >= g["held_out_share"] and z["low"] > 0; parts.append(f"{w} {q['mean']:.0%} {z['mean']:+.2f}")
                add(i, "; ".join(parts), ok)
        else:
            for i in ("H3", "H5a", "H5b"): add(i, "needs the no-memory control", None)
        q = interval(X(runs, lambda e: e["retention"]["50"]["expects_right"])); add("H7", f"{q['mean']:.0%} [{q['low']:.0%}, {q['high']:.0%}]", q["mean"] >= g["retained"])
        q = interval(X(runs, lambda e: e["first_after"]["score"]) / get(runs, score)); add("H8", f"{q['mean']:.0%} [{q['low']:.0%}, {q['high']:.0%}]", q["mean"] >= g["kept_after_new_learning"])
        leak = interval(X(runs, lambda e: e["mute"]["right"])); add("leak", f"{leak['mean']:.1%} with the sense of taste off", abs(leak["mean"] - .5) <= g["mute_margin"])
        verdicts[v] = dict(prediction=rows["H2a"] == "pass", validated=all(rows[i] == "pass" for i in ("H1", "H2a", "H3", "H5a", "leak")))
    # B against A, paired by seed: four planned comparisons, Holm-corrected together
    C = {f"B minus A, {n}": interval(get(R["B"], f) - get(R["A"], f)) for n, f in (("ranking (AUC)", shared("auc")), ("Brier score", shared("brier")), ("energy", score), ("adaptation", adapted))}
    holm_intervals(C)
    measures = {v: {k: interval(get(runs, f)) for k, f in (("outcome", shared("outcome")), ("outcome_settled", shared("outcome_settled")), ("auc", shared("auc")), ("fed_right", shared("fed_right")), ("harmed_right", shared("harmed_right")), ("brier", shared("brier")), ("view", shared("view")), ("energy", score), ("adapted", adapted))} for v, runs in R.items()}
    every = [r for runs in R.values() for r in runs]
    refs = {k: float(np.mean([r["references"][k] for r in every])) for k in every[0]["references"]}
    # Stage 1's rule for which individual lives on: within 10% of the best energy, the best prediction, and the first seed
    ok, chosen = [v for v in R if verdicts[v]["validated"]], None
    if ok:
        best = max(measures[v]["energy"]["mean"] for v in ok)
        chosen = max((v for v in ok if measures[v]["energy"]["mean"] >= (1 - g["energy_slack"]) * best), key=lambda v: float(np.mean(get(R[v], shared("view")) + get(R[v], shared("outcome")))))
        (out / "core.pt").write_bytes(file_of(out, chosen, seeds[0]).with_suffix(".pt").read_bytes())
    D = dict(criteria=H, verdicts=verdicts, chosen=chosen, comparisons=C, outcome_difference=interval(get(R["B"], shared("outcome")) - get(R["A"], shared("outcome"))), measures=measures, references=refs, control=bool(ctl), devices=sorted({r["device"] for r in every}))
    (out / "summary.json").write_text(json.dumps(D, indent=1))
    return D


def run(c, out, dev, say, control_anyway=False):
    """Seed by seed, A then B, so that an interrupted run still compares like with like. The control only if a version passes the prediction criterion."""
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    for seed in c["seeds"]:
        for name, spec in c["versions"].items(): one(c, out, dev, say, name, spec, seed)
    if not (out / "baselines.json").exists(): (out / "baselines.json").write_text(json.dumps(stage1.references(c, dev)))
    D = report(c, out)
    passing = [v for v, x in D["verdicts"].items() if x["prediction"]]
    say(f"versions passing the prediction criterion: {passing or 'none'}")
    if passing or control_anyway:
        for seed in c["seeds"]: one(c, out, dev, say, CONTROL, c["control"], seed)
        D = report(c, out)
    return D


def show(D, say):
    for h in D["criteria"]: say(f"{h['version']}: {h['id']} {h['result'].upper()} {h['found']}")
    for v, m in D["measures"].items(): say(f"{v}: " + ", ".join(f"{k} {x['mean']:.3f} [{x['low']:.3f}, {x['high']:.3f}]" for k, x in m.items()))
    for k, x in D["comparisons"].items(): say(f"{k}: {x['mean']:+.3f} [{x['low']:.3f}, {x['high']:.3f}], Holm p {x['p_holm']:.3f}, adjusted interval [{x['low_holm']:.3f}, {x['high_holm']:.3f}]")
    say("references on the same lives: " + ", ".join(f"{k} {v:.3f}" for k, v in D["references"].items()))
    say(f"chosen by the fixed rule: {D['chosen']}")


def main():
    a = argparse.ArgumentParser(); a.add_argument("--report", action="store_true"); a.add_argument("--rehearse", action="store_true"); a = a.parse_args()
    c = load_config()
    out = ROOT / "results" / "mind_stage1b"
    if a.rehearse:  # other seeds, so that nothing is learned about the real runs
        out = pathlib.Path(tempfile.mkdtemp())
        c.update(seeds=[901, 902, 903, 904, 905], lives=64, forgetting=dict(updates=1, lr=3e-4))
        for spec in (*c["versions"].values(), c["control"]): spec["learning"].update(updates=2, worlds=8)
    out.mkdir(parents=True, exist_ok=True)
    def say(x):
        line = f"{time.strftime('%H:%M:%S')} {x}"; print(line, flush=True)
        with open(out / "log.txt", "a", encoding="utf8") as f: f.write(line + "\n")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if a.report: return show(report(c, out), say)
    say(f"stage 1b{' rehearsal' if a.rehearse else ''} on {torch.cuda.get_device_name() if dev == 'cuda' else 'processor'}, torch {torch.__version__}; files {[(f, digest(f)) for f in FILES]}")
    show(run(c, out, dev, say, control_anyway=a.rehearse), say)
    say("rehearsal finished" if a.rehearse else "stage 1b finished")


if __name__ == "__main__": main()
