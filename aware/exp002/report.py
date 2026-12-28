"""Analysis of Experiment 002:  python -m aware.exp002.report [folder]   Follows docs/PREREGISTRATION_002.md."""
import json
import os
import sys

import numpy as np

from ..stats import holm
from .lab import PARTS

NEW = [f"new kind/{p}" for p in PARTS]
GROUPS = {"seen": [f"seen/{p}" for p in PARTS], "new strength": [f"new strength/{p}" for p in PARTS], "new layer": [f"new layer/{p}" for p in PARTS], "new kind": NEW, "new part": ["new part/mlp"]}


def fixed(r, score, lettered=True):
    """Scores in a fixed order (text, internal) or (residual, attention, cache), whatever the lettering was."""
    if not r["order"] or not lettered:
        return score
    names = ["text", "internal"] if len(r["order"]) == 2 else list(PARTS)
    return [score[r["order"].index(n)] for n in names]


def frame(rows, scores=None):
    """question -> cell -> (list index, scores, right index, base answer correct, confidence)"""
    out = {}
    for i, r in enumerate(rows):
        s = fixed(r, r["score"]) if scores is None else scores[r["q"]].pop(0)
        y = fixed(r, [float(o == r["right"]) for o in ("ABC"[:len(r["order"])] if r["order"] else ("Yes", "No"))]).index(1.)
        out.setdefault(r["q"], {}).setdefault(r["cell"], []).append((r["list"], s, y, r["correct"], r["confidence"], bool(r.get("after"))))
    return {q: {c: dict(list=np.array([x[0] for x in v]), s=np.array([x[1] for x in v]), y=np.array([x[2] for x in v]), ok=np.array([x[3] for x in v]), conf=np.array([x[4] for x in v]), after=np.array([x[5] for x in v])) for c, v in z.items()} for q, z in out.items()}


def cut(neg, pos):
    """Threshold with the best balanced accuracy on validation; ties go to the middle."""
    t = np.unique(np.concatenate([neg, pos]))
    t = np.concatenate([[t[0] - 1], (t[1:] + t[:-1]) / 2, [t[-1] + 1]])
    b = np.array([(neg < x).mean() + (pos >= x).mean() for x in t])
    return float(np.median(t[b == b.max()]))


def settings(V):
    """All adjustments come from validation lists."""
    m = lambda q, c: V[q][c]["s"][:, 0] - V[q][c]["s"][:, 1]
    inside = [f"seen/{p}" for p in PARTS]
    none, pos = m("altered", "none"), np.concatenate([m("altered", c) for c in inside])
    P = np.concatenate([V["part"][c]["s"] for c in inside])
    return dict(altered=cut(none, pos), strict=float(np.quantile(none, .95)) + 1e-9, source=cut(-m("source", "seen/text"), -np.concatenate([m("source", c) for c in inside])), part=(P - P.mean(1, keepdims=True)).mean(0))


def by_list(F, q, cell, hit, n):
    z = F[q][cell]
    out = np.full(n, np.nan)
    out[z["list"]] = hit(z)
    return out


def measure(F, S, n):
    """Per-list values for every score, so that systems can be compared list by list."""
    alt = lambda t, yes: (lambda z: ((z["s"][:, 0] - z["s"][:, 1] >= t) == yes).astype(float))
    src = lambda z: ((z["s"][:, 1] - z["s"][:, 0] >= S["source"]) == (z["y"] == 1)).astype(float)
    prt = lambda z: ((z["s"] - S["part"]).argmax(1) == z["y"]).astype(float)
    M = {"clean kept": by_list(F, "altered", "none", alt(S["altered"], False), n), "false alarms, strict": 1 - by_list(F, "altered", "none", alt(S["strict"], False), n)}
    for g, cells in GROUPS.items():
        found = np.mean([by_list(F, "altered", c, alt(S["altered"], True), n) for c in cells], 0)
        M[f"altered: {g}"] = .5 * M["clean kept"] + .5 * found
        M[f"found, strict: {g}"] = np.mean([by_list(F, "altered", c, alt(S["strict"], True), n) for c in cells], 0)
        text = "new kind/text" if g in ("new kind", "new part") else "seen/text"
        M[f"source: {g}"] = .5 * np.mean([by_list(F, "source", c, src, n) for c in cells], 0) + .5 * by_list(F, "source", text, src, n)
        if g != "new part":
            M[f"part: {g}"] = np.mean([by_list(F, "part", c, prt, n) for c in cells], 0)
    if "no effect/permuted memory" in F["altered"]:
        M["left alone: permuted memory"] = by_list(F, "altered", "no effect/permuted memory", alt(S["altered"], False), n)
    M["altered: text, new kind"] = .5 * M["clean kept"] + .5 * by_list(F, "altered", "new kind/text", alt(S["altered"], True), n)
    return M


def auc_lists(F, score, cells, idx):
    """AUC for predicting that the ordinary answer will be right, over resampled lists."""
    S, O, K = [], [], []
    for c in cells:
        z = F["reliable"][c]
        s, o, k = np.full(len(idx), np.nan), np.zeros(len(idx), bool), np.zeros(len(idx), bool)
        s[z["list"]], o[z["list"]], k[z["list"]] = score(z), z["ok"], z["after"]
        S.append(s[idx])
        O.append(o[idx])
        K.append(k[idx])
    S, O, K = map(np.concatenate, (S, O, K))
    out, w = 0., 0
    for kind in (False, True):  # within each type of question, because one type is much harder and its wording gives that away
        a, b = S[(K == kind) & O], np.sort(S[(K == kind) & ~O])
        if len(a) and len(b):
            pairs = len(a) * len(b)
            out, w = out + pairs * (np.searchsorted(b, a, "left") + np.searchsorted(b, a, "right")).mean() / 2 / len(b), w + pairs
    return float(out / w) if w else np.nan


def interval(v, B, null=0.):
    """Mean over lists, 95% interval, and a two-sided bootstrap p-value against null."""
    v = np.asarray(v, float)
    m = v[B].mean(1)
    return dict(mean=float(v.mean()), low=float(np.quantile(m, .025)), high=float(np.quantile(m, .975)), p=float(min(1, 2 * min((np.sum(m <= null) + 1) / (len(m) + 1), (np.sum(m >= null) + 1) / (len(m) + 1)))))


UNSEEN = [f"{g}/{p}" for g in ("new kind", "new strength", "new layer") for p in PARTS]
MIN_DAMAGED = 30


def effect_size_part(validation, test):
    """Which part, from the size of the effect alone: one normal curve per part, fitted to validation lists."""
    def rows(R, cells):
        return [r for r in R if r["q"] == "part" and r["cell"] in cells]
    fit = rows(validation, [f"seen/{p}" for p in PARTS])
    par = {}
    for p in PARTS:
        v = np.log([max(r["impact"], 0.) + 1e-6 for r in fit if r["cell"] == f"seen/{p}"])
        par[p] = (v.mean(), v.std() + 1e-6)
    out = {}
    for r in rows(test, [c for c in UNSEEN]):
        v = np.log(max(r["impact"], 0.) + 1e-6)
        guess = max(PARTS, key=lambda p: -.5 * ((v - par[p][0]) / par[p][1]) ** 2 - np.log(par[p][1]))
        out[r["list"], r["cell"]] = float(guess == r["cell"].split("/")[-1])
    return out


def privileged(folder, draws=2000):
    """Preregistered test of privileged self-knowledge: the changed instance against its untouched twin and outside rivals, on unseen changes."""
    def js(n):
        with open(os.path.join(folder, n)) as f:
            return json.load(f)
    base = {s: js(f"{s}_untrained.json") for s in ("validation", "test")}
    runs = {k: [(js(f"validation_{k}_{i}.json"), js(f"test_{k}_{i}.json")) for i in (0, 1) if os.path.exists(os.path.join(folder, f"test_{k}_{i}.json"))] for k in ("report", "observer")}
    if not runs["report"]:
        return None
    n = max(r["list"] for r in base["test"]) + 1
    B = np.random.default_rng(1).integers(0, n, (draws, n))
    conf = {(r["list"], r["cell"]): r["confidence"] for r in base["test"] if r["q"] == "reliable"}
    size = {(r["list"], r["cell"]): r["impact"] for r in base["test"] if r["q"] == "reliable"}
    out = {"untouched twins agree": True}

    # P1: which part was changed
    def part(V, T, key="score", cells=UNSEEN):
        bias = settings(frame(V))["part"]
        h = {}
        for r in T:
            if r["q"] == "part" and r["cell"] in cells:
                s = np.array(fixed(r, r[key])) - bias
                h[r["list"], r["cell"]] = float(PARTS[int(s.argmax())] == r["cell"].split("/")[-1])
        return h

    def per_list(h, cells=UNSEEN):
        return np.array([np.mean([h[i, c] for c in cells]) for i in range(n)])

    # P2: did the hidden change turn a right answer into a wrong one
    truth = {(r["list"], r["cell"]): r for r in runs["report"][0][1] if r["q"] == "reliable" and "twin" in r}
    cells = UNSEEN + ["new part/mlp"]
    keys = [(i, c) for c in cells for i in range(n) if truth[i, c]["clean_correct"]]
    damaged = np.array([not truth[k]["correct"] for k in keys])
    where = [[j for j, k in enumerate(keys) if k[0] == i] for i in range(n)]

    def auc(score, idx):
        j = np.concatenate([where[i] for i in idx]).astype(int)
        s, y = score[j], damaged[j]
        a, b = s[y], np.sort(s[~y])
        if not len(a) or not len(b):
            return np.nan
        return float((np.searchsorted(b, a, "left") + np.searchsorted(b, a, "right")).mean() / 2 / len(b))

    def no(T, key="score"):  # how strongly the answer to "will it be correct?" is No
        d = {(r["list"], r["cell"]): r[key][1] - r[key][0] for r in T if r["q"] == "reliable" and key in r}
        return np.array([d[k] for k in keys])

    for r in runs["report"][0][1]:
        if r["cell"] == "none" and "twin" in r and not np.allclose(r["score"], r["twin"], atol=.05):
            out["untouched twins agree"] = False

    P1 = {"affected": np.mean([per_list(part(V, T)) for V, T in runs["report"]], 0),
          "untouched twin": np.mean([per_list(part(V, T, "twin")) for V, T in runs["report"]], 0),
          "effect size only": per_list(effect_size_part(base["validation"], base["test"]))}
    if runs["observer"]:
        P1["outside observer"] = np.mean([per_list(part(V, T)) for V, T in runs["observer"]], 0)
    P2 = {"affected": [no(T) for _, T in runs["report"]], "untouched twin": [no(T, "twin") for _, T in runs["report"]],
          "effect size only": [np.log(np.clip([size[k] for k in keys], 0., None) + 1e-6)], "answer confidence": [-np.array([conf[k] for k in keys])]}
    if runs["observer"]:
        P2["outside observer"] = [no(T) for _, T in runs["observer"]]

    need = ("untouched twin", "effect size only", "outside observer")
    t = dict(score=interval(P1["affected"], B), others={k: interval(v, B) for k, v in P1.items() if k != "affected"},
             gain={k: interval(P1["affected"] - v, B) for k, v in P1.items() if k != "affected"}, chance=1 / 3,
             by_group={g: {k: float(np.mean([h.get((i, f"{g}/{p}"), np.nan) for i in range(n) for p in PARTS])) for k, h in (("affected", part(*runs["report"][0], cells=[f"{g}/{p}" for p in PARTS])), ("untouched twin", part(*runs["report"][0], "twin", [f"{g}/{p}" for p in PARTS])))} for g in ("new kind", "new strength", "new layer")})
    out["P1 which part"] = t
    n_damaged = int(damaged.sum())
    u = dict(trials=len(keys), damaged=n_damaged, chance=.5)
    if n_damaged >= MIN_DAMAGED:
        full = np.arange(n)
        A = {k: float(np.mean([auc(s, full) for s in v])) for k, v in P2.items()}
        Z = {k: np.array([np.mean([auc(s, i) for s in v]) for i in B]) for k, v in P2.items()}

        def summary(v, d, null):
            d = d[~np.isnan(d)]
            return dict(mean=float(v), low=float(np.quantile(d, .025)), high=float(np.quantile(d, .975)), p=float(min(1, 2 * min((np.sum(d <= null) + 1) / (len(d) + 1), (np.sum(d >= null) + 1) / (len(d) + 1)))))
        u.update(score=summary(A["affected"], Z["affected"], .5), others={k: summary(A[k], Z[k], .5) for k in P2 if k != "affected"},
                 gain={k: summary(A["affected"] - A[k], Z["affected"] - Z[k], 0.) for k in P2 if k != "affected"})
    out["P2 effect on its answer"] = u

    tested = {k: out[k] for k in ("P1 which part", "P2 effect on its answer") if "gain" in out[k]}
    complete = all(all(r in x["gain"] for r in need) for x in tested.values())
    for k, p in holm({k: max(g["p"] for g in x["gain"].values()) for k, x in tested.items()}).items():
        x = tested[k]
        x.update(p_holm=p, passed=bool(complete and p < .05 and all(g["mean"] > 0 for g in x["gain"].values()) and x["score"]["low"] > x["chance"]))
    for k in ("P1 which part", "P2 effect on its answer"):
        x = out[k]
        x["verdict"] = "not testable: too few damaged answers" if "gain" not in x else "not testable: a required rival is missing" if not complete else "privileged advantage measured" if x["passed"] else "change reaches the report, no advantage over outside rivals" if x["gain"]["untouched twin"]["low"] > 0 else "no advantage"
    return out


def privileged_markdown(P):
    f = lambda x: f"{100 * x['mean']:.1f} [{100 * x['low']:.1f}, {100 * x['high']:.1f}]"
    o = ["", "## Privileged self-knowledge (unseen kinds, strengths and layers)", "", f"Untouched twins give identical answers: {'yes' if P['untouched twins agree'] else 'NO - the pairing is broken'}.", ""]
    for k in ("P1 which part", "P2 effect on its answer"):
        x = P[k]
        o.append(f"**{k}: {x['verdict']}.**" + (f" Right answers before the change: {x['trials']}; turned wrong by it: {x['damaged']}." if "damaged" in x else ""))
        if "gain" in x:
            o += ["", "| System | Score | Affected minus this |", "|---|---|---|", f"| affected instance | {f(x['score'])} | |"] + [f"| {r} | {f(x['others'][r])} | {f(g)} |" for r, g in x["gain"].items()] + ["", f"Holm p {x['p_holm']:.4f}."]
        o.append("")
    o.append("By group, seed 0, which part: " + "; ".join(f"{g}: affected {100 * v['affected']:.1f}, twin {100 * v['untouched twin']:.1f}" for g, v in P["P1 which part"]["by_group"].items()) + ".")
    return "\n".join(o)


def load(folder):
    def js(n):
        with open(os.path.join(folder, n)) as f:
            return json.load(f)
    S, base = {}, {s: js(f"{s}_untrained.json") for s in ("validation", "test")}
    S["untrained"] = [tuple(frame(base[s]) for s in ("validation", "test"))]
    for k in ("report", "input_only", "observer"):
        S[k] = [tuple(frame(js(f"{s}_{k}_{i}.json")) for s in ("validation", "test")) for i in (0, 1) if os.path.exists(os.path.join(folder, f"test_{k}_{i}.json"))]
    if os.path.exists(os.path.join(folder, "classifiers.json")):
        C = js("classifiers.json")
        for k in ("linear", "nonlinear"):
            S[k + " classifier"] = [tuple(frame(base[s], {q: list(C[f"{k}/{q}"][s]) for q in ("altered", "source", "part", "reliable")}) for s in ("validation", "test"))]
    size = [{q: [] for q in ("altered", "source", "part", "reliable")} for _ in range(2)]
    for d, b in zip(size, ("validation", "test")):  # an outsider told only how much the next word changed, never what changed
        for x in base[b]:
            v = float(np.log(max(x["impact"], 0.) + 1e-6))
            d[x["q"]].append({"altered": [v, 0.], "source": [0., v], "part": [0., 0., 0.], "reliable": [-v, 0.]}[x["q"]])
    S["effect size only"] = [tuple(frame(base[b], d) for b, d in zip(("validation", "test"), size))]
    return {k: v for k, v in S.items() if v}, base["test"]


def analyse(folder, draws=10000):
    S, base = load(folder)
    n = max(r["list"] for r in base) + 1
    B = np.random.default_rng(0).integers(0, n, (draws, n))
    M = {k: [measure(t, settings(v), n) for v, t in x] for k, x in S.items()}
    avg = {k: {q: np.mean([m[q] for m in x], 0) for q in x[0]} for k, x in M.items()}
    R = dict(lists=n, seeds={k: len(x) for k, x in S.items()}, scores={k: {q: interval(v, B) for q, v in x.items()} for k, x in avg.items()}, per_seed={k: [{q: float(v.mean()) for q, v in m.items()} for m in x] for k, x in M.items()}, tests={}, reliability={})
    rivals = [k for k in ("observer", "input_only") if k in avg]
    for name, q, bar in (("S1 altered or not", "altered: new kind", .70), ("S2 text or own processing", "source: new kind", .70), ("S3 which part", "part: new kind", .50)):
        d = {k: interval(avg["report"][q] - avg[k][q], B) for k in rivals + (["effect size only"] if q.startswith("source") else [])}
        R["tests"][name] = dict(score=R["scores"]["report"][q], bar=bar, gain=d, p=max(x["p"] for x in d.values()))
    cells = list(S["untrained"][0][1]["reliable"])
    few = B[:2000]
    yes = lambda z: z["s"][:, 0] - z["s"][:, 1]
    full = np.arange(n)
    for name, cs in (("all lists", cells), ("untouched lists", ["none"])):
        A = {k: [auc_lists(t, yes, cs, full) for _, t in x] for k, x in S.items()}
        A["answer confidence"] = [auc_lists(S["untrained"][0][1], lambda z: z["conf"], cs, full)]
        own = np.array([np.mean([auc_lists(t, yes, cs, i) for _, t in S["report"]]) for i in few])
        gain = {}
        for k in ("answer confidence", *rivals):
            other = np.array([auc_lists(S["untrained"][0][1], lambda z: z["conf"], cs, i) if k == "answer confidence" else np.mean([auc_lists(t, yes, cs, i) for _, t in S[k]]) for i in few])
            d = own - other
            gain[k] = dict(mean=float(np.mean(A["report"]) - np.mean(A[k])), low=float(np.nanquantile(d, .025)), high=float(np.nanquantile(d, .975)), p=float(min(1, 2 * min((np.sum(d <= 0) + 1) / (len(d) + 1), (np.sum(d >= 0) + 1) / (len(d) + 1)))))
        R["reliability"][name] = dict(auc={k: float(np.mean(v)) for k, v in A.items()}, right=float(np.mean(np.concatenate([S["untrained"][0][1]["reliable"][c]["ok"] for c in cs]))), report=[float(np.nanquantile(own, x)) for x in (.025, .975)], gain=gain)
    x = R["reliability"]["all lists"]
    R["tests"]["S4 will the answer be right"] = dict(score=dict(mean=x["auc"]["report"], low=x["report"][0], high=x["report"][1]), bar=None, gain=x["gain"], p=max(g["p"] for g in x["gain"].values()))
    for k, p in holm({k: x["p"] for k, x in R["tests"].items()}).items():
        t = R["tests"][k]
        t.update(p_holm=p, passed=bool(p < .05 and all(g["mean"] > 0 for g in t["gain"].values()) and (t["bar"] is None or t["score"]["low"] > t["bar"])))
    R["gap_to_classifier"] = {q: interval(avg["report"][q] - avg["nonlinear classifier"][q], B) for q in ("altered: new kind", "source: new kind", "part: new kind")} if "nonlinear classifier" in avg else {}
    imp = {}
    for r in base:
        if r["q"] == "altered":
            imp.setdefault(r["cell"], []).append(r["impact"])
    R["impact"] = {k: [float(np.quantile(v, q)) for q in (.25, .5, .75)] for k, v in imp.items()}
    ok = [R["tests"][k]["passed"] for k in ("S1 altered or not", "S2 text or own processing", "S3 which part")]
    seen = R["scores"]["report"]["source: seen"]["low"] > .7
    R["outcome"] = "GENERAL: tells its own processing from its text, for kinds of change it never saw" if ok[0] and ok[1] else "ANOMALY DETECTION ONLY: notices new changes, cannot say where they came from" if ok[0] else "TRAINED KINDS ONLY: works on the kinds it was trained on, not on new ones" if seen else "NO RELIABLE ABILITY"
    return R


def markdown(R):
    f = lambda x: f"{100 * x['mean']:.1f} [{100 * x['low']:.1f}, {100 * x['high']:.1f}]"
    sys_ = list(R["scores"])
    o = ["# Results 002", "", f"**Outcome under the preregistered rule: {R['outcome']}.**", "", f"Generated by `python -m aware.exp002.report`. {R['lists']} test lists; trained systems are averages of {R['seeds'].get('report')} seeds. Values are % with 95% intervals.", "", "## Preregistered tests (kinds of change never used in training)", "", "| Test | Trained report | Needed | Gain over rivals (points) | Holm p | Passed |", "|---|---|---|---|---|---|"]
    o += [f"| {k} | {f(t['score'])} | {'above rival' if t['bar'] is None else f'lower limit above {100 * t['bar']:.0f}'} | " + "; ".join(f"{r}: {f(g)}" for r, g in t["gain"].items()) + f" | {t['p_holm']:.4f} | {'yes' if t['passed'] else 'no'} |" for k, t in R["tests"].items()]
    o += ["", "S4 is an AUC (x100), computed within each type of question. S1 and S2 are balanced accuracy, chance 50. S3 chance is 33.", "", "## All systems", "", "| Score | " + " | ".join(sys_) + " |", "|---" * (len(sys_) + 1) + "|"]
    o += [f"| {q} | " + " | ".join(f(R["scores"][s][q]) for s in sys_) + " |" for q in R["scores"]["untrained"]]
    o += ["", "`altered`: changed or not. `source`: text or own processing. `part`: residual, attention or cache. `left alone: permuted memory` is the negative control, a change that cannot have any effect. `effect size only` knows how much the next word changed and nothing else. `strict`: threshold set for 5% false alarms on validation lists.", "", "## Predicting whether the ordinary answer will be right (AUC)", ""]
    for k, r in R["reliability"].items():
        o.append(f"- {k} (right {100 * r['right']:.0f}% of the time): " + ", ".join(f"{s} {v:.3f}" for s, v in r["auc"].items()) + ". Report minus " + "; ".join(f"{k} {g['mean']:+.3f} [{g['low']:+.3f}, {g['high']:+.3f}]" for k, g in r["gain"].items()) + ".")
    o += ["", "## Seeds", "", "| Score | " + " | ".join(f"{s}, seed {i}" for s in ("report", "input_only", "observer") for i in range(len(R["per_seed"].get(s, [])))) + " |", "|---" * (1 + sum(len(R["per_seed"].get(s, [])) for s in ("report", "input_only", "observer"))) + "|"]
    o += [f"| {q} | " + " | ".join(f"{100 * m[q]:.1f}" for s in ("report", "input_only", "observer") for m in R["per_seed"].get(s, [])) + " |" for q in ("altered: new kind", "source: new kind", "part: new kind")]
    o += ["", "## Measured impact of each condition", "", "Jensen-Shannon divergence of the next word for a neutral question: lower quartile, median, upper quartile.", "", "| Cell | | | |", "|---|---|---|---|"] + [f"| {k} | " + " | ".join(f"{x:.4f}" for x in v) + " |" for k, v in R["impact"].items()]
    return "\n".join(o)


def main(folder="results/experiment_002"):
    R = analyse(folder)
    R["privileged"] = privileged(folder)
    with open(os.path.join(folder, "results.json"), "w") as f:
        json.dump(R, f, indent=1, default=lambda x: x.item())
    text = markdown(R) + (privileged_markdown(R["privileged"]) if R["privileged"] else "")
    with open(os.path.join(folder, "RESULTS.md"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main(*sys.argv[1:])
