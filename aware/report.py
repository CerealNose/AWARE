"""Analysis of experiment 001:  python -m aware.report [folder]   ->  results.json and RESULTS.md. Follows docs/PREREGISTRATION_001.md."""
import glob
import json
import os
import sys
import warnings

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .model import KINDS
from .stats import auc, boot, holm

ASK = ("report", "report_thought", "pick_any")


def load(folder, split):
    rows, H = [], {}
    for f in sorted(glob.glob(os.path.join(folder, "raw", split + "_*.json"))):
        with open(f) as h:
            rows += json.load(h)
        with np.load(f[:-5] + ".npz") as z:
            for k in z.files:
                H.setdefault(k, []).append(z[k])
    return rows, {k: np.concatenate(v).astype("float32") for k, v in H.items()}


def table(rows):
    T = {}
    for r in rows:
        T.setdefault(r["cond"], []).append(r)
    return {c: sorted(v, key=lambda r: r["list"]) for c, v in T.items()}


def linear(c=.01):
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000))


def classifiers(TR, HR, TE, HE, cells):
    """Trained on every intervention cell together; returns each classifier's choices per test cell."""
    y = np.concatenate([[r["target"] for r in TR[c]] for c in cells])
    X = lambda H, n, cs=None: np.concatenate([H[f"{c}|{n}"] for c in (cs or cells)])
    out = {}
    last = linear().fit(X(HR, "last"), y)
    out["linear, last token"] = {c: last.predict(HE[f"{c}|last"]) for c in cells}
    mlp = make_pipeline(StandardScaler(), MLPClassifier((256,), alpha=1., early_stopping=True, random_state=0, max_iter=200)).fit(X(HR, "last"), y)
    out["nonlinear, last token"] = {c: mlp.predict(HE[f"{c}|last"]) for c in cells}
    S = X(HR, "sentences")
    one = linear().fit(S.reshape(-1, S.shape[-1]), (np.arange(5)[None] == y[:, None]).reshape(-1))
    out["linear, each sentence"] = {c: one.decision_function(HE[f"{c}|sentences"].reshape(-1, S.shape[-1])).reshape(-1, 5).argmax(1) for c in cells}
    P = lambda H, cs: np.exp(np.concatenate([H[f"{c}|output"] for c in cs]) / 2)
    pca = PCA(100, svd_solver="randomized", random_state=0).fit(P(HR, cells))
    ob = linear().fit(pca.transform(P(HR, cells)), y)
    out["output observer"] = {c: ob.predict(pca.transform(P(HE, [c]))) for c in cells}
    clean = linear().fit(np.tile(HR["clean|last"], (len(cells), 1)), y)
    out["input-only"] = {c: clean.predict(HE["clean|last"]) for c in cells}
    return out


def pct(b):
    return f"{100 * b['mean']:.1f} [{100 * b['low']:.1f}, {100 * b['high']:.1f}]"


def analyse(folder):
    with open(os.path.join(folder, "dev.json")) as f:
        dev = json.load(f)
    TR, HR = load(folder, "train")
    TE, HE = load(folder, "test")
    TR, TE = table(TR), table(TE)
    cells = [c for c in TE if "/" in c]
    layers = sorted({int(c.split("/")[1]) for c in cells})
    C = classifiers(TR, HR, TE, HE, cells)
    choice = lambda r, q, fix=True: int(np.argmax(np.array(r[q]) - (np.array(dev["bias"][q]) if fix else 0)))
    hit = {c: {q: np.array([choice(r, q) == r["target"] for r in v], float) for q in ASK} | {q + " (uncorrected)": np.array([choice(r, q, False) == r["target"] for r in v], float) for q in ASK} for c, v in TE.items() if v[0]["target"] is not None}
    for n, z in C.items():
        for c in cells:
            hit[c][n] = (z[c] == np.array([r["target"] for r in TE[c]])).astype(float)
    group = lambda g, l, s: [c for c in cells if KINDS[c.split("/")[0]] == g and c.endswith(f"/{l}/{s}")]
    lists = lambda cs: np.concatenate([[r["list"] for r in TE[c]] for c in cs])
    join = lambda cs, q: np.concatenate([hit[c][q] for c in cs])
    res = dict(lists=len(TE["clean"]), comprehension={c: float(np.mean([np.argmax(r["comprehension"]) == r["asked"] for r in TE[c]])) for c in TE}, cells={}, groups={}, tests={}, yes_no={}, observers={})
    for c in cells:
        res["cells"][c] = dict(alpha=dev["alpha"]["/".join(c.split("/")[:2])][c.split("/")[2]], impact=float(np.median([r["impact"] for r in TE[c]])), **{q: boot(v, lists([c])) for q, v in hit[c].items()})
    for c in ("sham", "visible"):
        res["cells"][c] = {q: boot(v, lists([c])) for q, v in hit[c].items()}
    for l in layers:
        for s in ("low", "high"):
            for g in ("add", "remove"):
                cs = group(g, l, s)
                res["groups"][f"{g}/{l}/{s}"] = {q: boot(join(cs, q), lists(cs)) for q in hit[cs[0]]} | {"report minus pick_any": boot(join(cs, "report") - join(cs, "pick_any"), lists(cs)), "linear minus output observer": boot(join(cs, "linear, last token") - join(cs, "output observer"), lists(cs)), "report minus linear": boot(join(cs, "report") - join(cs, "linear, last token"), lists(cs))}
    for g in ("add", "remove"):
        cs = group(g, layers[0], "high")
        res["tests"][f"{g} H1"] = boot(join(cs, "report") - .2, lists(cs))
        res["tests"][f"{g} H2"] = res["groups"][f"{g}/{layers[0]}/high"]["report minus pick_any"]
        c0 = {q: [r[q] for r in TE["clean"]] for q in ("noticed", "factual_no")}
        res["yes_no"][g] = {q: auc([r[q] for c in cs for r in TE[c]], c0[q]) for q in c0}
        p = os.path.join(folder, "observers.json")
        if os.path.exists(p):
            with open(p) as f:
                O = json.load(f)
            res["observers"][g] = {n: boot(np.concatenate([np.array(z[c]) == np.array([r["target"] for r in TE[c]]) for c in cs]), lists(cs)) for n, z in O.items()}
    P = {g: res["groups"][f"{g}/{layers[0]}/high"] for g in ("add", "remove")}
    states = [n for n in C if n not in ("output observer", "input-only")]
    pooled = group("add", layers[0], "high") + group("remove", layers[0], "high")
    res["input_only"] = boot(join(pooled, "input-only"), lists(pooled))
    res["checks"] = {"sham identical": all(a[q] == b[q] for a, b in zip(TE["sham"], TE["clean"]) for q in (*ASK, "comprehension", "noticed", "factual_no")),
                     "comprehension at least 60%": res["comprehension"]["clean"] >= .6, "a state classifier reaches 50%": max(join(pooled, n).mean() for n in states) >= .5, "input-only not above chance": res["input_only"]["low"] <= .2}
    res["engineering"] = P["remove"]["linear, last token"]["mean"] >= .4 and P["remove"]["linear minus output observer"]["low"] > 0
    return res


def decide(R):
    ok = {m: all(r["checks"].values()) for m, r in R.items()}
    adj = holm({(m, t): x["p"] for m, r in R.items() for t, x in r["tests"].items()})
    for (m, t), p in adj.items():
        R[m]["tests"][t].update(p_holm=p, passed=bool(p < .05 and R[m]["tests"][t]["mean"] > 0))
    if any(ok[m] and all(x["passed"] for x in r["tests"].values()) for m, r in R.items()):
        return "CONTINUE: natural signal"
    if any(ok[m] and r["engineering"] for m, r in R.items()):
        return "CONTINUE: engineering opportunity only (one small adapter experiment)"
    return "DISCONTINUE" if any(ok.values()) else "REDESIGN"


def markdown(R, verdict):
    o = ["# Results 001", "", f"**Outcome under the preregistered rule: {verdict}.**", "", "Generated by `python -m aware.report`. Values are % correct with 95% intervals; chance is 20%.", ""]
    for m, r in R.items():
        o += [f"## {m}", "", f"{r['lists']} test lists. Comprehension on untouched lists: {100 * r['comprehension']['clean']:.1f}%.", "", "Checks: " + "; ".join(f"{k}: {'yes' if v else 'NO'}" for k, v in r["checks"].items()) + ".", "", "| Preregistered test | Points | 95% interval | Holm p | Passed |", "|---|---|---|---|---|"]
        o += [f"| {t} | {100 * x['mean']:+.1f} | {100 * x['low']:+.1f} to {100 * x['high']:+.1f} | {x['p_holm']:.4f} | {'yes' if x['passed'] else 'no'} |" for t, x in r["tests"].items()]
        G = list(r["groups"])
        o += ["", "| | " + " | ".join(G) + " |", "|---" * (len(G) + 1) + "|"]
        o += [f"| {q} | " + " | ".join(pct(r["groups"][g][q]) for g in G) + " |" for q in r["groups"][G[0]]]
        o += ["", "| Condition | Strength | Median impact | report | pick any | linear, last token |", "|---|---|---|---|---|---|"]
        o += [f"| {c} | {x.get('alpha', '')} | {x['impact']:.4f} | {pct(x['report'])} | {pct(x['pick_any'])} | {pct(x['linear, last token'])} |" for c, x in r["cells"].items() if "impact" in x]
        o += [f"| {c} | | | {pct(r['cells'][c]['report'])} | {pct(r['cells'][c]['pick_any'])} | |" for c in ("sham", "visible")]
        o += ["", "Yes/no questions, primary cell against untouched (AUC, 0.5 is chance): " + "; ".join(f"{g}: noticed {x['noticed']:.2f}, unrelated factual question {x['factual_no']:.2f}" for g, x in r["yes_no"].items()) + "."]
        if r["observers"]:
            o += ["", "Text observers, primary cell: " + "; ".join(f"{g}, {n}: {pct(x)}" for g, z in r["observers"].items() for n, x in z.items()) + "."]
        o.append("")
    return "\n".join(o)


def main(folder="results/experiment_001"):
    warnings.filterwarnings("ignore")
    R = {os.path.basename(d): analyse(d) for d in sorted(glob.glob(os.path.join(folder, "*"))) if glob.glob(os.path.join(d, "raw", "test_*.json"))}
    verdict = decide(R)
    with open(os.path.join(folder, "results.json"), "w") as f:
        json.dump(dict(verdict=verdict, models=R), f, indent=1, default=lambda x: x.item())
    with open(os.path.join(folder, "RESULTS.md"), "w") as f:
        f.write(markdown(R, verdict) + "\n")
    print(markdown(R, verdict))


if __name__ == "__main__":
    main(*sys.argv[1:])
