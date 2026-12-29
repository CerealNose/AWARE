"""Recompute the 15 planned comparisons from the raw run files, without using any code from aware_mind.stage1. Needs scipy.

    python tools/verify_stage1.py
"""
import json
import pathlib
import tarfile

import numpy as np
from scipy import stats

D = pathlib.Path(__file__).resolve().parents[1] / "results" / "mind_stage1"
with tarfile.open(D / "runs.tgz") as t: RUNS = {m.name: json.load(t.extractfile(m)) for m in t.getmembers() if m.isfile()}
SAVED = json.loads((D / "summary.json").read_text())["comparisons"]
FILES = {"standard": "standard", "W0.1": "W0.1", "W0.03": "W0.03", "NoP": "NoP", "outcome only": "outcome-only", "standard, large batch": "standard_large-batch", "NoP, large batch": "NoP_large-batch"}
MEASURES = {"energy": lambda m: m["score"], "adaptation": lambda m: m["adapted"], "view foreseen on shared lives": lambda m: m["shared"]["view"], "outcome foreseen on shared lives": lambda m: m["shared"]["outcome"]}


def values(name, measure): return np.array([MEASURES[measure](RUNS[f"{FILES[name]}_{s}.json"]["test"]["same rules"]) for s in range(1, 6)])


found = {}
for title in SAVED:
    left, measure = title.rsplit(", ", 1)
    a, b = left.split(" minus ")
    d = values(a, measure) - values(b, measure)
    half = stats.t.ppf(.975, 4) * d.std(ddof=1) / 5 ** .5
    found[title] = [d.mean(), d.mean() - half, d.mean() + half, stats.ttest_1samp(d, 0).pvalue]
worst, bad = 0., 0
for i, title in enumerate(sorted(found, key=lambda k: found[k][3])):
    worst = max(worst, min(1., found[title][3] * (len(found) - i)))
    s = SAVED[title]
    same = np.allclose([*found[title], worst], [s["mean"], s["low"], s["high"], s["p"], s["p_holm"]], atol=2e-3)
    bad += not same
    print(f"{'same' if same else 'DIFFERENT':9s} {title}: {found[title][0]:.3f} [{found[title][1]:.3f}, {found[title][2]:.3f}], Holm p {worst:.3f}")
print(f"{len(found)} comparisons, {bad} different")
raise SystemExit(bool(bad))
