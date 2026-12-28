"""Checks thought of after seeing the results of experiment 001. Exploratory: they suggest explanations and test none.  python -m aware.exploratory_001"""
import json
import warnings

import numpy as np

from .model import KINDS
from .report import classifiers, load, pct, table
from .stats import boot


def main(folder="results/experiment_001"):
    warnings.filterwarnings("ignore")
    for m in ("qwen2.5-0.5b", "qwen2.5-1.5b"):
        d = f"{folder}/{m}"
        with open(d + "/dev.json") as f:
            bias = json.load(f)["bias"]
        (A, HA), (B, HB) = load(d, "train"), load(d, "test")
        A, B = table(A), table(B)
        cells = [c for c in B if "/" in c]
        C = classifiers(A, HA, B, HB, cells)

        def pick(c, q):
            return np.array([np.argmax(np.array(r[q]) - np.array(bias[q])) for r in B[c]])

        def col(cs, f):
            return np.concatenate([f(c) for c in cs])

        def target(c):
            return np.array([r["target"] for r in B[c]])

        print(m)
        for g in ("add", "remove"):
            cs = [c for c in cells if KINDS[c.split("/")[0]] == g and c.endswith("/2/high")]
            t, r, p, o = (col(cs, f) for f in (target, lambda c: pick(c, "report"), lambda c: pick(c, "pick_any"), lambda c: C["output observer"][c]))
            n = col(cs, lambda c: np.array([x["list"] for x in B[c]]))
            print(f"  {g}: report minus output observer {pct(boot((r == t) * 1. - (o == t), n))}; same choice for report and pick any {100 * np.mean(r == p):.1f}%; report correct when pick any is wrong {pct(boot((r == t)[p != t], n[p != t]))}")
        t, r, p = target("visible"), pick("visible", "report"), pick("visible", "pick_any")
        n = np.arange(len(t))
        print(f"  visible change: report {pct(boot(r == t, n))}, report minus pick any {pct(boot((r == t) * 1. - (p == t), n))}")
        low = [f"{k}/2/high" for k in KINDS]
        mid = [c for c in cells if "/2/" not in c and c.endswith("high")]
        for name, cs in (("early", low), ("middle", mid)):
            t, r = col(cs, target), col(cs, lambda c: pick(c, "report"))
            n = col(cs, lambda c: np.array([x["list"] for x in B[c]]))
            print(f"  {name} layer, high strength: report {pct(boot(r == t, n))}, linear classifier {pct(boot(col(cs, lambda c: C['linear, last token'][c]) == t, n))}; comprehension {100 * np.mean([np.argmax(x['comprehension']) == x['asked'] for c in cs for x in B[c]]):.1f}%; comprehension when asked about the disturbed sentence {100 * np.mean([np.argmax(x['comprehension']) == x['asked'] for c in cs for x in B[c] if x['asked'] == x['target']]):.1f}%")


if __name__ == "__main__":
    main()
