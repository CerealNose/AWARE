"""POST-BUDGET comparison of the two report seeds:  python -m aware.exp002.posthoc_compare

Uses the frozen analysis on copies of the files. The preregistered results in results/experiment_002 are not changed."""
import json
import os
import shutil
import tempfile

from .report import analyse, privileged

RUN, OUT = "results/experiment_002", "results/experiment_002_post_budget"


def view(seeds):
    """Frozen analysis with only the given report seeds present."""
    with tempfile.TemporaryDirectory() as d:
        for n in os.listdir(RUN):
            if n.endswith(".json") and not n.startswith(("test_report_", "validation_report_")):
                shutil.copy(os.path.join(RUN, n), d)
        for i, seed in enumerate(seeds):
            shutil.copy(os.path.join(RUN, f"validation_report_{seed}.json"), os.path.join(d, f"validation_report_{i}.json"))
            shutil.copy(os.path.join(RUN if seed == 0 else OUT, f"test_report_{seed}.json"), os.path.join(d, f"test_report_{i}.json"))
        R = analyse(d)
        R["privileged"] = privileged(d)
    return R


def main():
    V = {"seed 0 (preregistered run)": view([0]), "seed 1 (post-budget)": view([1]), "both seeds (post-budget)": view([0, 1])}
    with open(os.path.join(OUT, "comparison.json"), "w") as f:
        json.dump(V, f, indent=1, default=lambda x: x.item())
    f = lambda x: f"{100 * x['mean']:.1f} [{100 * x['low']:.1f}, {100 * x['high']:.1f}]"
    o = ["# Experiment 002: seed comparison (POST-BUDGET)", "",
         "Report seed 1 was trained inside the two-hour limit but scored on the test lists after it, using the saved checkpoint and the frozen evaluation code, with no further training. "
         "**This does not change the preregistered outcome in [RESULTS.md](../experiment_002/RESULTS.md).** The controls still have one seed each. "
         "Values are % with 95% intervals over test lists; they do not include variation between training seeds. Both seeds share the model, data and training examples, so this is not an independent replication.",
         "", "| Test | " + " | ".join(V) + " |", "|---" * (len(V) + 1) + "|"]
    for k in V["both seeds (post-budget)"]["tests"]:
        o.append(f"| {k} | " + " | ".join(f"{f(R['tests'][k]['score'])}, {'pass' if R['tests'][k]['passed'] else 'fail'}" for R in V.values()) + " |")
    for k in ("P1 which part", "P2 effect on its answer"):
        cells = []
        for R in V.values():
            t = R["privileged"][k]
            ok = all(g["mean"] > 0 for g in t["gain"].values()) and t["score"]["low"] > t["chance"] and t.get("p_holm", 1) < .05
            cells.append(f"{f(t['score'])}, {'pass' if ok else 'fail'}")
        o.append(f"| {k} | " + " | ".join(cells) + " |")
    o += ["", "S4 and P2 are AUC x100. Pass/fail in the seed 1 and both-seed columns applies the preregistered rule after the fact and is descriptive only.", "",
          "## Gain over each rival (points)", "", "| Test and rival | " + " | ".join(V) + " |", "|---" * (len(V) + 1) + "|"]
    for k, t in V["both seeds (post-budget)"]["tests"].items():
        o += [f"| {k}: {r} | " + " | ".join(f(R["tests"][k]["gain"][r]) for R in V.values()) + " |" for r in t["gain"]]
    for k in ("P1 which part", "P2 effect on its answer"):
        o += [f"| {k}: {r} | " + " | ".join(f(R["privileged"][k]["gain"][r]) for R in V.values()) + " |" for r in V["both seeds (post-budget)"]["privileged"][k]["gain"]]
    keys = [q for q in V["both seeds (post-budget)"]["scores"]["report"] if q.startswith(("altered", "source", "part"))]
    o += ["", "## Trained report by condition", "", "| Score | " + " | ".join(V) + " |", "|---" * (len(V) + 1) + "|"]
    o += [f"| {q} | " + " | ".join(f(R["scores"]["report"][q]) for R in V.values()) + " |" for q in keys]
    o += ["", "Outcome label the rule would give: " + "; ".join(f"{k}: {R['outcome'].split(':')[0]}" for k, R in V.items()) + "."]
    with open(os.path.join(OUT, "COMPARISON.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(o) + "\n")
    print("\n".join(o))


if __name__ == "__main__":
    main()
