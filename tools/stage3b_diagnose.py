"""What is the reader shown, before and after a rule is reversed? Practice regions only; nothing is trained or scored.

    python tools/stage3b_diagnose.py
"""
import json
import pathlib
import sys
import time

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aware_mind import learn, stage3b  # noqa: E402
from aware_mind.semantic import evidence, good, swapped  # noqa: E402

DEV_REGIONS, NETWORK = 985_000, 11


def main():
    c = json.loads(stage3b.CONFIG.read_text(encoding="utf-8"))
    c["test_seed"] = DEV_REGIONS
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    core, _ = learn.load(ROOT / c["network"].format(seed=NETWORK), dev)
    store, changed, _ = stage3b.gather(core, NETWORK, c, dev)
    _, rule, _, new, _ = stage3b.regions_for(NETWORK, c)
    n, half = c["regions"], c["half_life"]
    deciding = torch.zeros(len(new["region"]), 3, dtype=torch.bool)
    deciding[torch.arange(len(deciding)), rule["trait"][new["region"]]] = True
    visits = n * c["visited"]
    fed, harmed = int((store.rows["outcome"] > 0).sum()), int((store.rows["outcome"] < 0).sum())
    out = dict(network=f"B_{NETWORK}", development_regions=DEV_REGIONS, fed_meals_per_visit=fed / visits, harmed_meals_per_visit=harmed / visits, conditions={})
    stages = [("no change", store, rule)] + [(f"{k} visits after the reversal", changed.before(c["visited"] + k), swapped(rule)) for k in c["after_change"]]
    for label, claims, now, h in [(f"{name}, half-life {h}", claims, now, h) for h in (half, 4, 2) for name, claims, now in stages]:
        x = evidence(claims.counts(n, h), new["region"], new["traits"])
        a_good = (good(now, new["region"], new["traits"]) == 2)[:, None]
        right, wrong = torch.where(a_good, x[..., 0], x[..., 1]), torch.where(a_good, x[..., 1], x[..., 0])
        out["conditions"][label] = {kind: dict(good_berry=float(right[at].mean()), bad_berry=float(wrong[at].mean()), good_ahead=float((right[at] > wrong[at]).float().mean())) for kind, at in (("deciding trait", deciding), ("other traits", ~deciding))}
    lines = [f"{time.strftime('%H:%M:%S')} meals per visit: {out['fed_meals_per_visit']:.1f} fed, {out['harmed_meals_per_visit']:.1f} harmed"]
    for name, d in out["conditions"].items():
        for kind, v in d.items(): lines.append(f"{name}, {kind}: score of the good berry {v['good_berry']:+.2f}, of the bad berry {v['bad_berry']:+.2f}, good one ahead at {v['good_ahead']:.0%} of places")
    print("\n".join(lines))
    folder = ROOT / "results" / "mind_stage3b"; folder.mkdir(parents=True, exist_ok=True)
    (folder / "diagnosis.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__": main()
