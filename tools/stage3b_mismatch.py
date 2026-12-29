"""Why does one re-measured figure differ (network 12, 8 visits after the reversal, whole-life energy)? Reads saved files only.

    python tools/stage3b_mismatch.py
"""
import json
import pathlib
import sys

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
import verify_stage3b as V  # noqa: E402
from aware_mind import learn, stage3b  # noqa: E402
from aware_mind.semantic import Claims, evidence, load_reader  # noqa: E402

SEED, AFTER = 12, 8


def main():
    c = json.loads(stage3b.CONFIG.read_text(encoding="utf-8"))
    dev, out = "cuda" if torch.cuda.is_available() else "cpu", ROOT / "results" / "mind_stage3b"
    core, _ = learn.load(ROOT / c["network"].format(seed=SEED), dev)
    reader, _ = load_reader(out / f"reader_{SEED}.pt", dev)
    base, _, _, new, _ = stage3b.regions_for(SEED, c)
    claims = Claims.load(out / f"claims_{SEED}_changed.pt").before(c["visited"] + AFTER)
    x1 = evidence(claims.counts(c["regions"], c["half_life"]), new["region"], new["traits"])
    with torch.no_grad(): h1 = reader(x1.to(dev))
    meals = [m for m in V.saved_meals(out / f"claims_{SEED}_changed.pt") if m[2] < c["visited"] + AFTER]
    never = V.regions(base)[2]
    x2 = torch.tensor(V.shown(V.counts(meals, c["half_life"]), never))
    h2, _ = V.reader_from(out / f"reader_{SEED}.pt")(x2.numpy())
    born = 5 - new["good"]
    print(f"shown to the reader: largest difference {float((x1 - x2).abs().max()):.3g}, in {int(((x1 - x2).abs() > 0).any(2).any(1).sum())} of {len(x1)} places")
    print(f"starting state: largest difference {float((h1 - h2).abs().max()):.3g}, in {int(((h1 - h2).abs() > 0).any(2)[0].sum())} places")

    def run(h): return stage3b.visit(core, born, base + 3, dev, h=h)["r"].double().sum(1).cpu()

    def again(h): return torch.tensor(V.live(core, born.numpy(), base + 3, h=h)[1]).double().sum(1)

    ways = {"run's state, run's life loop": run(h1), "run's state, run's loop again": run(h1), "run's state, re-check's life loop": again(h1),
            "re-check's state, run's life loop": run(h2), "re-check's state, re-check's loop": again(h2)}
    first = ways["run's state, run's life loop"]
    for name, e in ways.items():
        print(f"{name}: mean energy {float(e.mean()):.6f}; lives unlike the first {int((e != first).sum())} of {len(e)}")


    A, B = stage3b.visit(core, born, base + 3, dev, h=h1), stage3b.visit(core, born, base + 3, dev, h=h2)
    for key, what in (("a", "action"), ("ate", "meal")):
        unlike = (A[key] != B[key]).cpu()
        if unlike.any():
            t = int(unlike.any(0).float().argmax())
            print(f"first step with a different {what}: {t} of {unlike.shape[1]}, in {int(unlike[:, t].sum())} of {len(unlike)} places; "
                  f"places unlike at any step: {int(unlike.any(1).sum())}")


if __name__ == "__main__": main()
