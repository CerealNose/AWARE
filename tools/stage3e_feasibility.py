"""Before anything is built: does the right forgetting speed depend on how often the rules change? The counting rule, with no reader
and no learning, is tried at fixed half-lives on noisy, brief visits lived by network 11. If one half-life comes within the set margin
of every condition's best, learning the speed has nothing to add and stage 3e stops.

    python tools/stage3e_feasibility.py                run on the scratch regions named in the configuration
    python tools/stage3e_feasibility.py --rehearse     a tiny pass with an untrained network, to find crashes
"""
import argparse
import json
import pathlib
import sys
import time

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aware_mind import learn
from aware_mind.core import Core
from aware_mind.forget import counting_right, lived_store, new_places, noisy, one_rate_verdict, stream
from aware_mind.stage3 import card_is_free, digest

name = lambda h: "never" if h is None else f"{h:g}"


def main():
    a = argparse.ArgumentParser(); a.add_argument("--rehearse", action="store_true"); a = a.parse_args()
    c = json.loads((ROOT / "configs" / "mind_stage3e.json").read_text(encoding="utf-8"))
    f, out = c["feasibility"], ROOT / "results" / "mind_stage3e"
    if a.rehearse:
        import tempfile
        out, f = pathlib.Path(tempfile.mkdtemp()), dict(f, regions=8, seed=990_000)
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    say = lambda x: print(f"{time.strftime('%H:%M:%S')} {x}", flush=True)
    if dev == "cuda" and not card_is_free(say): return say("the card is busy: nothing was started")
    if a.rehearse: torch.manual_seed(0); core = Core(192, 192, True).to(dev).eval()
    else: core, _ = learn.load(ROOT / c["network"].format(seed=f["network_seed"]), dev)
    say(f"stage 3e feasibility on {torch.cuda.get_device_name() if dev == 'cuda' else 'processor'}; forget.py {digest('aware_mind/forget.py')}, config {digest('configs/mind_stage3e.json')}")
    checkpoints = list(range(c["checkpoint_every"], c["visits"] + 1, c["checkpoint_every"]))
    curves, meals = {name(h): {} for h in c["half_lives"]}, {}
    for i, period in enumerate(c["periods"]):
        base = f["seed"] + 100 * i
        rng = torch.Generator().manual_seed(base)
        s = stream(f["regions"], c["visits"], period, rng)
        region, traits = new_places(s, c["new_per_region"], rng)
        store, short = lived_store(core, s, c["meals"], noisy(c["reliability"], c["life"]), base + 1, dev)
        cond = f"every {period}" if period else "never"
        meals[cond] = dict(stored=len(store), visits_with_fewer=short, fed=float((store.rows["outcome"] > 0).float().mean()))
        for h in c["half_lives"]:
            curves[name(h)][cond] = [counting_right(store, s, k, h, region, traits) for k in checkpoints]
        say(f"changes {cond}: {len(store)} meals stored, {short} visits had fewer than {c['meals']}; " + ", ".join(f"half-life {name(h)} {sum(curves[name(h)][cond]) / len(checkpoints):.1%}" for h in c["half_lives"]))
    acc = {h: {k: sum(v) / len(v) for k, v in m.items()} for h, m in curves.items()}
    v = one_rate_verdict(acc, f["within"])
    say("best half-life for each condition: " + ", ".join(f"changes {k}: {v['best_at'][k]} ({v['best'][k]:.1%})" for k in v["best"]))
    say(f"closest single half-life: {v['half_life']}, at worst {100 * v['shortfall']:.1f} points below a condition's best; the stop rule is {100 * f['within']:.0f} points or less")
    say("VERDICT: STOP, one fixed rate is enough" if v["enough"] else "VERDICT: GO ON, forgetting speed matters here")
    (out / "feasibility.json").write_text(json.dumps(dict(settings=f, checkpoints=checkpoints, meals=meals, curves=curves, mean=acc, verdict=v), indent=1))


if __name__ == "__main__": main()
