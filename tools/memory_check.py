"""After a stretch with no berries, do the stage 1b cores forget which berry was good, or expect the rule to have swapped by then?

Written after stage 1b was scored. It trains nothing and changes no criterion. Same test as evaluate.retention, but the empty stretch starts at
different times of life, and what the core expects of BOTH berries is kept. In training the rule swaps once, at some step from 60 to 139. A core that
has learned this should expect the same berry when the stretch ends before step 60, and the other one when it ends late, whatever its length.

    python tools/memory_check.py [CARD]     # part of the graphics card's name, default 4060

Writes results/mind_stage1b/memory_check.json. It stops unless the card first reproduces figures saved for one core.
"""
import json
import os
import pathlib
import subprocess
import sys
from dataclasses import replace

CARD = sys.argv[1] if len(sys.argv) > 1 else "4060"
cards = subprocess.run(["nvidia-smi", "--query-gpu=name,uuid,memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True).stdout.strip().splitlines()
print("cards (name, id, MiB used, MiB total, % busy):", *cards, sep="\n  ", flush=True)
chosen = [[x.strip() for x in c.split(",")] for c in cards if CARD in c]
if not chosen: raise SystemExit(f"no card with {CARD} in its name is visible; nothing was run")
if int(chosen[0][2]) > 2000 or int(chosen[0][4]) > 30: raise SystemExit(f"{chosen[0][0]} is in use; nothing was run")
os.environ["CUDA_VISIBLE_DEVICES"] = chosen[0][1]

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch  # noqa: E402

from aware_mind import evaluate, learn  # noqa: E402
from aware_mind.world import TRAIN, Valley  # noqa: E402

OUT, DEV = ROOT / "results" / "mind_stage1b", "cuda"
SPELLS = ((34, 25), (60, 25), (100, 25), (9, 50), (60, 50))  # (step at which the berries vanish, empty steps)


@torch.no_grad()
def spell(core, n, seed, start, wait):
    w, rng = Valley(n, replace(TRAIN, changes=((10_000, 10_001),), life=1000), seed, DEV), torch.Generator(device=DEV).manual_seed(seed + 3)
    obs, h = w.observe(), core.start(n, DEV)
    done, met = torch.zeros(n, dtype=torch.bool, device=DEV), torch.zeros(n, dtype=torch.bool, device=DEV)
    first = torch.zeros(n, dtype=torch.long, device=DEV)
    for t in range(start + wait + 60):
        if t == start: w.grid[w.grid >= 2] = 0; obs = w.observe()
        if t == start + wait:
            e, good = evaluate.expectation(core, h, w.last_action, w.last, w.taste), w.good
            knows = (e[:, 0] > e[:, 1]) == (good == 2)
            of_good, of_bad = torch.where(good == 2, e[:, 0], e[:, 1]), torch.where(good == 2, e[:, 1], e[:, 0])
            for _ in range(w.rules.berries): w._place(w.row, 2); w._place(w.row, 3)
            obs = w.observe()
        y, h = core(obs[:, None], h)
        obs, _, ate, _ = w.step(torch.multinomial(core.act(y[:, 0]).softmax(-1), 1, generator=rng)[:, 0])
        if t < start: met |= ate > 0
        if t >= start + wait: new = (ate > 0) & ~done; first[new] = ate[new]; done |= new
    mean = lambda x: float(x[met].float().mean())
    return dict(probe_step=start + wait, had_eaten=float(met.float().mean()), expects_right=float(knows.float().mean()), expects_right_had_eaten=mean(knows),
                p_good=mean(of_good), p_bad=mean(of_bad), both_under_half=mean((of_good < .5) & (of_bad < .5)), first_meal_right=float((first == w.good)[done].float().mean()))


def main():
    conf = json.loads((ROOT / "configs" / "mind_stage1b.json").read_text())
    n, base, seeds = conf["lives"], conf["test_seed"], conf["seeds"]
    load = lambda v, s: (learn.load(OUT / f"{v}_{s}.pt", DEV)[0], json.loads((OUT / f"{v}_{s}.json").read_text()))
    print("running on", torch.cuda.get_device_name(), flush=True)
    s = seeds[0]
    core, run = load("B", s)
    lives = evaluate.hand_written_lives(TRAIN, n, base + s + 50_000, DEV)
    gap = {"shared outcome": abs(evaluate.foresight(core, lives)["outcome"] - run["test"]["same rules"]["shared"]["outcome"])}
    for wait in (25, 50):
        mine, saved = spell(core, n, base + s, 60, wait), run["extra"]["retention"][str(wait)]
        for k in ("expects_right", "first_meal_right"): gap[f"{k} after {wait}"] = abs(mine[k] - saved[k])
    ok = gap["shared outcome"] <= .002 and max(gap.values()) <= .02
    print(f"difference from the figures saved for B {s}:", {k: round(v, 5) for k, v in gap.items()}, "-> match" if ok else "-> NO MATCH", flush=True)
    if not ok: raise SystemExit(1)
    out = {"card": torch.cuda.get_device_name(), "differences_from_saved": gap, "runs": {}}
    for v in ("A", "B"):
        for s in seeds:
            core, _ = load(v, s)
            rows = out["runs"][f"{v}_{s}"] = {f"{start}+{wait}": spell(core, n, base + s, start, wait) for start, wait in SPELLS}
            print(v, s, " ".join(f"| {k}: {x['expects_right_had_eaten']:.0%}" for k, x in rows.items()), flush=True)
    (OUT / "memory_check.json").write_text(json.dumps(out, indent=1))
    print("finished")


if __name__ == "__main__": main()
