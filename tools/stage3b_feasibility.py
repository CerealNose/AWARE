"""Before the pass rules are fixed: can one reader use claims to choose at new places at all? One trial reader for network 11, trained
and judged by the stage 3b code on development regions that scoring never uses, with other training seeds than the scored readers.
The check passes if at least 80% of first meals at new places are right with true claims.

This is the third practice run. Older meals count half as much every 2 visits (config half_life), a fixed setting, not a
learned one. The first run used 8; the second added rule changes to practice and did not help. Their results are kept.

    python tools/stage3b_feasibility.py
"""
import json
import pathlib
import sys
import time

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aware_mind import learn, stage3, stage3b  # noqa: E402
from aware_mind.semantic import ClaimReader  # noqa: E402

DEV_REGIONS, TRIAL_SEED, NETWORK = 985_000, 111, 11


def main():
    c = json.loads(stage3b.CONFIG.read_text(encoding="utf-8"))
    c["test_seed"] = DEV_REGIONS
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = ROOT / "results" / "mind_stage3b"; out.mkdir(parents=True, exist_ok=True)
    def say(x):
        line = f"{time.strftime('%H:%M:%S')} {x}"; print(line, flush=True)
        with open(out / "practice_3_log.txt", "a", encoding="utf8") as f: f.write(line + "\n")
    if dev == "cuda" and not stage3.card_is_free(say): return say("the card is busy: nothing was started")
    say(f"pass check on {torch.cuda.get_device_name() if dev == 'cuda' else 'processor'}, network B seed {NETWORK}, development regions {DEV_REGIONS}")
    core, _ = learn.load(ROOT / c["network"].format(seed=NETWORK), dev)
    torch.manual_seed(TRIAL_SEED)
    reader = ClaimReader(state=core.size).to(dev)
    reader, hist = stage3b.train_reader(core, reader, TRIAL_SEED, c, dev, c["updates"], c["worlds"], log=lambda r: r["update"] % 25 == 0 and say(f"trial reader: update {r['update']}, first meal right {r['first_meal_right']:.0%}, early energy {r['early']:.2f}"))
    store, changed, visited = stage3b.gather(core, NETWORK, c, dev)
    D = stage3b.judge(core, reader, NETWORK, c, dev, store, changed)
    for name, m in D.items():
        if isinstance(m, dict): say(f"{name}: first meal right {m['first_meal_right']:.1%}, early energy {m['early']:.2f}, energy {m['energy']:.1f}, rule of thumb {m['rule_of_thumb']:.1%}")
    say(f"leaned most on the deciding trait at {D['leaned_on_deciding_trait']:.1%} of new places")
    found = D["true"]["first_meal_right"]
    say(f"with claims: {found:.1%} of first meals right at new places; a pass is {'possible' if found >= c['criteria']['first_meal_right'] else 'NOT shown to be possible'} (80% needed)")
    last, within = max(c["after_change"]), c["criteria"]["recovery_within"]
    after = D[f"changed_after_{last}"]["first_meal_right"]
    say(f"{last} visits after the change: {after:.1%} against {found:.1%} before; on these regions the rule-change mark is {'met' if after >= found - within else 'NOT met'}")
    say(f"early energy, true minus empty claims: {D['true']['early'] - D['empty']['early']:+.2f}")
    (out / "practice_3.json").write_text(json.dumps(dict(network=f"B_{NETWORK}", device=dev, development_regions=DEV_REGIONS, training_seed=TRIAL_SEED, visited=visited, history=hist, **D), indent=1))


if __name__ == "__main__": main()
