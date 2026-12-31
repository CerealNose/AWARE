"""Looked at after the stop rule had fired, and changing nothing in it. The rule compared fixed half-lives only. On the same stored
meals: how much would a counting rule gain if it were told when each region's rule changed, and how sure is the stop verdict?

    python tools/stage3e_headroom.py                run
    python tools/stage3e_headroom.py --rehearse     a tiny pass with an untrained network, to find crashes
"""
import argparse
import json
import pathlib
import sys
import tempfile
import time

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aware_mind import learn
from aware_mind.core import Core
from aware_mind.forget import lived_store, new_places, noisy, rule_at, stream
from aware_mind.semantic import Claims, evidence, good, rule_of_thumb
from aware_mind.stage3 import card_is_free

name = lambda h: "never" if h is None else f"{h:g}"


def right_by_region(store, s, at, half_life, region, traits):
    """The counting rule's share of right choices in each region (half where the counts do not say)."""
    n = len(s["trait"])
    said = rule_of_thumb(evidence(store.counts(n, half_life), region, traits))
    born = good(rule_at(s, at), region, traits)
    return torch.where(said == 0, .5, (said == born).float()).reshape(n, -1).mean(1)


def since_change(store, s, at):
    """Only the meals eaten since each region's rule last changed."""
    keep = store.rows["visit"] < at
    if s["period"]:
        phase = s["phase"][store.rows["region"]]
        keep &= (store.rows["visit"] + phase) // s["period"] == (at + phase) // s["period"]
    return Claims({k: v[keep] for k, v in store.rows.items()})


def shortfall(acc):
    """acc is (half-lives, conditions): the stop rule's figure, the best single half-life's worst gap to a condition's best."""
    return (acc.max(0).values - acc).max(1).values.min()


def main():
    a = argparse.ArgumentParser(); a.add_argument("--rehearse", action="store_true"); a = a.parse_args()
    c = json.loads((ROOT / "configs" / "mind_stage3e.json").read_text(encoding="utf-8"))
    f, out = c["feasibility"], ROOT / "results" / "mind_stage3e"
    if a.rehearse: out, f = pathlib.Path(tempfile.mkdtemp()), dict(f, regions=8, seed=990_000)
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    say = lambda x: print(f"{time.strftime('%H:%M:%S')} {x}", flush=True)
    if dev == "cuda" and not card_is_free(say): return say("the card is busy: nothing was started")
    if a.rehearse: torch.manual_seed(0); core = Core(192, 192, True).to(dev).eval()
    else: core, _ = learn.load(ROOT / c["network"].format(seed=f["network_seed"]), dev)
    checkpoints = list(range(c["checkpoint_every"], c["visits"] + 1, c["checkpoint_every"]))
    fixed, told, conditions = [], [], []
    for i, period in enumerate(c["periods"]):
        base = f["seed"] + 100 * i
        rng = torch.Generator().manual_seed(base)
        s = stream(f["regions"], c["visits"], period, rng)
        region, traits = new_places(s, c["new_per_region"], rng)
        store, _ = lived_store(core, s, c["meals"], noisy(c["reliability"], c["life"]), base + 1, dev)
        fixed.append(torch.stack([sum(right_by_region(store.before(k), s, k, h, region, traits) for k in checkpoints) / len(checkpoints) for h in c["half_lives"]]))
        told.append(sum(right_by_region(since_change(store, s, k), s, k, None, region, traits) for k in checkpoints) / len(checkpoints))
        conditions.append(f"every {period}" if period else "never")
    fixed, told = torch.stack(fixed, 1).double(), torch.stack(told).double()  # (half-lives, conditions, regions), (conditions, regions)
    acc, ref = fixed.mean(2), told.mean(1)
    saved = out / "feasibility.json"
    if saved.exists() and not a.rehearse:
        was = json.loads(saved.read_text())["mean"]
        say(f"same meals as the check: largest difference from its figures {max(abs(float(acc[j, i]) - was[name(h)][k]) for j, h in enumerate(c['half_lives']) for i, k in enumerate(conditions)):.2g}")
    one = int(acc.mean(1).argmax())
    say(f"best single half-life on average: {name(c['half_lives'][one])}")
    for i, k in enumerate(conditions):
        say(f"changes {k}: that half-life {float(acc[one, i]):.1%}, the condition's own best fixed one {float(acc[:, i].max()):.1%}, told when changes happen {float(ref[i]):.1%}")
    gain_rate, gain_told = float(acc.max(0).values.mean() - acc[one].mean()), float(ref.mean() - acc[one].mean())
    say(f"averaged over conditions, gain over the single half-life: picking each condition's best {100 * gain_rate:+.1f} points; told when changes happen {100 * gain_told:+.1f} points")
    g, n = torch.Generator().manual_seed(f["seed"] + 999), fixed.shape[2]
    draws = torch.stack([shortfall(torch.stack([fixed[:, i, torch.randint(0, n, (n,), generator=g)].mean(1) for i in range(len(conditions))], 1)) for _ in range(5000)])
    low, high = (float(x) for x in torch.quantile(draws, torch.tensor([.025, .975], dtype=torch.double)))
    over = float((draws > f["within"]).double().mean())
    say(f"the stop figure was {100 * float(shortfall(acc)):.1f} points (stops at {100 * f['within']:.0f} or less); resampling regions 95% of draws fall between {100 * low:.1f} and {100 * high:.1f}, and {over:.0%} are over the line")
    (out / "headroom.json").write_text(json.dumps(dict(conditions=conditions, half_lives=[name(h) for h in c["half_lives"]], fixed=acc.tolist(), told=ref.tolist(), best_single=name(c["half_lives"][one]), gain_from_choosing_rate=gain_rate, gain_from_being_told=gain_told, shortfall=float(shortfall(acc)), shortfall_interval=[low, high], share_of_draws_over_the_line=over), indent=1))


if __name__ == "__main__": main()
