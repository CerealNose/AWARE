"""Before anything is built: is there room to win by forgetting better? Changes come at unpredictable times. The counting rule at its
best single half-life is set against an exact observer that knows how often changes come, but not when, and can only forget. If the
observer is not ahead by the set margin, stage 3f stops. The verdict uses that observer alone, averaged both over all conditions and
over the changing ones only; the other figures are reported.

    python tools/stage3f_check.py                run on the practice regions named in the configuration
    python tools/stage3f_check.py --rehearse     a tiny pass with an untrained network, to find crashes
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
from aware_mind.forget import new_places, noisy
from aware_mind.spot import beliefs, counting_says, likelihoods, lived_store, observer_says, right_by_region, since_change, stream
from aware_mind.stage3 import card_is_free, digest

name = lambda h: "never" if h is None else f"{h:g}"
called = lambda rate: f"1 in {1 / rate:.0f}" if rate else "never"


def measure(core, c, rate, regions, seed, dev):
    """One condition: every method's share of right choices in each region, averaged over the checkpoints."""
    rng = torch.Generator().manual_seed(seed)
    s = stream(regions, c["visits"], rate, rng)
    region, traits = new_places(s, c["new_per_region"], rng)
    store, short = lived_store(core, s, c["meals"], noisy(c["reliability"], c["life"]), seed + 1, dev)
    checkpoints = list(range(c["checkpoint_every"], c["visits"] + 1, c["checkpoint_every"]))
    mean = lambda says: sum(right_by_region(says(k), s, k, region, traits) for k in checkpoints) / len(checkpoints)
    like = likelihoods(store, regions, c["visits"], c["reliability"])

    def observer(assumed, swaps=False):
        held = beliefs(like, assumed, swaps)
        return mean(lambda k: observer_says(held[:, k], region, traits))

    return dict(
        fixed=torch.stack([mean(lambda k: counting_says(store.before(k), regions, h, region, traits)) for h in c["half_lives"]]),
        told=mean(lambda k: counting_says(since_change(store, s, k), regions, None, region, traits)),
        forgets=observer(rate),
        other={a: observer(a) for a in c["check"]["other_rates"]},
        swaps=observer(rate, True),
        meals=dict(stored=len(store), visits_with_fewer=short, changes=int(s["change"][:, :c["visits"]].sum())),
    )


def main():
    a = argparse.ArgumentParser(); a.add_argument("--rehearse", action="store_true"); a = a.parse_args()
    c = json.loads((ROOT / "configs" / "mind_stage3f.json").read_text(encoding="utf-8"))
    f, out = c["check"], ROOT / "results" / "mind_stage3f"
    if a.rehearse: out, f = pathlib.Path(tempfile.mkdtemp()), dict(f, regions=8, seed=990_000)
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    say = lambda x: print(f"{time.strftime('%H:%M:%S')} {x}", flush=True)
    if dev == "cuda" and not card_is_free(say): return say("the card is busy: nothing was started")
    if a.rehearse: torch.manual_seed(0); core = Core(192, 192, True).to(dev).eval()
    else: core, _ = learn.load(ROOT / c["network"].format(seed=f["network_seed"]), dev)
    say(f"stage 3f check on {torch.cuda.get_device_name() if dev == 'cuda' else 'processor'}; spot.py {digest('aware_mind/spot.py')}, config {digest('configs/mind_stage3f.json')}")
    conditions, got = [called(r) for r in c["rates"]], []
    for i, rate in enumerate(c["rates"]):
        g = measure(core, c, rate, f["regions"], f["seed"] + 100 * i, dev)
        got.append(g)
        say(f"changes {conditions[i]}: {g['meals']['stored']} meals stored, {g['meals']['visits_with_fewer']} visits had fewer than {c['meals']}; "
            + ", ".join(f"half-life {name(h)} {float(g['fixed'][j].mean()):.1%}" for j, h in enumerate(c["half_lives"])))

    fixed = torch.stack([g["fixed"] for g in got], 1)  # (half-lives, conditions, regions)
    forgets = torch.stack([g["forgets"] for g in got])  # (conditions, regions)
    acc = fixed.mean(2)
    one = int(acc.mean(1).argmax())
    say(f"best single half-life on average: {name(c['half_lives'][one])}")
    for i, k in enumerate(conditions):
        say(f"changes {k}: that half-life {float(acc[one, i]):.1%}; observer that only forgets {float(forgets[i].mean()):.1%}; "
            f"observer that knows a change swaps {float(got[i]['swaps'].mean()):.1%}; told when changes happen {float(got[i]['told'].mean()):.1%}")
    gain = float(forgets.mean() - acc[one].mean())

    changing = [i for i, r in enumerate(c["rates"]) if r]  # the plan does not say whether "no change" counts, so both ways are judged
    two = int(acc[:, changing].mean(1).argmax())
    gain_changing = float((forgets[changing].mean(1) - acc[two, changing]).mean())

    g0, n = torch.Generator().manual_seed(f["seed"] + 999), fixed.shape[2]
    draws, draws_changing = [], []
    for _ in range(5000):
        pick = [torch.randint(0, n, (n,), generator=g0) for _ in conditions]
        fx = torch.stack([fixed[:, i, p].mean(1) for i, p in enumerate(pick)], 1)
        fo = torch.stack([forgets[i, p].mean() for i, p in enumerate(pick)])
        draws.append(float(fo.mean() - fx.mean(1).max()))
        draws_changing.append(float(fo[changing].mean() - fx[:, changing].mean(1).max()))

    def spread(values):
        d = torch.tensor(values, dtype=torch.float64)
        low, high = (float(x) for x in torch.quantile(d, torch.tensor([.025, .975], dtype=torch.float64)))
        return low, high, float((d < f["gain"]).double().mean())

    low, high, under = spread(draws)
    low2, high2, under2 = spread(draws_changing)

    tuned = [max(f["other_rates"], key=lambda r: float(g["other"][r].mean())) for g in got]
    tuned_gain = float(sum(max(float(g["forgets"].mean()), float(g["other"][r].mean())) for g, r in zip(got, tuned)) / len(got) - acc[one].mean())
    swap_gain = float(sum(float(g["swaps"].mean()) for g in got) / len(got) - acc[one].mean())
    told_gain = float(sum(float(g["told"].mean()) for g in got) / len(got) - acc[one].mean())
    say(f"gain over that half-life, all conditions: observer that only forgets {100 * gain:+.1f} points (95% of resamples {100 * low:+.1f} to {100 * high:+.1f}; {under:.0%} under the {100 * f['gain']:.0f}-point line)")
    say(f"gain over the best half-life for changing conditions only ({name(c['half_lives'][two])}): {100 * gain_changing:+.1f} points (95% of resamples {100 * low2:+.1f} to {100 * high2:+.1f}; {under2:.0%} under the line)")
    say(f"reported only, all conditions: with its assumed rate chosen to suit each condition {100 * tuned_gain:+.1f}; knowing a change swaps {100 * swap_gain:+.1f}; told when changes happen {100 * told_gain:+.1f}")
    passes = [gain >= f["gain"], gain_changing >= f["gain"]]
    go = all(passes)
    say("VERDICT: GO ON, there is room to win" if go else "VERDICT: STOP, too little room to win" if not any(passes) else "VERDICT: UNDECIDED, the two ways of averaging disagree")
    (out / "check.json").write_text(json.dumps(dict(
        settings=f, conditions=conditions, half_lives=[name(h) for h in c["half_lives"]], best_single=name(c["half_lives"][one]), fixed=acc.tolist(),
        forgets=forgets.mean(1).tolist(), swaps=[float(g["swaps"].mean()) for g in got], told=[float(g["told"].mean()) for g in got],
        other_rates={f"{r:g}": [float(g["other"][r].mean()) for g in got] for r in f["other_rates"]}, meals=[g["meals"] for g in got],
        gain=gain, gain_interval=[low, high], share_of_draws_under=under, best_single_changing=name(c["half_lives"][two]), gain_changing=gain_changing,
        gain_changing_interval=[low2, high2], share_of_draws_under_changing=under2, gain_tuned=tuned_gain, gain_swaps=swap_gain, gain_told=told_gain, go=go), indent=1))


if __name__ == "__main__": main()
