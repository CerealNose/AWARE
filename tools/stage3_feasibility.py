"""Before any reader is trained: can a frozen version-B network use a remembered starting state at all? Development lives only,
never used in scoring. Four starting states, each judged by the first meal on a visit to the same place:
the blank one; the network's own state just after its first fed meal; its own state after its last fed meal; and one trained state
for each kind of good berry, told which is good (an upper bound that no store is given).

    python tools/stage3_feasibility.py [--seed 11] [--updates 300] [--lives 1024]
"""
import argparse
import json
import pathlib
import sys
import time

import torch
from torch import nn

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aware_mind import learn, stage3  # noqa: E402

DEV_LIVES = 960_000


class Told(nn.Module):
    """One trained starting state for each kind of good berry."""
    def __init__(s, state=192):
        super().__init__()
        s.state = nn.Parameter(torch.zeros(2, state))

    def forward(s, x): return torch.tanh(x @ s.state)[None]


def told(seen, born): return nn.functional.one_hot(born - 2, 2).float()


@torch.no_grad()
def own_states(core, lived):
    """The network's state just after the first and after the last meal that fed it, and the kind eaten at the first."""
    n, T = lived["r"].shape
    h = core.start(n, lived["r"].device)
    first, last = torch.zeros_like(h[0]), torch.zeros_like(h[0])
    have, kind = torch.zeros(n, dtype=torch.bool, device=h.device), torch.zeros(n, dtype=torch.long, device=h.device)
    for t in range(T):
        _, h = core(lived["obs"][:, t:t + 1], h)
        if not t: continue
        fed = lived["r"][:, t - 1] > 0  # felt in this observation
        new = fed & ~have
        first[new], kind[new], have = h[0][new], lived["ate"][:, t - 1][new], have | new
        last[fed] = h[0][fed]
    return first[None], last[None], kind, have


def main():
    a = argparse.ArgumentParser(); a.add_argument("--seed", type=int, default=11); a.add_argument("--updates", type=int, default=300); a.add_argument("--lives", type=int, default=1024); a.add_argument("--worlds", type=int, default=256)
    a = a.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = ROOT / "results" / "mind_stage3"; out.mkdir(parents=True, exist_ok=True)
    say = lambda x: print(f"{time.strftime('%H:%M:%S')} {x}", flush=True)
    if dev == "cuda" and not stage3.card_is_free(say): return say("the card is busy: nothing was started")
    say(f"feasibility check on {torch.cuda.get_device_name() if dev == 'cuda' else 'processor'}, network B seed {a.seed}, development lives {DEV_LIVES}")
    core, _ = learn.load(ROOT / "results" / "mind_stage1b" / f"B_{a.seed}.pt", dev)
    torch.manual_seed(a.seed)
    lived, born = stage3.visit(core, a.lives, DEV_LIVES + 1, dev)
    first, last, kind, have = own_states(core, lived)
    def score(h, good, keep=None):
        second, _ = stage3.visit(core, a.lives, DEV_LIVES + 2, dev, born=good, h=h)
        return stage3.measures(second, 50, keep)
    D = {"blank": score(None, born), "own state after first fed meal": score(first, torch.where(have, kind, born), have), "own state after last fed meal": score(last, born, have)}
    for k, m in D.items(): say(f"{k}: first meal right {m['first_meal_right']:.1%}, early energy {m['early']:.2f}, energy {m['energy']:.1f}")
    reader, hist = stage3.train_reader(core, Told(core.size).to(dev), told, a.seed, dev, a.updates, a.worlds, log=lambda r: r["update"] % 25 == 0 and say(f"trained states: update {r['update']}, first meal right {r['first_meal_right']:.0%}, early energy {r['early']:.2f}"))
    with torch.no_grad(): D["trained state for each good berry"] = score(reader(told(None, born)), born)
    m = D["trained state for each good berry"]
    say(f"trained states: first meal right {m['first_meal_right']:.1%}, early energy {m['early']:.2f}, energy {m['energy']:.1f}")
    best = max(v["first_meal_right"] for k, v in D.items() if k != "blank")
    say(f"best remembered state: {best:.1%}; a pass is {'possible' if best >= .8 else 'NOT shown to be possible'} (80% needed)")
    (out / "feasibility.json").write_text(json.dumps(dict(network=f"B_{a.seed}", device=dev, updates=a.updates, lives=a.lives, results=D, history=hist), indent=1))


if __name__ == "__main__": main()
