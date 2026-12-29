"""How well can meal outcomes be foreseen on the shared lives by a perfect memory of the last meal?

Such a predictor guesses at the first meal of a life and is wrong at the first meal after an unannounced change.
It is not a limit: see `prediction_ceiling.py`. Written after seed 1 was scored. It changes no criterion.    python tools/prediction_reference.py
"""
import torch

from aware_mind import evaluate, world


def reference(rules, seeds=range(1, 6), lives=1024):
    out, coin = [], torch.Generator().manual_seed(0)
    for s in seeds:
        L = evaluate.hand_written_lives(rules, lives, 750_000 + s)
        good, right = torch.zeros(lives, dtype=torch.long), torch.zeros(L["ate"].shape)
        for t in range(L["ate"].shape[1]):
            a, r = L["ate"][:, t], L["r"][:, t]
            says_fed = torch.where(good == 0, torch.rand(lives, generator=coin) < .5, a == good)
            right[:, t] = (says_fed == (r > 0)).float()
            good = torch.where(r > 0, a, torch.where(r < 0, 5 - a, good))  # berries are numbered 2 and 3
        fed, harmed = L["r"] > 0, L["r"] < 0
        out.append(((right[fed].mean() + right[harmed].mean()) / 2).item())
    return sum(out) / len(out), min(out), max(out)


if __name__ == "__main__":
    for name, rules in {"same rules": world.TRAIN, **world.HELD_OUT}.items():
        m, lo, hi = reference(rules)
        print(f"{name:14s} {m:.1%}  (five sets of lives: {lo:.1%} to {hi:.1%})")
