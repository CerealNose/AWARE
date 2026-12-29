"""How well could meal outcomes be foreseen on the shared lives by an observer who knows every rule of the valley?

It keeps an exact belief over which berry is good and when the one change happens (any step from 60 to 139, equally likely).
`prediction_reference.py` scores a memory of the last meal only, which is not a limit. This script gives the limit.
Written after stage 1 was scored. It changes no criterion.    python tools/prediction_ceiling.py
"""
import numpy as np
import torch

from aware_mind import evaluate, world


def beliefs(ate, r):
    """The chance of being fed at each meal, given only what was eaten and felt before it."""
    when = torch.arange(*world.TRAIN.changes[0])
    first, change = torch.tensor([2, 3]).repeat_interleave(len(when)), when.repeat(2)
    weight, p = torch.ones(len(ate), len(change), dtype=torch.float64), torch.full(ate.shape, .5, dtype=torch.float64)
    for t in range(ate.shape[1]):
        meal, good = ate[:, t] > 0, torch.where(change <= t, 5 - first, first)
        fed = good[None] == ate[:, t, None]
        p[:, t] = torch.where(meal, (weight * fed).sum(1) / weight.sum(1), .5)
        weight = weight * torch.where(meal[:, None], fed == (r[:, t] > 0)[:, None], True)
    return p


def balanced(says, fed): return (says[fed].mean() + (~says[~fed]).mean()) / 2


def main():
    rows = []
    for s in range(1, 6):
        L = evaluate.hand_written_lives(world.TRAIN, 1024, 750_000 + s)
        ate, r, meal = L["ate"], L["r"], L["ate"] > 0
        p, fed, first = beliefs(ate, r)[meal].numpy(), (r > 0)[meal].numpy(), (meal.cumsum(1) == 1)[meal].numpy()
        last, memory = torch.zeros(len(ate), dtype=torch.long), torch.zeros_like(meal)
        for t in range(ate.shape[1]):
            memory[:, t] = ate[:, t] == last  # with nothing eaten yet this says "harm"
            last = torch.where(r[:, t] > 0, ate[:, t], torch.where(r[:, t] < 0, 5 - ate[:, t], last))
        memory = memory[meal].numpy()
        coin = np.where(first, np.random.default_rng(s).random(len(first)) < .5, memory)
        rows.append([balanced(coin, fed), balanced(memory, fed), balanced(p > .5, fed), balanced(p >= fed.mean(), fed)])
    names = ("memory of the last meal, guessing at a first meal", "the same, expecting harm at a first meal", "ideal observer, 'fed' if more likely than not", "ideal observer, leaning to harm as the measure rewards")
    for n, x in zip(names, np.array(rows).T): print(f"{n:56s} {x.mean():.1%}  ({x.min():.1%} to {x.max():.1%})")


if __name__ == "__main__": main()
