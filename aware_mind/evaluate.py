"""Measurements on whole lives in worlds the learner has never met."""
import torch

from . import baselines as B
from .learn import live
from .world import R, VIEW, Valley, encode

MEALS = 10


def since_change(ate, good):
    """For every step, how many meals have been eaten since the rule last changed (0 before the first change), and which change it was."""
    n, T = ate.shape
    count, change, k, c = torch.zeros_like(ate), torch.zeros_like(ate), torch.zeros(n, dtype=torch.long, device=ate.device), torch.zeros(n, dtype=torch.long, device=ate.device)
    for t in range(T):
        if t:
            new = good[:, t] != good[:, t - 1]
            c, k = c + new, torch.where(new, 0, k)
        k = k + (ate[:, t] > 0)
        count[:, t], change[:, t] = k, c
    return count, change


def choices(L):
    count, change = since_change(L["ate"], L["good"])
    meal, right = L["ate"] > 0, L["ate"] == L["good"]
    after = meal & (change > 0)
    by = [float(right[after & (count == k)].float().mean()) for k in range(1, MEALS + 1)]
    first = [float(right[meal & (change == 0) & (count == k)].float().mean()) for k in range(1, MEALS + 1)]
    m = after & (count >= 3) & (count <= MEALS)
    return dict(meals=float(meal.sum(1).float().mean()), right=float(right[meal].float().mean()), adapted=float(right[m].float().mean()), by_meal_after_change=by, by_meal_from_birth=first)


def rule_lives(cls, n, rules, seed, device="cpu"):
    w, a = Valley(n, rules, seed, device), cls(n, seed + 1, device)
    out, r, ate, v, done = [], torch.zeros(n, device=device), torch.zeros(n, dtype=torch.long, device=device), w.view(), False
    while not done:
        good = w.good
        _, r, ate, done = w.step(a.act(v, ate, r))
        v = w.view()
        out.append((r, ate, good))
    return dict(zip(("r", "ate", "good"), (torch.stack(x, 1) for x in zip(*out))))


def probe_views(device="cpu"):
    """Two imagined scenes: a berry A, or a berry B, directly above the agent in open ground."""
    v = torch.zeros(2, VIEW * VIEW, dtype=torch.long, device=device)
    v[0, (R - 1) * VIEW + R], v[1, (R - 1) * VIEW + R] = 2, 3
    return v


@torch.no_grad()
def expectation(core, h, last_action, last, taste):
    """Energy the model expects from eating each kind now, read from its own outcome prediction. Works on a copy of the state."""
    n, out = h.shape[1], []
    for v in probe_views(h.device):
        y, _ = core(encode(v.expand(n, -1), last_action, last, taste)[:, None], h.clone())
        p = core.foresee(y[:, 0], torch.zeros(n, dtype=torch.long, device=h.device))[1].softmax(-1)
        out.append(p[:, 2] / (p[:, 0] + p[:, 2]))
    return torch.stack(out, 1)


@torch.no_grad()
def measure(core, rules, n=1024, seed=0, device="cpu"):
    core.eval()
    L = live(core, Valley(n, rules, seed, device), rng=torch.Generator(device=device).manual_seed(seed + 7))
    y, _ = core(L["obs"], core.start(n, device))
    see, feel = core.foresee(y, L["a"])
    flat, act, nxt = L["view"].flatten(0, 1), L["a"].flatten(), L["next"].flatten(0, 1)
    mine, slide = see.argmax(-1).flatten(0, 1), B.shifted(flat, act)
    acc = lambda p, m: float((p == nxt)[m].float().mean())
    every, edge = torch.ones_like(nxt, dtype=torch.bool), slide < 0
    out = dict(score=float(L["r"].sum(1).mean()), **choices(L))
    out["prediction"] = dict(all=dict(core=acc(mine, every), stays_the_same=acc(flat, every), slides=acc(slide.clamp_min(0), every)),
                             newly_seen=dict(core=acc(mine, edge), always_empty=acc(torch.zeros_like(nxt), edge), share=float(edge.float().mean())))
    meal = L["ate"] > 0
    p = feel.softmax(-1)
    fed, truth = (p[..., 2] > p[..., 0])[meal], (L["r"] > 0)[meal]
    out["outcome"] = dict(balanced=float((fed[truth].float().mean() + (~fed)[~truth].float().mean()) / 2))
    # What the model expects of each kind, after every step, against the hidden rule
    count, change = since_change(L["ate"], L["good"])
    e = []
    for t in range(0, L["r"].shape[1], 5):
        prev = L["a"][:, t], L["r"][:, t], L["ate"][:, t]
        x = expectation(core, y[:, t][None].contiguous(), *prev) if core.memory else expectation(core, core.start(n, device), *prev)
        e.append((x[:, 0] > x[:, 1]) == (L["good"][:, t] == 2))
    e, tt = torch.stack(e, 1), torch.arange(0, L["r"].shape[1], 5)
    k, c = count[:, tt], change[:, tt]
    out["expects_right"] = dict(settled=float(e[(c > 0) & (k >= 3)].float().mean()), just_changed=float(e[(c > 0) & (k == 0)].float().mean()))
    return out
