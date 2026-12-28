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


def hand_written_lives(rules, n, seed, device="cpu"):
    """The same recorded lives for every core, so that prediction can be compared without the difference between their own habits."""
    w, a = Valley(n, rules, seed, device), B.Rules(n, seed + 1, device)
    noise = torch.Generator(device=device).manual_seed(seed + 2)
    obs, r, ate, v, done, out = w.observe(), torch.zeros(n, device=device), torch.zeros(n, dtype=torch.long, device=device), w.view(), False, []
    while not done:
        x, good = a.act(v, ate, r), w.good
        x = torch.where(torch.rand(n, generator=noise, device=device) < .25, torch.randint(0, 5, (n,), generator=noise, device=device), x)  # some mistakes, so that bad berries are eaten too
        o2, r, ate, done = w.step(x)
        v2 = w.view()
        out.append((obs, x, r, ate, v, v2, good)); obs, v = o2, v2
    return dict(zip(("obs", "a", "r", "ate", "view", "next", "good"), (torch.stack(z, 1) for z in zip(*out))))


@torch.no_grad()
def foresight(core, L):
    """Prediction on given lives: cells of the next view, meal outcomes with their calibration, and the first meal after a change."""
    y, _ = core(L["obs"], core.start(len(L["obs"]), L["obs"].device))
    see, feel = core.foresee(y, L["a"])
    hit, new = see.argmax(-1) == L["next"], (B.shifted(L["view"].flatten(0, 1), L["a"].flatten()) < 0).view_as(L["next"])
    p, meal = feel.softmax(-1), L["ate"] > 0
    q, truth = (p[..., 2] / (p[..., 0] + p[..., 2]))[meal], (L["r"] > 0)[meal]
    count, change = since_change(L["ate"], L["good"])
    late = ((change > 0) & (count >= 3))[meal]
    right = (q > .5) == truth
    bal = lambda m: float((right[m & truth].float().mean() + right[m & ~truth].float().mean()) / 2)
    return dict(view=float(hit.float().mean()), newly_seen=float(hit[new].float().mean()), view_loss=float(torch.nn.functional.cross_entropy(see.flatten(0, 2), L["next"].flatten())), outcome=bal(torch.ones_like(truth)), outcome_settled=bal(late), brier=float(((q - truth.float()) ** 2).mean()))


@torch.no_grad()
def habits(core, rules, n, seed, device="cpu", mute=False, veto=False):
    """Behaviour with one thing altered. mute: the agent never feels what it ate. veto: it may not take a move it predicts will harm it."""
    w, rng = Valley(n, rules, seed, device), torch.Generator(device=device).manual_seed(seed + 7)
    obs, h, done, out = w.observe(), core.start(n, device), False, []
    moves = torch.arange(5, device=device).expand(n, 5)
    while not done:
        if mute: obs = torch.cat([obs[:, :-3], torch.zeros_like(obs[:, -3:])], 1)
        y, h = core(obs[:, None], h); y = y[:, 0]
        p = core.act(y).softmax(-1)
        if veto:
            f = core.foresee(y[:, None].expand(-1, 5, -1), moves)[1].softmax(-1)
            ok = f[..., 0] < f[..., 2] + f[..., 1]
            p = torch.where(ok.any(1, keepdim=True), p * ok + 1e-9 * ok, p)
        good = w.good
        obs, r, ate, done = w.step(torch.multinomial(p, 1, generator=rng)[:, 0])
        out.append((r, ate, good))
    L = dict(zip(("r", "ate", "good"), (torch.stack(z, 1) for z in zip(*out))))
    return dict(score=float(L["r"].sum(1).mean()), **choices(L))


@torch.no_grad()
def retention(core, n, seed, device="cpu", waits=(0, 10, 25, 50, 100)):
    """Does it still know which berry was good after a time with none about? The rule does not change. After 60 steps every berry is removed;
    once the wait is over the berries come back. Reported: what it expects, and whether its next meal is the good kind."""
    from dataclasses import replace
    from .world import TRAIN
    out = {}
    for wait in waits:
        w, rng = Valley(n, replace(TRAIN, changes=((10_000, 10_001),), life=1000), seed, device), torch.Generator(device=device).manual_seed(seed + 3)
        obs, h, first, done = w.observe(), core.start(n, device), torch.zeros(n, dtype=torch.long, device=device), torch.zeros(n, dtype=torch.bool, device=device)
        for t in range(60 + wait + 60):
            if t == 60 and wait: w.grid[w.grid >= 2] = 0; obs = w.observe()
            if t == 60 + wait:
                e = expectation(core, h, w.last_action, w.last, w.taste)
                knows = (e[:, 0] > e[:, 1]) == (w.good == 2)
                if wait:
                    for _ in range(w.rules.berries): w._place(w.row, 2); w._place(w.row, 3)
                    obs = w.observe()
            y, h = core(obs[:, None], h)
            obs, r, ate, _ = w.step(torch.multinomial(core.act(y[:, 0]).softmax(-1), 1, generator=rng)[:, 0])
            if t >= 60 + wait: new = (ate > 0) & ~done; first[new] = ate[new]; done |= new
        out[str(wait)] = dict(expects_right=float(knows.float().mean()), first_meal_right=float((first == w.good)[done].float().mean()), ate_again=float(done.float().mean()))
    return out
