"""The valley: a walled grid with two kinds of berry. One kind feeds the agent, the other harms it, and which is which changes
without warning during each life. The agent sees only a 5 by 5 patch around itself, so it must try, remember and change its mind.

All worlds in a batch advance together, which lets one processor simulate hundreds of lives at once.
"""
from dataclasses import dataclass, replace

import torch

ACTIONS = ("up", "down", "left", "right", "stay")
MOVES = torch.tensor([[-1, 0], [1, 0], [0, -1], [0, 1], [0, 0]])
VIEW, R = 5, 2
CELLS = VIEW * VIEW
OBS = CELLS * 3 + len(ACTIONS) + 3  # wall, berry A, berry B in each cell; last action; energy just got from A, from B, from either
KINDS = ("empty", "wall", "berry A", "berry B")
FED, HARMED = 1., -.5  # eating blindly pays a little; choosing pays much more


@dataclass(frozen=True)
class Rules:
    size: int = 9
    rocks: int = 5
    berries: int = 4  # of each kind
    life: int = 200
    changes: tuple = ((60, 140),)  # one window per change of rule
    drift: float = 0.  # chance that a push moves the agent somewhere it did not choose
    reliable: float = 1.  # chance that a berry does what its kind usually does
    mirrored: bool = False  # up and down swapped, left and right swapped


TRAIN = Rules()
SAME_KIND = {  # never used in training; only sizes, amounts and timing differ
    "larger": replace(TRAIN, size=13, rocks=10, berries=8),
    "rocky": replace(TRAIN, rocks=12),
    "two changes": replace(TRAIN, changes=((40, 80), (110, 150))),
    "four changes": replace(TRAIN, changes=((30, 45), (70, 85), (110, 125), (150, 165))),
}
NEW_KIND = {  # never used in training; something works in a way it never met
    "scarce": replace(TRAIN, berries=1),
    "drifting": replace(TRAIN, drift=.15),
    "unreliable": replace(TRAIN, reliable=.8),
}
MIRROR = replace(TRAIN, mirrored=True)  # used for the forgetting test
HELD_OUT = {**SAME_KIND, **NEW_KIND}


class Valley:
    def __init__(s, n, rules=TRAIN, seed=0, device="cpu"):
        s.n, s.rules, s.dev = n, rules, torch.device(device)
        s.rng = torch.Generator(device=s.dev).manual_seed(seed)
        s.moves, s.row = MOVES.to(s.dev), torch.arange(n, device=s.dev)
        o = torch.arange(-R, R + 1, device=s.dev)
        s.patch = torch.stack(torch.meshgrid(o, o, indexing="ij"), -1).reshape(-1, 2)
        s.reset()

    def _place(s, rows, kind):
        """Put `kind` on a random empty cell of each listed world, away from the agent."""
        free = (s.grid[rows] == 0).float()
        free[torch.arange(len(rows), device=s.dev), s.pos[rows, 0], s.pos[rows, 1]] = 0
        i = torch.multinomial(free.flatten(1), 1, generator=s.rng)[:, 0]
        s.grid[rows, i // s.w, i % s.w] = kind

    def reset(s):
        c, s.w = s.rules, s.rules.size + 2 * R
        s.grid = torch.ones(s.n, s.w, s.w, dtype=torch.long, device=s.dev)
        s.grid[:, R:-R, R:-R] = 0
        s.pos = torch.randint(R, R + c.size, (s.n, 2), generator=s.rng, device=s.dev)
        for _ in range(c.rocks): s._place(s.row, 1)
        for _ in range(c.berries): s._place(s.row, 2); s._place(s.row, 3)
        s.good = torch.randint(2, 4, (s.n,), generator=s.rng, device=s.dev)
        s.switch = torch.stack([torch.randint(a, b, (s.n,), generator=s.rng, device=s.dev) for a, b in c.changes], 1)
        s.t, s.last_action, s.last, s.taste = 0, torch.full((s.n,), 4, device=s.dev), torch.zeros(s.n, device=s.dev), torch.zeros(s.n, dtype=torch.long, device=s.dev)
        return s.observe()

    def view(s):
        p = s.pos[:, None] + s.patch
        return s.grid[s.row[:, None], p[..., 0], p[..., 1]]

    def observe(s): return encode(s.view(), s.last_action, s.last, s.taste)

    def step(s, action):
        """Returns the observation, the outcome (energy gained when fed, lost when harmed, 0 otherwise), which kind was eaten, and whether the life is over."""
        go = action if not s.rules.mirrored else torch.where(action < 4, action ^ 1, action)
        if s.rules.drift: go = torch.where(torch.rand(s.n, generator=s.rng, device=s.dev) < s.rules.drift, torch.randint(0, 4, (s.n,), generator=s.rng, device=s.dev), go)
        to = s.pos + s.moves[go]
        there = s.grid[s.row, to[:, 0], to[:, 1]]
        s.pos = torch.where((there == 1)[:, None], s.pos, to)
        ate = torch.where(there >= 2, there, 0)
        feeds = ate == s.good
        if s.rules.reliable < 1: feeds = feeds ^ (torch.rand(s.n, generator=s.rng, device=s.dev) >= s.rules.reliable)
        out = torch.where(ate == 0, 0., torch.where(feeds, FED, HARMED))
        e = (ate > 0).nonzero()[:, 0]
        if len(e):
            s.grid[e, s.pos[e, 0], s.pos[e, 1]] = 0
            s._place(e, ate[e])
        s.t += 1
        s.good = torch.where((s.switch == s.t).any(1), 5 - s.good, s.good)
        s.last_action, s.last, s.taste = action, out, ate
        return s.observe(), out, ate, s.t >= s.rules.life

    def state(s): return dict(grid=s.grid, pos=s.pos, good=s.good, switch=s.switch, t=s.t, last_action=s.last_action, last=s.last, taste=s.taste, rng=s.rng.get_state())

    def restore(s, d):
        for k, v in d.items():
            if k == "rng": s.rng.set_state(v.cpu())
            else: setattr(s, k, v.to(s.dev) if torch.is_tensor(v) else v)


class Places(Valley):
    """Valleys that are places (stage 3). A place keeps which berry is good from one visit to the next, including a change made
    during a visit. The layout is drawn afresh at each visit."""
    born = None  # which berry is good when the next visit starts; drawn at random when not set

    def reset(s):
        obs = super().reset()
        if s.born is not None: s.good = s.born.clone()
        return obs


def encode(view, action, last, taste):
    v = torch.stack([view == k for k in (1, 2, 3)], -1).flatten(1).float()
    return torch.cat([v, torch.nn.functional.one_hot(action, len(ACTIONS)).float(), (last * (taste == 2))[:, None], (last * (taste == 3))[:, None], last[:, None]], 1)
