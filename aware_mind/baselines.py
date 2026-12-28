"""Agents with nothing learned. The rule-based one is written by hand with full knowledge of how the valley works."""
import torch

from .world import CELLS, R, VIEW


class Random:
    def __init__(s, n, seed=0, device="cpu"): s.n, s.rng, s.dev = n, torch.Generator(device=device).manual_seed(seed), device
    def act(s, view, ate, out): return torch.randint(0, 5, (s.n,), generator=s.rng, device=s.dev)


class Rules(Random):
    """Go to the nearest berry of the kind believed good; after harm, believe the other. Walk around rocks by shortest path; otherwise roam."""
    def __init__(s, n, seed=0, device="cpu"):
        super().__init__(n, seed, device)
        s.belief = torch.randint(2, 4, (n,), generator=s.rng, device=device)
        s.heading = torch.randint(0, 4, (n,), generator=s.rng, device=device)

    def act(s, view, ate, out):
        s.belief = torch.where(out > 0, ate, torch.where(out < 0, 5 - ate, s.belief))
        g = view.view(s.n, VIEW, VIEW)
        good = g == s.belief[:, None, None]
        block = (g == 1) | (g == 5 - s.belief[:, None, None])
        d = torch.where(good, 0., 99.)
        for _ in range(12):  # distance to a good berry through open cells
            p = torch.nn.functional.pad(d, (1, 1, 1, 1), value=99.)
            near = torch.stack([p[:, :-2, 1:-1], p[:, 2:, 1:-1], p[:, 1:-1, :-2], p[:, 1:-1, 2:]]).amin(0) + 1
            d = torch.where(block, 99., torch.minimum(d, near))
        n4 = torch.stack([d[:, R - 1, R], d[:, R + 1, R], d[:, R, R - 1], d[:, R, R + 1]], 1)
        free = ~torch.stack([block[:, R - 1, R], block[:, R + 1, R], block[:, R, R - 1], block[:, R, R + 1]], 1)
        turn = torch.rand(s.n, generator=s.rng, device=s.dev) < .1
        stuck = ~free.gather(1, s.heading[:, None])[:, 0] | turn
        s.heading = torch.where(stuck, torch.multinomial(free.float() + 1e-6, 1, generator=s.rng)[:, 0], s.heading)
        return torch.where(n4.amin(1) < 50, n4.argmin(1), s.heading)


def persistence(view, action): return view


def shifted(view, action):
    """The next view if nothing but the agent moves: the patch slides, and the newly seen edge is unknown (-1)."""
    g = view.view(-1, VIEW, VIEW)
    out = torch.full_like(g, -1)
    centre = [(R - 1, R), (R + 1, R), (R, R - 1), (R, R + 1)]
    for a in range(5):
        m = action == a
        if a == 4: out[m] = g[m]; continue
        hit = g[:, centre[a][0], centre[a][1]] == 1
        out[m & hit] = g[m & hit]
        k = m & ~hit
        x = torch.full_like(g[k], -1)
        if a == 0: x[:, 1:] = g[k][:, :-1]
        if a == 1: x[:, :-1] = g[k][:, 1:]
        if a == 2: x[:, :, 1:] = g[k][:, :, :-1]
        if a == 3: x[:, :, :-1] = g[k][:, :, 1:]
        x[:, R, R] = 0  # a berry underfoot has been eaten
        out[k] = x
    return out.view(-1, CELLS)
