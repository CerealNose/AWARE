"""Stage 4b's world: the valley with walls in it, so that the way to a berry matters. Everything else is the valley of
`world.py`, which is not changed. Walls are straight pieces of three cells, or corners of five, and pieces never lie on one
another. A layout that cuts any empty cell off from the rest is drawn again."""
from dataclasses import dataclass

import torch

from .world import R, Rules, Valley

PIECES = {  # each piece as cells from its top left, in every way it can be turned
    "straight": [[(0, 0), (0, 1), (0, 2)], [(0, 0), (1, 0), (2, 0)]],
    "corner": [[(0, 0), (1, 0), (2, 0), (2, 1), (2, 2)], [(0, 2), (1, 2), (2, 0), (2, 1), (2, 2)],
               [(0, 0), (0, 1), (0, 2), (1, 0), (2, 0)], [(0, 0), (0, 1), (0, 2), (1, 2), (2, 2)]],
}


@dataclass(frozen=True)
class Walls(Rules):
    size: int = 11
    rocks: int = 0  # walls stand where the open valley had rocks
    berries: int = 3
    shape: str = "straight"
    walls: int = 6


def placements(shape, size, device="cpu"):
    """Every way one piece can lie in the valley, each a row of 0s and 1s over the valley's cells."""
    rows = []
    for cells in PIECES[shape]:
        tall, wide = (max(c[k] for c in cells) + 1 for k in (0, 1))
        for y in range(size - tall + 1):
            for x in range(size - wide + 1):
                m = torch.zeros(size, size)
                for a, b in cells: m[y + a, x + b] = 1
                rows.append(m.flatten())
    return torch.stack(rows).to(device)


def joined(wall):
    """For each layout (worlds by size by size, true where there is wall): can every empty cell be reached from every other?"""
    free = ~wall
    flat = free.flatten(1)
    reach = torch.zeros_like(flat)
    reach[torch.arange(len(flat), device=wall.device), flat.float().argmax(1)] = True
    reach = reach.view_as(free)
    while True:
        near = reach.clone()
        near[:, 1:] |= reach[:, :-1]; near[:, :-1] |= reach[:, 1:]
        near[:, :, 1:] |= reach[:, :, :-1]; near[:, :, :-1] |= reach[:, :, 1:]
        near &= free
        if torch.equal(near, reach): return (reach == free).flatten(1).all(1)
        reach = near


def layouts(n, rules, pieces, rng, device="cpu"):
    """Where the walls stand in each of n valleys."""
    wall = torch.zeros(n, rules.size, rules.size, dtype=torch.bool, device=device)
    todo = torch.arange(n, device=device)
    for _ in range(200):
        w = torch.zeros(len(todo), rules.size ** 2, device=device)
        for _ in range(rules.walls):
            clear = (w @ pieces.T) == 0  # the places where the next piece would lie on no other
            w = w + pieces[torch.multinomial(clear.float(), 1, generator=rng)[:, 0]]
        w = w.view(len(todo), rules.size, rules.size) > 0
        ok = joined(w)
        wall[todo[ok]] = w[ok]
        todo = todo[~ok]
        if not len(todo): return wall
    raise ValueError("too many walls for this valley: no layout leaves every empty cell reachable")


class Maze(Valley):
    def __init__(s, n, rules=Walls(), seed=0, device="cpu"):
        s.pieces = placements(rules.shape, rules.size, device)
        super().__init__(n, rules, seed, device)

    def reset(s):
        c, s.w = s.rules, s.rules.size + 2 * R
        s.grid = torch.ones(s.n, s.w, s.w, dtype=torch.long, device=s.dev)
        s.grid[:, R:-R, R:-R] = layouts(s.n, c, s.pieces, s.rng, s.dev).long()  # 1 is wall, 0 empty
        i = torch.multinomial((s.grid == 0).flatten(1).float(), 1, generator=s.rng)[:, 0]
        s.pos = torch.stack([i // s.w, i % s.w], 1)
        for _ in range(c.berries): s._place(s.row, 2); s._place(s.row, 3)
        s.good = torch.randint(2, 4, (s.n,), generator=s.rng, device=s.dev)
        s.switch = torch.stack([torch.randint(a, b, (s.n,), generator=s.rng, device=s.dev) for a, b in c.changes], 1)
        s.t, s.last_action, s.last, s.taste = 0, torch.full((s.n,), 4, device=s.dev), torch.zeros(s.n, device=s.dev), torch.zeros(s.n, dtype=torch.long, device=s.dev)
        return s.observe()
