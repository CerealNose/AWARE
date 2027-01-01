"""A map of what the agent has seen (stage 3h). Code writes the map from two things only, the agent's own view and its own moves.
The map is centred on the agent and slides as the agent moves. A cell never seen is unknown. The map is not learned.

A berry stays until the agent eats it, so a berry on the map is still there, and a wall on the map is always right. A cell the map
holds as empty may have received a new berry since it was last seen."""
import torch
from torch import nn

from .core import Core
from .maze import Maze, Walls
from .stage4b import steps_to
from .world import MOVES, OBS, R, VIEW

SIDE, MID = 25, 12  # holds every relative position in a valley of up to 13 by 13
UNKNOWN, EMPTY, WALL = 0, 1, 2  # a berry is its kind in the view plus 1: A is 3, B is 4


class Map:
    def __init__(s, n, keep=True, device="cpu"):
        s.n, s.keep, s.dev = n, keep, torch.device(device)
        s.cells = torch.zeros(n, SIDE, SIDE, dtype=torch.long, device=s.dev)
        s.last = None  # the view written last

    def look(s, view):
        """Write in what is in view now. Without `keep`, nothing else stays."""
        if not s.keep: s.cells = torch.zeros_like(s.cells)
        s.cells[:, MID - R:MID + R + 1, MID - R:MID + R + 1] = view.view(s.n, VIEW, VIEW) + 1
        s.last = view

    def move(s, action):
        """Slide by the move the agent made. It did not move if what it last saw in that direction was a wall."""
        step = MOVES.to(s.dev)[action]
        ahead = (R + step[:, 0]) * VIEW + R + step[:, 1]
        step = step * (s.last.gather(1, ahead[:, None]) != 1)
        at = torch.arange(SIDE, device=s.dev)
        y, x = at + step[:, :1], at + step[:, 1:]
        inside = ((y >= 0) & (y < SIDE))[:, :, None] & ((x >= 0) & (x < SIDE))[:, None, :]
        old = s.cells[torch.arange(s.n, device=s.dev)[:, None, None], y.clamp(0, SIDE - 1)[:, :, None], x.clamp(0, SIDE - 1)[:, None, :]]
        s.cells = torch.where(inside, old, UNKNOWN)


class MapMaze(Maze):
    """A walled valley whose observation carries the map after the usual features. The valley itself is unchanged.
    With `keep` off, the map holds only the current view: the twin that cannot remember."""

    def __init__(s, n, rules=Walls(), seed=0, device="cpu", keep=True):
        if rules.drift or rules.mirrored or rules.size > MID + 1: raise ValueError("the map needs moves that are certain and a valley of 13 by 13 or less")
        s.keep, s.map = keep, None
        super().__init__(n, rules, seed, device)

    def reset(s):
        s.map = Map(s.n, s.keep, s.dev)
        super().reset()
        s.map.look(s.view())
        return s.observe()

    def step(s, action):
        _, out, ate, done = super().step(action)
        s.map.move(action)
        s.map.look(s.view())
        return s.observe(), out, ate, done

    def observe(s): return torch.cat([super().observe(), s.map.cells.flatten(1).float()], 1)


class MapCore(Core):
    """The same core, with the map read by three convolution layers and added to what the core perceives."""

    def __init__(s, width=192, state=192):
        super().__init__(width, state)
        s.look = nn.Sequential(nn.Conv2d(4, 16, 3, 1, 1), nn.SiLU(), nn.Conv2d(16, 32, 3, 2, 1), nn.SiLU(), nn.Conv2d(32, 32, 3, 2, 1), nn.SiLU(),
                               nn.Flatten(), nn.Linear(32 * 7 * 7, width))

    def forward(s, obs, h):
        """obs: worlds by steps by features, the usual ones first and then the map's cells."""
        n, t, _ = obs.shape
        cells = obs[..., OBS:].reshape(n * t, 1, SIDE, SIDE)
        layers = (cells == torch.arange(1, 5, device=obs.device)[None, :, None, None]).float()  # empty, wall, berry A, berry B
        return s.recur(s.perceive(obs[..., :OBS]) + s.look(layers).reshape(n, t, -1), h)


def fair_moves(w, belief):
    """The moves a helper leaves open, knowing only what the agent has seen and eaten: along a shortest way on the map to the
    nearest remembered berry of the kind believed good, going round walls and the other kind, and through cells never seen. With
    no such berry, or no belief yet, all five. `belief` is a view's kind of berry (2 or 3), or 0 before the first meal."""
    cells = w.map.cells
    target = (belief > 0)[:, None, None] & (cells == (belief + 1)[:, None, None])
    d = steps_to((cells == UNKNOWN) | (cells == EMPTY) | target, target)
    beside = MOVES[:4].to(w.dev) + MID
    near = d[:, beside[:, 0], beside[:, 1]]
    best = near.min(1, keepdim=True).values
    way = (near == best) & (best < SIDE * SIDE)
    return torch.where(way.any(1, keepdim=True), torch.cat([way, torch.zeros_like(best, dtype=torch.bool)], 1), True)


def believe(belief, ate, out):
    """After a meal that fed, that kind is good; after one that harmed, the other is."""
    return torch.where(out > 0, ate, torch.where(out < 0, 5 - ate, belief))
