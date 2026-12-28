"""The cognitive core: perception, a recurrent state, action selection, and a model that predicts what an action will do.

Every weight starts random. The core imports nothing from the language interface."""
import torch
from torch import nn

from .world import ACTIONS, CELLS, OBS


class Core(nn.Module):
    def __init__(s, width=192, state=192, memory=True):
        super().__init__()
        s.width, s.size, s.memory = width, state, memory
        s.perceive = nn.Sequential(nn.Linear(OBS, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU())
        s.recur = nn.GRU(width, state, batch_first=True)
        s.act = nn.Sequential(nn.Linear(state, width), nn.SiLU(), nn.Linear(width, len(ACTIONS)))
        s.value = nn.Sequential(nn.Linear(state, width), nn.SiLU(), nn.Linear(width, 1))
        s.predict = nn.Sequential(nn.Linear(state + len(ACTIONS), width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, CELLS * 4 + 3))
        nn.init.zeros_(s.act[-1].weight); nn.init.zeros_(s.act[-1].bias)

    def start(s, n, device="cpu"): return torch.zeros(1, n, s.size, device=device)

    def forward(s, obs, h):
        """obs: worlds by steps by features. Without memory the state is cleared before every step, with the same parameters."""
        x = s.perceive(obs)
        if s.memory: y, h = s.recur(x, h)
        else:
            n, t, _ = x.shape
            y = s.recur(x.reshape(n * t, 1, -1))[0].reshape(n, t, -1)
        return y, h

    def foresee(s, y, action):
        """What the next view and outcome will be if `action` is taken. Views as four kinds per cell; outcomes as harmed, nothing, fed."""
        p = s.predict(torch.cat([y, nn.functional.one_hot(action, len(ACTIONS)).float()], -1))
        return p[..., :CELLS * 4].unflatten(-1, (CELLS, 4)), p[..., CELLS * 4:]

    def parameters_count(s): return sum(p.numel() for p in s.parameters())
