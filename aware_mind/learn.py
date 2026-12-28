"""Learning from experience: whole lives are lived, then used to improve action, value and prediction together (PPO with a predictive loss)."""
import json
import time

import torch
import torch.nn.functional as F

from .core import Core
from .world import TRAIN, Valley

VARIANTS = {  # prediction weight, memory
    "core": (1.0, True),
    "no prediction": (0.0, True),  # a standard recurrent reinforcement learner
    "no memory": (1.0, False),
}
HYPER = dict(worlds=256, updates=150, epochs=4, parts=4, lr=7e-4, gamma=.95, lam=.95, clip=.2, entropy=.01, value=.5, max_grad=.5, width=192, state=192)


@torch.no_grad()
def live(core, world, greedy=False, rng=None):
    """One whole life in every world. Returns everything needed for learning and measuring."""
    obs, h, out = world.reset(), core.start(world.n, world.dev), []
    v = world.view()
    done = False
    while not done:
        y, h = core(obs[:, None], h)
        logit = core.act(y[:, 0])
        a = logit.argmax(-1) if greedy else torch.multinomial(logit.softmax(-1), 1, generator=rng)[:, 0]
        good = world.good
        obs2, r, ate, done = world.step(a)
        v2 = world.view()
        out.append((obs, a, logit.log_softmax(-1).gather(1, a[:, None])[:, 0], core.value(y[:, 0])[:, 0], r, ate, v, v2, good))
        obs, v = obs2, v2
    return dict(zip(("obs", "a", "lp", "val", "r", "ate", "view", "next", "good"), (torch.stack(x, 1) for x in zip(*out))))


def losses(core, B, weight, hp):
    y, _ = core(B["obs"], core.start(len(B["obs"]), B["obs"].device))
    lp = core.act(y).log_softmax(-1)
    ratio = (lp.gather(-1, B["a"][..., None])[..., 0] - B["lp"]).exp()
    act = -torch.minimum(ratio * B["adv"], ratio.clamp(1 - hp["clip"], 1 + hp["clip"]) * B["adv"]).mean()
    value = F.mse_loss(core.value(y)[..., 0], B["ret"])
    entropy = -(lp.exp() * lp).sum(-1).mean()
    # The predictor is always trained, so that it can be measured in every variant. With weight 0 it learns from a copy and cannot shape the state.
    see, feel = core.foresee(y if weight else y.detach(), B["a"])
    seen = F.cross_entropy(see.flatten(0, 2), B["next"].flatten())
    felt = F.cross_entropy(feel.flatten(0, 1), (B["r"].sign().long() + 1).flatten(), weight=torch.tensor([5., 1., 5.], device=y.device))
    total = act + hp["value"] * value - hp["entropy"] * entropy + (weight or 1.) * (seen + felt)
    return total, dict(act=act, value=value, entropy=entropy, see=seen, feel=felt)


def train(variant, seed, device="cpu", rules=TRAIN, hp=None, log=None, keep=None):
    """Returns the trained core and its history. `log` receives one record per update."""
    hp = {**HYPER, **(hp or {})}
    weight, memory = VARIANTS[variant]
    torch.manual_seed(seed)
    core = Core(hp["width"], hp["state"], memory).to(device)
    world, rng = Valley(hp["worlds"], rules, seed=10_000 + seed, device=device), torch.Generator(device=device).manual_seed(20_000 + seed)
    opt, hist, t0 = torch.optim.Adam(core.parameters(), lr=hp["lr"], eps=1e-5), [], time.time()
    for u in range(hp["updates"]):
        for g in opt.param_groups: g["lr"] = hp["lr"] * (1 - .9 * u / hp["updates"])
        B = live(core, world, rng=rng)
        T = B["r"].shape[1]
        adv, last = torch.zeros_like(B["r"]), 0.
        for t in reversed(range(T)):
            nv = B["val"][:, t + 1] if t + 1 < T else 0.
            last = B["r"][:, t] + hp["gamma"] * nv - B["val"][:, t] + hp["gamma"] * hp["lam"] * last
            adv[:, t] = last
        B["ret"] = adv + B["val"]
        B["adv"] = (adv - adv.mean()) / (adv.std() + 1e-8)
        M = {}
        for _ in range(hp["epochs"]):
            for i in torch.randperm(world.n, generator=rng, device=device).chunk(hp["parts"]):
                total, parts = losses(core, {k: v[i] for k, v in B.items()}, weight, hp)
                opt.zero_grad(); total.backward()
                grad = torch.nn.utils.clip_grad_norm_(core.parameters(), hp["max_grad"])
                opt.step()
                for k, v in dict(parts, grad=grad).items(): M.setdefault(k, []).append(v.detach())
        rec = dict(update=u + 1, steps=(u + 1) * world.n * T, score=float(B["r"].sum(1).mean()), seconds=round(time.time() - t0, 2), **{k: float(torch.stack(v).mean()) for k, v in M.items()})
        rec["weights"] = {k: round(float(p.detach().norm()), 4) for k, p in core.named_parameters() if p.ndim > 1}
        rec["gradients"] = {k: round(float(p.grad.norm()), 5) for k, p in core.named_parameters() if p.ndim > 1 and p.grad is not None}
        hist.append(rec)
        if log: log(rec)
        if keep: keep(core, opt, rec)
    return core, hist


def save(path, core, extra):
    torch.save(dict(format=1, width=core.width, state=core.size, memory=core.memory, weights={k: v.cpu() for k, v in core.state_dict().items()}, extra=json.dumps(extra)), path)


def load(path, device="cpu"):
    d = torch.load(path, map_location=device, weights_only=True)
    if d["format"] != 1: raise ValueError(f"unknown checkpoint format {d['format']}")
    c = Core(d["width"], d["state"], d["memory"]).to(device)
    c.load_state_dict(d["weights"])
    return c.eval(), json.loads(d["extra"])
