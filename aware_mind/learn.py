"""Learning from experience: whole lives are lived, then used to improve action, value and prediction together (PPO with a predictive loss)."""
import json
import time

import torch
import torch.nn.functional as F

from .core import Core
from .world import TRAIN, Valley

BIG = dict(worlds=512, entropy=.02, updates=150)  # half the updates, so the same number of steps
VARIANTS = {  # weight of predicting the view, weight of predicting the outcome, memory, settings
    "standard": (1., 1., True, {}),
    "W0.1": (.1, .1, True, {}),
    "W0.03": (.03, .03, True, {}),
    "NoP": (0., 0., True, {}),  # an ordinary recurrent reinforcement learner
    "outcome only": (0., 1., True, {}),
    "no memory": (1., 1., False, {}),
    "standard, large batch": (1., 1., True, BIG),
    "NoP, large batch": (0., 0., True, BIG),
}
PRINCIPAL = ("standard", "W0.1", "W0.03", "NoP")
HYPER = dict(worlds=256, updates=300, epochs=4, parts=4, lr=7e-4, gamma=.95, lam=.95, clip=.2, entropy=.01, value=.5, max_grad=.5, width=192, state=192)


@torch.no_grad()
def live(core, world, greedy=False, rng=None, h=None):
    """One whole life in every world. Returns everything needed for learning and measuring. `h` is a starting state other than the
    usual blank one (stage 3 makes one from remembered meals)."""
    obs, h, out = world.reset(), core.start(world.n, world.dev) if h is None else h, []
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


def meal_weights(r, hp):
    """Class weights for harmed, nothing, fed. With `balance_meals` (stage 1b, off by default), harmed and fed meals in the batch
    carry equal total weight, and the two together weigh what they did before."""
    w = torch.tensor([5., 1., 5.], device=r.device)
    if hp.get("balance_meals"):
        harmed, fed = int((r < 0).sum()), int((r > 0).sum())
        if harmed and fed: w[0], w[2] = 5 * (harmed + fed) / (2 * harmed), 5 * (harmed + fed) / (2 * fed)
    return w


def losses(core, B, weights, hp, h=None):
    y, _ = core(B["obs"], core.start(len(B["obs"]), B["obs"].device) if h is None else h)
    lp = core.act(y).log_softmax(-1)
    ratio = (lp.gather(-1, B["a"][..., None])[..., 0] - B["lp"]).exp()
    act = -torch.minimum(ratio * B["adv"], ratio.clamp(1 - hp["clip"], 1 + hp["clip"]) * B["adv"]).mean()
    value = F.mse_loss(core.value(y)[..., 0], B["ret"])
    entropy = -(lp.exp() * lp).sum(-1).mean()
    # Both predictions are always trained, so that they can be measured in every variant. With weight 0 they learn from a copy and
    # cannot shape the state: that is all "no prediction" removes.
    guess = lambda w, k: core.foresee(y if w else y.detach(), B["a"])[k]
    seen = F.cross_entropy(guess(weights[0], 0).flatten(0, 2), B["next"].flatten())
    felt = F.cross_entropy(guess(weights[1], 1).flatten(0, 1), (B["r"].sign().long() + 1).flatten(), weight=meal_weights(B["r"], hp))
    total = act + hp["value"] * value - hp["entropy"] * entropy + (weights[0] or 1.) * seen + (weights[1] or 1.) * felt
    return total, dict(act=act, value=value, entropy=entropy, see=seen, feel=felt)


def pulls(core, B, weights, hp):
    """How hard, and in which direction, each objective pulls on the shared layers. Measured on one part of the batch, not used for learning."""
    shared = [*core.perceive.parameters(), *core.recur.parameters()]
    y, _ = core(B["obs"], core.start(len(B["obs"]), B["obs"].device))
    lp = core.act(y).log_softmax(-1)
    ratio = (lp.gather(-1, B["a"][..., None])[..., 0] - B["lp"]).exp()
    act = -(ratio * B["adv"]).mean() + hp["value"] * F.mse_loss(core.value(y)[..., 0], B["ret"]) + hp["entropy"] * (lp.exp() * lp).sum(-1).mean()
    see, feel = core.foresee(y, B["a"])
    seen = F.cross_entropy(see.flatten(0, 2), B["next"].flatten())
    felt = F.cross_entropy(feel.flatten(0, 1), (B["r"].sign().long() + 1).flatten(), weight=meal_weights(B["r"], hp))
    g = [torch.cat([p.flatten() for p in torch.autograd.grad(x, shared, retain_graph=True)]) for x in (act, seen, felt)]
    cos = lambda a, b: float(F.cosine_similarity(a, b, 0))
    return dict(size_act=float(g[0].norm()), size_view=float(g[1].norm()), size_outcome=float(g[2].norm()), act_view=cos(g[0], g[1]), act_outcome=cos(g[0], g[2]))


def train(variant, seed, device="cpu", rules=TRAIN, hp=None, log=None, keep=None, core=None, extra=None, make=Valley):
    """Returns the trained core and its history. `log` receives one record per update. Give `core` to continue from existing weights.
    `extra(core, update, part)` adds a loss to each step of learning (stage 3c) and `make` builds the worlds (stage 3d mixes two);
    without them nothing here differs."""
    see, feel, memory, own = VARIANTS[variant]
    weights, hp = (see, feel), {**HYPER, **own, **(hp or {})}
    torch.manual_seed(seed)
    core = (core or Core(hp["width"], hp["state"], memory).to(device)).train()  # a core that has been measured is in evaluation mode, which the GPU cannot learn in
    world, rng = make(hp["worlds"], rules, seed=10_000 + seed, device=device), torch.Generator(device=device).manual_seed(20_000 + seed)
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
        M, tug = {}, pulls(core, {k: v[:64] for k, v in B.items()}, weights, hp)
        for _ in range(hp["epochs"]):
            for j, i in enumerate(torch.randperm(world.n, generator=rng, device=device).chunk(hp["parts"])):
                total, parts = losses(core, {k: v[i] for k, v in B.items()}, weights, hp)
                if extra is not None:
                    parts["extra"] = extra(core, u, j)
                    total = total + parts["extra"]
                opt.zero_grad(); total.backward()
                grad = torch.nn.utils.clip_grad_norm_(core.parameters(), hp["max_grad"])
                opt.step()
                for k, v in dict(parts, grad=grad).items(): M.setdefault(k, []).append(v.detach())
        rec = dict(update=u + 1, steps=(u + 1) * world.n * T, score=float(B["r"].sum(1).mean()), meals=float((B["ate"] > 0).sum(1).float().mean()), right=float((B["ate"] == B["good"])[B["ate"] > 0].float().mean()), pulls=tug, seconds=round(time.time() - t0, 2), **{k: float(torch.stack(v).mean()) for k, v in M.items()})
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
