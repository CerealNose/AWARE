"""Stage 4b: does looking ahead beat acting on habit where walls make the way matter?

This file holds the first checks, in the order of the approved plan. Every mark is in configs/mind_stage4b.json, fixed before
the first run.

    screen    train one habit agent in each walled valley. It counts only if it has levelled off (the last 200 updates add
              under 3% energy) and earns more than the hand-written rule; otherwise one longer run, then the valley is
              dropped. Then measure the most planning could gain: the agent helped with true move results and a shortest way
              to a good berry in view. Under 10% more energy, the valley is dropped.
    confirm   in the valley with the larger possible gain, train four more agents and measure across all five.

For information only, and deciding nothing, a second helper also remembers good berries the agent has seen.

    python -m aware_mind.stage4b run         both steps, on the graphics card; resumes where it stopped
    python -m aware_mind.stage4b rehearse    a tiny pass through the whole path in a scratch folder, to find crashes first
"""
import argparse
import json
import pathlib
import subprocess
import tempfile
import time

import torch

from . import baselines, learn, stage4
from .maze import Maze, Walls
from .stage3 import digest

ROOT = pathlib.Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "mind_stage4b.json"
OUT = ROOT / "results" / "mind_stage4b"
FILES = ("configs/mind_stage4b.json", *(f"aware_mind/{f}.py" for f in ("world", "maze", "core", "learn", "baselines", "stage4", "stage4b")))
HELPERS = (("habit", None), ("view", "view"), ("memory", "memory"))


def remember(memory, w):
    """Write what is in view now into the memory of what each cell held when last seen."""
    p = w.pos[:, None] + w.patch
    memory[w.row[:, None], p[..., 0], p[..., 1]] = w.view()


def steps_to(open_, target):
    """For every cell, the number of moves to the nearest target through open cells."""
    far = open_.shape[-1] ** 2
    d = torch.where(target, 0, far)
    while True:
        near = d.clone()
        near[:, 1:] = torch.minimum(near[:, 1:], d[:, :-1] + 1)
        near[:, :-1] = torch.minimum(near[:, :-1], d[:, 1:] + 1)
        near[:, :, 1:] = torch.minimum(near[:, :, 1:], d[:, :, :-1] + 1)
        near[:, :, :-1] = torch.minimum(near[:, :, :-1], d[:, :, 1:] + 1)
        near = torch.where(open_, torch.minimum(near, d), d)
        if torch.equal(near, d): return d
        d = near


def recall(w, memory):
    """The moves open to the helper that remembers: along a shortest way to the nearest good berry it has seen, and where it has
    seen none, any move that feeds now, or else all."""
    good = w.good[:, None, None]
    d = steps_to((w.grid == 0) | (w.grid == good), memory == good)
    go = torch.arange(4, device=w.dev)
    if w.rules.mirrored: go = go ^ 1
    to = w.pos[:, None] + w.moves[go]
    d = d[w.row[:, None], to[..., 0], to[..., 1]]
    best = d.min(1, keepdim=True).values
    way = torch.cat([d == best, torch.zeros_like(best, dtype=torch.bool)], 1)
    return torch.where(best < w.w * w.w, way, stage4.allowed(w, "one step, no ban"))


@torch.no_grad()
def lives(core, rules, n, seed, helper=None, device="cpu"):
    """Whole lives, the agent choosing by its own habit, among the moves the helper leaves open when there is one."""
    w, rng = Maze(n, rules, seed, device), torch.Generator(device=device).manual_seed(seed + 7)
    obs, h, done, rs, ates, goods = w.observe(), core.start(n, device), False, [], [], []
    memory = torch.zeros_like(w.grid)
    while not done:
        y, h = core(obs[:, None], h)
        p = core.act(y[:, 0]).softmax(-1)
        if helper:
            remember(memory, w)
            ok = stage4.allowed(w, "way, no ban") if helper == "view" else recall(w, memory)
            p = p * ok + 1e-9 * ok
        goods.append(w.good)
        obs, r, ate, done = w.step(torch.multinomial(p, 1, generator=rng)[:, 0])
        rs.append(r); ates.append(ate)
    r, ate, good = (torch.stack(z, 1) for z in (rs, ates, goods))
    return dict(energy=float(r.sum(1).mean()), meals=float((ate > 0).sum(1).float().mean()), right=float((ate == good)[ate > 0].float().mean()))


@torch.no_grad()
def rule_energy(rules, n, seed, device="cpu"):
    """Energy per life of the hand-written rule."""
    w, a = Maze(n, rules, seed, device), baselines.Rules(n, seed + 1, device)
    r, ate, done, total = torch.zeros(n, device=device), torch.zeros(n, dtype=torch.long, device=device), False, torch.zeros(n, device=device)
    while not done:
        _, r, ate, done = w.step(a.act(w.view(), ate, r))
        total += r
    return float(total.mean())


def growth(history, window, back):
    """How much more the last `window` updates earned than the `window` updates ending `back` updates earlier, as a share."""
    s = [h["score"] for h in history]
    new, old = s[-window:], s[-window - back:-back]
    return sum(new) / len(new) / (sum(old) / len(old)) - 1


def rules_of(c, name): return Walls(**c["worlds"][name])


def agent(c, name, seed, updates, out, device, say):
    """A trained habit agent, loaded if it is already saved."""
    f = out / f"{name}_{seed}_{updates}.pt"
    if f.exists():
        core, extra = learn.load(f, device)
        return core, extra["history"]
    say(f"{name}, seed {seed}: training, {updates} updates")
    t = time.time()
    core, hist = learn.train(c["variant"], seed, device, rules=rules_of(c, name), hp=dict(c["learning"], updates=updates), make=Maze,
                             log=lambda r: r["update"] % 50 == 0 and say(f"{name}, seed {seed}: update {r['update']}, energy {r['score']:.1f}, good choices {r['right']:.0%}"))
    history = [{k: h[k] for k in ("update", "steps", "score", "right", "see", "feel", "seconds")} for h in hist]
    learn.save(f, core, dict(world=name, seed=seed, updates=updates, history=history))
    say(f"{name}, seed {seed}: trained in {(time.time() - t) / 60:.1f} min")
    return core.eval(), history


def examine(c, name, seed, core, history, device, say):
    """Everything measured on one trained agent: its own lives, the two helpers', the hand-written rule's."""
    rules, n, s, mark = rules_of(c, name), c["lives"], c["check_seed"] + seed, c["criteria"]
    per = {k: lives(core, rules, n, s, helper, device) for k, helper in HELPERS}
    rule, g, own = rule_energy(rules, n, s, device), growth(history, c["window"], c["back"]), per["habit"]["energy"]
    e = dict(seed=seed, updates=history[-1]["update"], lives=per, rule=rule, growth=g, levelled=g < mark["most_growth"], beats_rule=own > rule,
             gain_view=per["view"]["energy"] / own - 1, gain_memory=per["memory"]["energy"] / own - 1,
             history=[{k: h[k] for k in ("update", "score", "right")} for h in history])
    say(f"{name}, seed {seed}: habit {own:.1f}, rule {rule:.1f}, last updates added {g:+.1%}; possible gain in view {e['gain_view']:+.1%}, remembering {e['gain_memory']:+.1%}")
    return e


def screen(c, out, device, say):
    """One agent in each valley; which valley, if any, has room for planning."""
    rows = {}
    for name in c["worlds"]:
        for updates in (c["learning"]["updates"], c["longer"]):
            core, history = agent(c, name, c["first_seed"], updates, out, device, say)
            e = examine(c, name, c["first_seed"], core, history, device, say)
            e["counts"] = e["levelled"] and e["beats_rule"]
            if e["counts"]: break
        rows[name] = e
    fit = [n for n, e in rows.items() if e["counts"] and e["gain_view"] >= c["criteria"]["possible_gain"]]
    chosen = max(fit, key=lambda n: rows[n]["gain_view"]) if fit else None
    result = dict(worlds=rows, chosen=chosen, mark=c["criteria"]["possible_gain"], code={f: digest(f) for f in FILES})
    (out / "screen.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    say(f"screen: {f'the {chosen} valley goes on' if chosen else 'no valley has room for planning: stop'}")
    return result


def confirm(c, name, updates, out, device, say):
    """All five agents in the chosen valley, trained for as long as the first."""
    rows = []
    for seed in c["seeds"]:
        core, history = agent(c, name, seed, updates, out, device, say)
        rows.append(examine(c, name, seed, core, history, device, say))
    gains = {k: stage4.interval([e[f"gain_{k}"] for e in rows]) for k in ("view", "memory")}
    verdict = "continue" if gains["view"]["mean"] >= c["criteria"]["possible_gain"] else "stop"
    result = dict(world=name, updates=updates, networks=rows, gains=gains, mark=c["criteria"]["possible_gain"], verdict=verdict, code={f: digest(f) for f in FILES})
    (out / "gain.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    for k, g in gains.items(): say(f"possible gain, {k}: {g['mean']:+.1%} [{g['low']:+.1%}, {g['high']:+.1%}]")
    say(f"confirm: {verdict}")
    return result


def run(c, out, device, say):
    out.mkdir(parents=True, exist_ok=True)
    s = screen(c, out, device, say)
    if s["chosen"]: confirm(c, s["chosen"], s["worlds"][s["chosen"]]["updates"], out, device, say)


def find_card(want):
    """The device name of the graphics card asked for, so that a second card in the same computer is not used by mistake."""
    for i in range(torch.cuda.device_count()):
        if want in torch.cuda.get_device_name(i): return f"cuda:{i}"
    raise SystemExit(f"no graphics card with {want} in its name")


def card_is_free(want, say, most_used_mb=4000, most_busy=50):
    """So as not to compete with another experiment on the same card."""
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True).stdout
        for line in q.strip().splitlines():
            name, busy, used = (x.strip() for x in line.split(","))
            if want in name:
                say(f"card before starting: {name}, {busy}% busy, {used} MB in use")
                return int(busy) <= most_busy and int(used) <= most_used_mb
    except (OSError, ValueError, subprocess.CalledProcessError) as e:
        say(f"could not read the card's load: {e}")
    return True


def rehearsal(c):
    """The settings cut down to seconds, for finding crashes."""
    return dict(c, learning=dict(c["learning"], updates=6, worlds=32), longer=8, window=2, back=3, lives=32, seeds=c["seeds"][:2])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["run", "rehearse"])
    ap.add_argument("--device")
    a = ap.parse_args()
    c = json.loads(CONFIG.read_text())
    if a.step == "rehearse":
        device = a.device or (find_card(c["card"]) if torch.cuda.is_available() else "cpu")  # on the card where there is one: that is where a crash would matter
        with tempfile.TemporaryDirectory() as tmp:
            c, out = rehearsal(c), pathlib.Path(tmp)
            say = lambda x: print(x, flush=True)
            s = screen(c, out, device, say)
            confirm(c, s["chosen"] or "straight", c["learning"]["updates"], out, device, say)
        print(f"rehearsal finished on {device}", flush=True)
        return
    OUT.mkdir(parents=True, exist_ok=True)

    def say(x):
        line = f"{time.strftime('%H:%M:%S')} {x}"
        print(line, flush=True)
        with open(OUT / "log.txt", "a", encoding="utf-8") as f: f.write(line + "\n")

    device = a.device or find_card(c["card"])
    say(f"stage 4b on {torch.cuda.get_device_name(device) if device.startswith('cuda') else device}, torch {torch.__version__}; files {[(f, digest(f)) for f in FILES]}")
    if device.startswith("cuda") and not card_is_free(c["card"], say):
        say("the card is busy with something else: not started")
        raise SystemExit(1)
    run(c, OUT, device, say)
    say("stage 4b checks: finished")


if __name__ == "__main__": main()
