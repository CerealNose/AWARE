"""Stage 3h: does a map of seen cells help the agent?

Every mark is in configs/mind_stage3h.json, fixed before the first run. The map is written by code (mapmemory.py), not learned.

    helper    stage 4b's two agents, each with and without a helper that heads for a remembered good berry, using only what the
              agent has seen and eaten. Under 10% more energy in both valleys: stop. The larger gain picks the training valley.
    pair      one agent whose map keeps what it has seen, and its twin whose map holds only the current view, seed 11. Both
              train longer once if either is still improving. Under 5% ahead: stop.
    more      four more pairs, trained exactly as long as the first.
    score     the one scored round, on lives not used before. Run only after the protocol is published.

    python -m aware_mind.stage3h run         helper, pair and more, stopping where a mark says; resumes where it stopped
    python -m aware_mind.stage3h rehearse    a tiny pass through every step in a scratch folder, to find crashes first
    python -m aware_mind.stage3h score       the scored round
"""
import argparse
import functools
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import time

import torch

from . import learn, stage4, stage4b
from .core import Core
from .mapmemory import EMPTY, MID, SIDE, UNKNOWN, MapCore, MapMaze, believe, fair_moves
from .maze import Walls
from .stage3 import digest
from .stage4b import steps_to
from .world import MOVES, OBS

ROOT = pathlib.Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "mind_stage3h.json"
OUT = ROOT / "results" / "mind_stage3h"
FILES = ("configs/mind_stage3h.json", *(f"aware_mind/{f}.py" for f in ("world", "maze", "core", "learn", "stage3", "stage4", "stage4b", "mapmemory", "stage3h")))
KINDS = ("map", "twin")


# Windows' own counters, the ones Task Manager shows: find this process's card by its process number, then read all that card holds
COUNTERS = ("$ErrorActionPreference = 'Stop'; "
            "$own = (Get-Counter '\\GPU Process Memory(pid_PID_*)\\Dedicated Usage').CounterSamples | Sort-Object CookedValue | Select-Object -Last 1; "
            "$luid = $own.InstanceName -replace '^pid_[0-9]+_', ''; "
            "(Get-Counter ('\\GPU Adapter Memory(' + $luid + ')\\Dedicated Usage')).CounterSamples[0].CookedValue")
MARK = 2 ** 28  # bytes put on the card so that this process shows up on it


def used_gib(i):
    """Memory in use on card i by every program. Under Windows PyTorch reports only what its own process can see (measured with
    tools/card_probe.py: 6 GB held by a second process did not show), so there the figure comes from Windows' counters."""
    if sys.platform != "win32":
        free, total = torch.cuda.mem_get_info(i)
        return (total - free) / 2 ** 30
    mark = torch.ones(MARK, dtype=torch.uint8, device=f"cuda:{i}")
    torch.cuda.synchronize(i)
    q = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", COUNTERS.replace("PID", str(os.getpid()))], capture_output=True, text=True, timeout=120)
    del mark
    torch.cuda.empty_cache()
    if q.returncode or not q.stdout.strip(): raise SystemExit(f"stop: cannot tell how much of the card is in use: {q.stderr.strip()[:300]}")
    return (float(q.stdout.strip().replace(",", ".")) - MARK) / 2 ** 30


def card(want, most_used_gib):
    """The graphics card whose name contains `want`, and how much of its memory is in use. Stops where the card cannot be seen,
    where its use cannot be read, or where it is in use, so as not to compete with another experiment."""
    found = [i for i in range(torch.cuda.device_count()) if want in torch.cuda.get_device_name(i)]
    if not found: raise SystemExit(f"stop: no graphics card with {want} in its name can be seen")
    used = used_gib(found[0])
    if used > most_used_gib: raise SystemExit(f"stop: the card is in use, {used:.1f} GB")
    return f"cuda:{found[0]}", used


def rules_of(c, world, setting="as trained"):
    s = dict(c["settings"][setting])
    if s.pop("other", False): world = next(w for w in c["worlds"] if w != world)
    walls, changes = s.pop("walls", None), s.pop("changes", None)
    args = dict(c["worlds"][world], **s)
    if walls: args["walls"] = walls[world]
    if changes: args["changes"] = tuple(tuple(x) for x in changes)
    return Walls(**args)


def load(path, device="cpu"):
    d = torch.load(path, map_location=device, weights_only=True)
    core = MapCore(d["width"], d["state"]).to(device)
    core.load_state_dict(d["weights"])
    return core.eval(), json.loads(d["extra"])


def summary(rs, ates, goods):
    r, ate, good = (torch.stack(z, 1) for z in (rs, ates, goods))
    return dict(energy=float(r.sum(1).mean()), meals=float((ate > 0).sum(1).float().mean()), right=float((ate == good)[ate > 0].float().mean()))


@torch.no_grad()
def lives(core, world, seed, helper=False, donor=False):
    """One whole life in every world, the agent choosing by its own habit. `helper` leaves only the fair helper's moves open.
    `donor` gives the agent the map of another world's life in place of its own."""
    rng = torch.Generator(device=world.dev).manual_seed(seed + 7)
    obs, h = world.observe(), core.start(world.n, world.dev)
    belief, done, rs, ates, goods = torch.zeros(world.n, dtype=torch.long, device=world.dev), False, [], [], []
    while not done:
        x = obs if isinstance(core, MapCore) else obs[:, :OBS]  # stage 4b's agents have no map to read
        if donor: x = torch.cat([x[:, :OBS], x[:, OBS:].roll(1, 0)], 1)
        y, h = core(x[:, None], h)
        p = core.act(y[:, 0]).softmax(-1)
        if helper:
            ok = fair_moves(world, belief)
            p = p * ok + 1e-9 * ok
        goods.append(world.good)
        obs, r, ate, done = world.step(torch.multinomial(p, 1, generator=rng)[:, 0])
        belief = believe(belief, ate, r)
        rs.append(r); ates.append(ate)
    return summary(rs, ates, goods)


def first_moves(d):
    """The moves that start a shortest way, from the middle of the map."""
    beside = MOVES[:4].to(d.device) + MID
    near = d[:, beside[:, 0], beside[:, 1]]
    best = near.min(1, keepdim=True).values
    return (near == best) & (best < SIDE * SIDE)


@torch.no_grad()
def rule_lives(world, seed):
    """The hand-written rule that uses the map: to the nearest remembered berry of the kind believed good (before the first meal,
    of either kind); where there is none, to the nearest cell never seen. It never steps onto a berry it believes harmful."""
    rng = torch.Generator(device=world.dev).manual_seed(seed + 7)
    belief, done, rs, ates, goods = torch.zeros(world.n, dtype=torch.long, device=world.dev), False, [], [], []
    while not done:
        cells, sure = world.map.cells, (belief > 0)[:, None, None]
        wanted = torch.where(sure, cells == (belief + 1)[:, None, None], cells > 2)
        bad = sure & (cells == (6 - belief)[:, None, None])  # the other kind, as the map writes it
        open_ = ((cells == UNKNOWN) | (cells == EMPTY) | wanted) & ~bad
        way, explore = first_moves(steps_to(open_, wanted)), first_moves(steps_to(open_, cells == UNKNOWN))
        ok = torch.where(way.any(1, keepdim=True), way, explore)
        ok = torch.where(ok.any(1, keepdim=True), ok, True)
        goods.append(world.good)
        _, r, ate, done = world.step(torch.multinomial(ok.float(), 1, generator=rng)[:, 0])
        belief = believe(belief, ate, r)
        rs.append(r); ates.append(ate)
    return summary(rs, ates, goods)


def write(path, result):
    """Whole or not at all."""
    t = path.with_suffix(".tmp")
    t.write_text(json.dumps(dict(result, code={f: digest(f) for f in FILES}), indent=1) + "\n", encoding="utf-8")
    t.replace(path)
    return result


def agent(c, world, kind, seed, updates, out, device, say):
    """A trained agent, loaded if it is already saved."""
    f = out / f"{kind}_{world}_{seed}_{updates}.pt"
    if f.exists():
        core, extra = load(f, device)
        return core, extra["history"]
    say(f"{kind} agent, {world} valley, seed {seed}: training, {updates} updates")
    t = time.time()
    torch.manual_seed(seed)  # before the core is built, so that both twins start from the same weights
    core = MapCore().to(device)
    core, hist = learn.train(c["variant"], seed, device, rules=rules_of(c, world), hp=dict(c["learning"], updates=updates), core=core,
                             make=functools.partial(MapMaze, keep=kind == "map"),
                             log=lambda r: r["update"] % 50 == 0 and say(f"{kind} agent, seed {seed}: update {r['update']}, energy {r['score']:.1f}, good choices {r['right']:.0%}"))
    history = [{k: h[k] for k in ("update", "steps", "score", "right", "see", "feel", "seconds")} for h in hist]
    part = f.with_suffix(".tmp")
    learn.save(part, core, dict(world=world, kind=kind, seed=seed, updates=updates, history=history))
    part.replace(f)
    say(f"{kind} agent, seed {seed}: trained in {(time.time() - t) / 60:.1f} min")
    return core.eval(), history


def helper_step(c, out, device, say, rehearsing=False):
    """What a helper that remembers could add to stage 4b's agents, using only what they have seen and eaten."""
    rows = {}
    for name in c["worlds"]:
        path = ROOT / c["stage4b_networks"].format(world=name)
        if path.exists(): core = learn.load(path, device)[0]
        elif rehearsing: core = Core().to(device).eval()
        else: raise SystemExit(f"stop: stage 4b's network is not at {path.relative_to(ROOT)}")
        rules, n, s = rules_of(c, name), c["lives"], c["check_seed"] + c["first_seed"]  # stage 4b's own check lives
        habit = lives(core, MapMaze(n, rules, s, device), s)
        fair = lives(core, MapMaze(n, rules, s, device), s, helper=True)
        before, knowing = (stage4b.lives(core, rules, n, s, h, device) for h in (None, "memory"))
        if abs(habit["energy"] - before["energy"]) > .5: raise SystemExit("stop: the unaided lives are not those of stage 4b's check")
        rows[name] = dict(habit=habit, fair=fair, gain=fair["energy"] / habit["energy"] - 1, stage4b_habit=before, stage4b_helper=knowing)
        say(f"{name} valley: unaided {habit['energy']:.1f}, fair helper {fair['energy']:.1f} ({rows[name]['gain']:+.1%}); stage 4b's helper, which knew more, {knowing['energy']:.1f}")
    fit = [w for w, r in rows.items() if r["gain"] >= c["criteria"]["helper_gain"]]
    chosen = max(fit, key=lambda w: rows[w]["gain"]) if fit else None
    say(f"helper: {f'the {chosen} valley goes on' if chosen else 'under the mark in both valleys: stop'}")
    return write(out / "helper.json", dict(worlds=rows, chosen=chosen, mark=c["criteria"]["helper_gain"]))


def pair(c, world, seed, updates, out, device, say):
    """The map agent and its twin for one seed, and how far ahead the map agent is on practice lives."""
    rules, n, s, row = rules_of(c, world), c["lives"], c["pair_seed"] + seed, dict(seed=seed, updates=updates, growth={})
    for kind in KINDS:
        core, history = agent(c, world, kind, seed, updates, out, device, say)
        row["growth"][kind] = stage4b.growth(history, c["window"], c["back"])
        row[kind] = lives(core, MapMaze(n, rules, s, device, keep=kind == "map"), s)
    row["gain"] = row["map"]["energy"] / row["twin"]["energy"] - 1
    say(f"pair {seed}: map {row['map']['energy']:.1f}, twin {row['twin']['energy']:.1f}, ahead {row['gain']:+.1%}; last updates added {row['growth']['map']:+.1%} and {row['growth']['twin']:+.1%}")
    return row


def run(c, out, device, say, rehearsing=False):
    out.mkdir(parents=True, exist_ok=True)
    world = helper_step(c, out, device, say, rehearsing)["chosen"] or ("corner" if rehearsing else None)
    if not world: return
    for updates in (c["learning"]["updates"], c["longer"]):
        first = pair(c, world, c["first_seed"], updates, out, device, say)
        first["levelled"] = all(g < c["criteria"]["most_growth"] for g in first["growth"].values())
        if first["levelled"]: break
    verdict = "continue" if first["gain"] >= c["criteria"]["pair_gain"] else "stop"
    write(out / "pair.json", dict(world=world, first=first, mark=c["criteria"]["pair_gain"], verdict=verdict))
    say(f"first pair: {verdict}")
    if verdict == "stop" and not rehearsing: return
    rows = [first] + [pair(c, world, seed, first["updates"], out, device, say) for seed in c["seeds"][1:]]
    gains = stage4.interval([r["gain"] for r in rows])
    write(out / "pairs.json", dict(world=world, updates=first["updates"], pairs=rows, gain=gains))
    say(f"five pairs on practice lives: {gains['mean']:+.1%} [{gains['low']:+.1%}, {gains['high']:+.1%}]")


def score(c, out, device, say):
    """The one scored round. Deterministic: run again after a crash, it gives the same figures."""
    if (out / "score.json").exists(): raise SystemExit("stop: the scored round has been run")
    p = json.loads((out / "pairs.json").read_text(encoding="utf-8"))
    world, updates = p["world"], p["updates"]
    cores = {(k, s): load(out / f"{k}_{world}_{s}_{updates}.pt", device)[0] for k in KINDS for s in c["seeds"]}
    results = {}
    for i, setting in enumerate(c["settings"]):
        rules, rows = rules_of(c, world, setting), []
        for seed in c["seeds"]:
            s = c["score_seed"] + 1000 * i + seed
            fresh = functools.partial(MapMaze, c["lives"], rules, s, device)
            row = dict(seed=seed, map=lives(cores["map", seed], fresh(), s), twin=lives(cores["twin", seed], fresh(keep=False), s),
                       donor=lives(cores["map", seed], fresh(), s, donor=True), rule=rule_lives(fresh(), s))
            for k in ("map", "donor", "rule"): row[f"gain_{k}"] = row[k]["energy"] / row["twin"]["energy"] - 1
            rows.append(row)
            say(f"{setting}, seed {seed}: map {row['map']['energy']:.1f}, twin {row['twin']['energy']:.1f}, other map {row['donor']['energy']:.1f}, rule {row['rule']['energy']:.1f}")
        results[setting] = dict(pairs=rows, gains={k: stage4.interval([r[f"gain_{k}"] for r in rows]) for k in ("map", "donor", "rule")})
    g = results["as trained"]["gains"]
    marks = {"map agents at least 5% ahead": g["map"]["mean"] >= c["criteria"]["pass_gain"], "lower 95% limit above zero": g["map"]["low"] > 0,
             "another world's map gains nothing": g["donor"]["low"] <= 0}
    verdict = "pass" if all(marks.values()) else "fail"
    say(f"scored round: {verdict}; " + "; ".join(f"{k}: {'met' if v else 'not met'}" for k, v in marks.items()))
    return write(out / "score.json", dict(world=world, updates=updates, settings=results, marks=marks, verdict=verdict))


def rehearsal(c):
    """The settings cut down to seconds, for finding crashes. Its scored round has seeds of its own, so that it never plays the
    lives kept for the real one."""
    return dict(c, learning=dict(c["learning"], updates=6, worlds=16), longer=8, window=2, back=3, lives=16, seeds=c["seeds"][:2], score_seed=c["score_seed"] + 2_000_000)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["run", "rehearse", "score"])
    ap.add_argument("--device")
    a = ap.parse_args()
    c = json.loads(CONFIG.read_text())
    if a.step == "rehearse":
        device = a.device or (card(c["card"], c["most_used_gib"])[0] if torch.cuda.is_available() else "cpu")  # on the card where there is one: that is where a crash would matter
        with tempfile.TemporaryDirectory() as tmp:
            c, out = rehearsal(c), pathlib.Path(tmp)
            say = functools.partial(print, flush=True)
            run(c, out, device, say, rehearsing=True)
            score(c, out, device, say)
        print(f"rehearsal finished on {device}", flush=True)
        return
    OUT.mkdir(parents=True, exist_ok=True)

    def say(x):
        line = f"{time.strftime('%H:%M:%S')} {x}"
        print(line, flush=True)
        with open(OUT / "log.txt", "a", encoding="utf-8") as f: f.write(line + "\n")

    device, used = (a.device, None) if a.device else card(c["card"], c["most_used_gib"])
    name = torch.cuda.get_device_name(device) if device.startswith("cuda") else device
    say(f"stage 3h {a.step} on {name}{'' if used is None else f', {used:.1f} GB in use before starting'}, torch {torch.__version__}; files {[(f, digest(f)) for f in FILES]}")
    if a.step == "run": run(c, OUT, device, say)
    else: score(c, OUT, device, say)
    say(f"stage 3h {a.step}: finished")


if __name__ == "__main__": main()
