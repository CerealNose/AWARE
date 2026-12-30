"""Stage 3d: does rehearsal hold on to the first world better when the stored lives include random moves? Six new networks are
trained as in stage 1b (version B); five are then copied and trained on in the mirrored world three ways, and judged by
docs/mind/STAGE3D.md and configs/mind_stage3d.json.

    python -m aware_mind.stage3d --networks     train the new first-world networks
    python -m aware_mind.stage3d --practice     on the network never scored: 3c's store, stores with random moves, both worlds
    python -m aware_mind.stage3d                run or resume the scored seeds, then report (needs the chosen share in the config)
    python -m aware_mind.stage3d --report       recompute the summary from saved results
    python -m aware_mind.stage3d --rehearse     a tiny pass through the whole path in a scratch folder, to find crashes first

--seeds limits the networks and --arms the practice arms, so that two cards can share the work without doing anything twice.

The three ways: rehearsal on lives the network lived by its own choices (3c's store); rehearsal on lives in which a share of the
moves were random, keeping what the network would have done and expected at each step; and, as a ceiling that needs the first
world during training, learning both worlds side by side. Only the second is judged, against the first.
"""
import argparse
import copy
import json
import os
import pathlib
import tempfile
import time

import numpy as np
import torch

from . import baselines, learn, stage3c
from .stage1 import interval
from .stage3 import card_is_free, digest
from .world import MIRROR, TRAIN, Valley

ROOT = pathlib.Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "mind_stage3d.json"
FILES = ("configs/mind_stage3d.json", *(f"aware_mind/{f}.py" for f in ("world", "core", "learn", "evaluate", "baselines", "stage3", "stage3c", "stage3d")))
ARMS = {"own moves": "narrow", "random moves": "wider", "both worlds": "both"}  # name, and how its scored files are tagged
AFTER = 40  # steps of a life before the question of which world the network expects is asked


class BothWorlds(Valley):
    """Odd-numbered valleys have mirrored moves and even-numbered ones do not. The agent senses the move it chose."""
    def step(s, action):
        go = torch.where((s.row % 2 == 1) & (action < 4), action ^ 1, action)
        _, out, ate, done = super().step(go)
        s.last_action = action
        return s.observe(), out, ate, done


@torch.no_grad()
def store(core, n, seed, share, device="cpu"):
    """The stored first-world lives. With share 0 this is 3c's store, by 3c's own code. Otherwise each move is replaced, with that
    chance, by one drawn evenly from the five; the stored action chances, values and predictions are what the network gives while
    reading those lives."""
    if share == 0: return stage3c.first_world_lives(core, n, seed, device)
    core.eval()
    world = Valley(n, TRAIN, seed, device)
    own, chance = stage3c.dice(seed + 7, device), stage3c.dice(seed + 11, device)
    obs, h, seen, acts, done = world.reset(), core.start(n, device), [], [], False
    while not done:
        y, h = core(obs[:, None], h)
        a = torch.multinomial(core.act(y[:, 0]).softmax(-1), 1, generator=own)[:, 0]
        swap = torch.rand(n, generator=chance, device=world.dev) < share
        a = torch.where(swap, torch.randint(0, 5, (n,), generator=chance, device=world.dev), a)
        seen.append(obs); acts.append(a)
        obs, _, _, done = world.step(a)
    seen, acts = torch.stack(seen, 1), torch.stack(acts, 1)
    out = {k: [] for k in ("policy", "value", "see", "feel")}
    for i in torch.arange(n, device=world.dev).split(256):
        y, _ = core(seen[i], core.start(len(i), device))
        see, feel = core.foresee(y, acts[i])
        for k, v in zip(out, (core.act(y).log_softmax(-1), core.value(y)[..., 0], see.log_softmax(-1), feel.log_softmax(-1))): out[k].append(v)
    return dict(obs=seen, a=acts, **{k: torch.cat(v) for k, v in out.items()})


@torch.no_grad()
def expected(core, rules, n, seed, device="cpu"):
    """One life each, lived as scoring lives it. For each life: the share of its telling moves after step AFTER on which the
    network's own next-view prediction shows the mirrored shift, the number of telling moves, and the energy. A move tells when the
    plain and the mirrored shift would show different things and the prediction matches one of them better."""
    core.eval()
    L = learn.live(core, Valley(n, rules, seed, device), rng=stage3c.dice(seed + 7, device))
    guess = []
    for i in torch.arange(n, device=L["a"].device).split(256):
        y, _ = core(L["obs"][i], core.start(len(i), device))
        guess.append(core.foresee(y, L["a"][i])[0].argmax(-1))
    guess, a, view = torch.cat(guess)[:, AFTER:], L["a"][:, AFTER:], L["view"][:, AFTER:]
    move, flat = a < 4, view.flatten(0, 1)
    plain = baselines.shifted(flat, a.flatten()).view_as(view)
    flipped = baselines.shifted(flat, torch.where(move, a ^ 1, a).flatten()).view_as(view)
    differ = move[..., None] & (plain >= 0) & (flipped >= 0) & (plain != flipped)
    as_plain, as_flipped = ((guess == plain) & differ).sum(-1), ((guess == flipped) & differ).sum(-1)
    told = as_plain != as_flipped
    share = (told & (as_flipped > as_plain)).sum(1).float() / told.sum(1).clamp_min(1)
    return share, told.sum(1), L["r"].sum(1)


def which_world(share, told, energy, world):
    """Lives sorted by the world their predictions expect: wrong (the other world on over 80% of telling moves), unsure, or right.
    Lives with fewer than five telling moves are counted apart."""
    some = told >= 5
    mirrored, plain = some & (share > .8), some & (share < .2)
    wrong, right = (mirrored, plain) if world == "first" else (plain, mirrored)
    unsure = some & ~wrong & ~right
    mean = lambda m: float(energy[m].mean()) if m.any() else None
    return dict(wrong=float(wrong.float().mean()), unsure=float(unsure.float().mean()), untold=float((~some).float().mean()), energy_wrong=mean(wrong), energy_right=mean(right))


def measure(core, c, seed, device):
    """3c's figures for both worlds, and which world the network expects, on the same new lives."""
    out = stage3c.both(core, seed, c, device)
    for name, rules in (("first", TRAIN), ("mirrored", MIRROR)):
        out[name].update(which_world(*expected(core, rules, c["lives"], seed, device), name))
    return out


def train_network(c, seed, out, device, say):
    """A new first-world network, trained exactly as version B was in stage 1b. Used whatever it scores."""
    f, meta = out / f"B_{seed}.pt", out / f"B_{seed}.json"
    if meta.exists(): return
    t = time.time()
    core, hist = learn.train("standard", seed, device, hp=dict(updates=c["network_updates"], worlds=c["worlds"], balance_meals=True),
                             log=lambda r: r["update"] % 100 == 0 and say(f"network {seed}: update {r['update']}, energy {r['score']:.1f}"))
    seconds = time.time() - t
    learn.save(f, core, dict(variant="standard", version="B", seed=seed, steps=hist[-1]["steps"]))
    energy = stage3c.energy(core, TRAIN, c["lives"], 900_000 + seed, device)
    meta.write_text(json.dumps(dict(seed=seed, seconds=seconds, card=card(device), energy=energy, training_energy=[h["score"] for h in hist])))
    say(f"network {seed} done in {seconds / 60:.1f} min: first-world energy {energy:.1f}")


def card(device): return torch.cuda.get_device_name() if device == "cuda" else "processor"


def learn_arm(c, net, kept, share, seed, test_seed, out, tag, device, say):
    """One copy of one network, trained on in one way: with rehearsal of `kept` in the mirrored world, or, when `kept` is None, in
    both worlds side by side. Skipped if its result is already saved."""
    f = out / f"{tag}.json"
    if f.exists(): return json.loads(f.read_text())
    core, hp, t = copy.deepcopy(net), stage3c.settings(c, c["updates"]), time.time()
    way = dict(rules=TRAIN, make=BothWorlds) if kept is None else dict(rules=MIRROR, extra=stage3c.rehearsal(kept, c["rehearsal_strength"], 80_000 + seed, hp))
    point = lambda k, u: dict(update=u, first=stage3c.energy(k, TRAIN, c["curve_lives"], c["curve_seed"] + seed, device), mirrored=stage3c.energy(k, MIRROR, c["curve_lives"], c["curve_seed"] + seed, device))
    result, curve = dict(tag=tag, share=share, seed=seed, test_seed=test_seed, before=measure(core, c, test_seed, device)), [point(core, 0)]

    def watch(k, opt, r):
        u = r["update"]
        if u % c["curve_every"] == 0 or u == c["updates"]:
            curve.append(point(k, u))
            if u % (4 * c["curve_every"]) == 0: say(f"{tag}: update {u}, first-world energy {curve[-1]['first']:.1f}, mirrored {curve[-1]['mirrored']:.1f}")
        if u in (c["middle"], c["updates"]):
            learn.save(out / f"{tag}_u{u}.pt", k, dict(tag=tag, share=share, seed=seed, update=u))
            result["middle" if u == c["middle"] else "end"] = measure(k, c, test_seed, device)
        k.train()  # measuring leaves the network in evaluation mode, in which a GPU cannot learn

    _, hist = learn.train("standard", seed + 800, device, hp=hp, keep=watch, core=core, **way)
    result.update(curve=curve, training_energy=[h["score"] for h in hist], seconds=time.time() - t, card=card(device))
    f.write_text(json.dumps(result))
    say(f"{tag} done in {(time.time() - t) / 60:.1f} min: first world {result['before']['first']['energy']:.1f} -> {result['end']['first']['energy']:.1f}, mirrored {result['end']['mirrored']['energy']:.1f}, wrong-world lives {result['end']['first']['wrong']:.0%}")
    return result


def load_network(out, seed, device): return learn.load(out / f"B_{seed}.pt", device)[0]


def practice_tag(arm): return "practice_both" if arm == "both" else f"practice_store_{arm}"


def practice_arms(c): return ["0", *(str(s) for s in c["practice_shares"]), "both"]


def practice(c, arms, out, device, say):
    seed = c["practice_seed"]
    net = load_network(out, seed, device)
    for arm in arms:
        if (out / f"{practice_tag(arm)}.json").exists(): continue
        share = None if arm == "both" else float(arm)
        kept = None if arm == "both" else store(net, c["store_lives"], 70_000 + seed, share, device)
        learn_arm(c, net, kept, share, seed, c["practice_test_seed"], out, practice_tag(arm), device, say)
    practice_summary(c, out, say)


def practice_summary(c, out, say):
    """The rule for choosing the share, fixed before practice: of the stores with random moves, the one whose weaker share is
    largest. Scoring goes ahead only if one of them reaches both marks."""
    files = {arm: out / f"{practice_tag(arm)}.json" for arm in practice_arms(c)}
    missing = [arm for arm, f in files.items() if not f.exists()]
    if missing: return say(f"practice arms still to run: {', '.join(missing)}")
    rows = []
    for arm, f in files.items():
        r = json.loads(f.read_text())
        rows.append(dict(arm=arm, **stage3c.shares(r), kept_middle=stage3c.shares(r, "middle")["kept"], mirrored_middle=stage3c.shares(r, "middle")["mirrored"],
                         wrong=r["end"]["first"]["wrong"], minutes=r["seconds"] / 60, card=r["card"]))
    wider = [x for x in rows if x["arm"] not in ("0", "both")]
    mark = c["criteria"]
    best = max(wider, key=lambda x: min(x["kept"], x["mirrored"]))
    result = dict(network=c["practice_seed"], rows=rows, chosen=float(best["arm"]), pass_possible=any(x["kept"] >= mark["kept"] and x["mirrored"] >= mark["mirrored"] for x in wider))
    (out / "practice.json").write_text(json.dumps(result, indent=1))
    for x in rows: say(f"practice, {x['arm']}: kept {x['kept']:.0%}, mirrored {x['mirrored']:.0%} of the old first-world energy (at {c['middle']} updates {x['kept_middle']:.0%} and {x['mirrored_middle']:.0%}); wrong-world lives {x['wrong']:.0%}; {x['minutes']:.0f} min on {x['card']}")
    say(f"practice: a pass is {'possible' if result['pass_possible'] else 'NOT possible'}; chosen share {result['chosen']}")
    return result


def scored(c, seeds, out, device, say):
    if c["share"] is None: raise ValueError("the share is not fixed yet: run --practice, write it into the config and publish the protocol first")
    for seed in seeds:
        net, test_seed = load_network(out, seed, device), c["test_seed"] + 10 * seed
        for name, tag in ARMS.items():
            if (out / f"{tag}_{seed}.json").exists(): continue
            share = {"own moves": 0, "random moves": c["share"], "both worlds": None}[name]
            kept = None if share is None else store(net, c["store_lives"], 70_000 + seed, share, device)
            learn_arm(c, net, kept, share, seed, test_seed, out, f"{tag}_{seed}", device, say)


def finished(c, out): return all((out / f"{t}_{s}.json").exists() for t in ARMS.values() for s in c["seeds"])


def report(c, out):
    g, seeds = c["criteria"], c["seeds"]
    R = {name: [json.loads((out / f"{t}_{s}.json").read_text()) for s in seeds] for name, t in ARMS.items()}
    measures = {}
    for name, runs in R.items():
        d = {}
        for at in ("middle", "end"):
            for k in ("kept", "mirrored"): d[f"{k}_{at}"] = interval(np.array([stage3c.shares(r, at)[k] for r in runs]))
        for when in ("before", "end"):
            for world in ("first", "mirrored"):
                for k in ("energy", "after_change", "outcome", "wrong", "unsure", "untold"):
                    x = [r[when][world][k] for r in runs]
                    d[f"{when}_{world}_{k}"] = None if any(v is None for v in x) else interval(np.array(x))
        measures[name] = d
    W, N = measures["random moves"], measures["own moves"]
    paired = lambda k: interval(np.array(W[k]["seeds"]) - np.array(N[k]["seeds"]))
    gain, wrong = paired("kept_end"), paired("end_first_wrong")
    pct = lambda q: f"{q['mean']:.0%} [{q['low']:.0%}, {q['high']:.0%}]"
    rows = [dict(id="N1", what=f"with random moves stored, rehearsal keeps at least {g['kept']:.0%} of its first-world energy", found=pct(W["kept_end"]), result="pass" if W["kept_end"]["mean"] >= g["kept"] else "fail"),
            dict(id="N2", what=f"and earns at least {g['mirrored']:.0%} of that energy in the mirrored world", found=pct(W["mirrored_end"]), result="pass" if W["mirrored_end"]["mean"] >= g["mirrored"] else "fail"),
            dict(id="N3", what="and keeps more than with its own moves stored (95% interval of the difference above zero)", found=pct(gain), result="pass" if gain["low"] > 0 else "fail")]
    D = dict(criteria=rows, passed=all(x["result"] == "pass" for x in rows), share=c["share"], updates=c["updates"], middle=c["middle"], gain=gain,
             prediction=dict(what="fewer first-world lives expect mirrored moves with random moves stored", difference=wrong, held=bool(wrong["high"] < 0)),
             measures=measures, cards={str(s): sorted({r["card"] for runs in R.values() for r in runs if r["seed"] == s}) for s in seeds})
    (out / "summary.json").write_text(json.dumps(D, indent=1))
    return D


def show(D, say):
    for h in D["criteria"]: say(f"{h['id']}: {h['result'].upper()} {h['what']}: {h['found']}")
    for m, d in D["measures"].items(): say(f"{m}: first world kept {d['kept_end']['mean']:.0%}, mirrored world {d['mirrored_end']['mean']:.0%}, wrong-world lives in the first world {d['end_first_wrong']['mean']:.0%} (at {D['middle']} updates: kept {d['kept_middle']['mean']:.0%}, mirrored {d['mirrored_middle']['mean']:.0%})")
    p = D["prediction"]
    say(f"prediction ({p['what']}): {'held' if p['held'] else 'did not hold'}, difference {p['difference']['mean']:+.0%} [{p['difference']['low']:+.0%}, {p['difference']['high']:+.0%}]")
    say(f"all three criteria passed: {D['passed']}")


def main():
    a = argparse.ArgumentParser()
    for x in ("--networks", "--practice", "--report", "--rehearse"): a.add_argument(x, action="store_true")
    a.add_argument("--seeds", nargs="+", type=int)
    a.add_argument("--arms", nargs="+")
    a.add_argument("--folder")  # where a rehearsal writes, instead of a new scratch folder
    a = a.parse_args()
    c = json.loads(CONFIG.read_text(encoding="utf-8"))
    out = ROOT / "results" / "mind_stage3d"
    if a.rehearse or a.folder:  # other seeds, so that nothing is learned about the real networks or lives
        out = pathlib.Path(a.folder or tempfile.mkdtemp())
        c.update(seeds=[901, 902, 903, 904, 905], practice_seed=906, test_seed=990_000, practice_test_seed=980_000, curve_seed=970_000, lives=64, curve_lives=16,
                 curve_every=2, network_updates=2, updates=4, middle=2, worlds=32, store_lives=64, share=c["share"] or 0.4)
    out.mkdir(parents=True, exist_ok=True)
    def say(x):
        line = f"{time.strftime('%H:%M:%S')} {x}"; print(line, flush=True)
        with open(out / f"log_card{os.environ.get('CUDA_VISIBLE_DEVICES') or 0}.txt", "a", encoding="utf8") as f: f.write(line + "\n")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.report: return show(report(c, out), say)
    if device == "cpu" and os.environ.get("CUDA_VISIBLE_DEVICES"): return say("the graphics card asked for cannot be seen: nothing was started")
    if device == "cuda" and not card_is_free(say): return say("the card is busy: nothing was started")
    what = " rehearsal" if a.rehearse else " networks" if a.networks else " practice" if a.practice else ""
    say(f"stage 3d{what} on {card(device)}, torch {torch.__version__}; files {[(f, digest(f)) for f in FILES]}")
    if a.rehearse:
        for seed in [c["practice_seed"], *c["seeds"]]: train_network(c, seed, out, device, say)
        practice(c, practice_arms(c), out, device, say)
        scored(c, c["seeds"], out, device, say)
        show(report(c, out), say)
        return say(f"rehearsal finished, in {out}")
    if a.networks:
        for seed in a.seeds or [*c["seeds"], c["practice_seed"]]: train_network(c, seed, out, device, say)
        return say("networks finished")
    if a.practice:
        practice(c, a.arms or practice_arms(c), out, device, say)
        return say("practice finished")
    scored(c, a.seeds or c["seeds"], out, device, say)
    if not finished(c, out): return say("these seeds are finished; the report waits for the rest")
    show(report(c, out), say)
    say("stage 3d finished")


if __name__ == "__main__": main()
