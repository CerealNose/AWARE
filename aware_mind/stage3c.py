"""Stage 3c: can a network learn a world with mirrored moves without losing the first one? Each frozen version-B network is copied
and trained on in the mirrored world three ways, then judged by docs/mind/STAGE3C.md and configs/mind_stage3c.json.

    python -m aware_mind.stage3c --check      practice on a version-A network that is never scored, to choose the strengths
    python -m aware_mind.stage3c              run or resume the scored seeds, then report (needs the chosen strengths in the config)
    python -m aware_mind.stage3c --report     recompute the summary from saved results
    python -m aware_mind.stage3c --rehearse   a tiny pass through the whole path in a scratch folder, to find crashes before the real one

The three ways are: no protection; rehearsal (each step of learning also holds the network to what it did and expected in stored
first-world lives, after Rolnick et al. 2019); and a weight penalty (elastic weight consolidation, Kirkpatrick et al. 2017), at the strength the written rule picked in practice
and, added after seeing practice, at a second one.
"""
import argparse
import copy
import json
import pathlib
import tempfile
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import evaluate, learn
from .core import Core
from .stage1 import interval
from .stage3 import card_is_free, digest
from .world import MIRROR, TRAIN, Valley

ROOT = pathlib.Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "mind_stage3c.json"
FILES = ("configs/mind_stage3c.json", *(f"aware_mind/{f}.py" for f in ("world", "core", "learn", "evaluate", "stage3", "stage3c")))
ADDED = "penalty, added after practice"  # a second penalty strength, chosen after seeing practice, not by the written rule
METHODS = {"no protection": "none", "rehearsal": "rehearsal", "penalty": "penalty", ADDED: "penalty_added"}  # name, and how its files are tagged
STRENGTHS = {"rehearsal": "rehearsal_strength", "penalty": "penalty_strength", ADDED: "added_penalty_strength"}  # their config keys


def dice(seed, device): return torch.Generator(device=device).manual_seed(seed)


@torch.no_grad()
def first_world_lives(core, n, seed, device="cpu"):
    """The store: lives the network lives in the first world before it meets the new one, with what it did and expected at every step."""
    core.eval()
    L = learn.live(core, Valley(n, TRAIN, seed, device), rng=dice(seed + 7, device))
    out = {k: [] for k in ("policy", "value", "see", "feel")}
    for i in torch.arange(n, device=device).split(256):
        y, _ = core(L["obs"][i], core.start(len(i), device))
        see, feel = core.foresee(y, L["a"][i])
        for k, v in zip(out, (core.act(y).log_softmax(-1), core.value(y)[..., 0], see.log_softmax(-1), feel.log_softmax(-1))): out[k].append(v)
    return dict(obs=L["obs"], a=L["a"], **{k: torch.cat(v) for k, v in out.items()})


def gap(old, new):
    """How far new log-chances are from old ones: the Kullback-Leibler divergence, averaged."""
    return (old.exp() * (old - new)).sum(-1).mean()


def rehearsal(kept, strength, seed, hp):
    """An extra loss that holds the network to its old action chances, values and predictions on stored lives. Each update draws as
    many stored lives as it lives new ones and splits them the same way, so every step of learning sees the two in equal number."""
    dev = kept["obs"].device
    g, drawn = dice(seed, dev), {}
    def extra(core, u, j):
        if drawn.get("update") != u: drawn.update(update=u, parts=torch.randperm(len(kept["obs"]), generator=g, device=dev)[:hp["worlds"]].chunk(hp["parts"]))
        i = drawn["parts"][j % len(drawn["parts"])]
        y, _ = core(kept["obs"][i], core.start(len(i), dev))
        see, feel = core.foresee(y, kept["a"][i])
        acted, worth = gap(kept["policy"][i], core.act(y).log_softmax(-1)), F.mse_loss(core.value(y)[..., 0], kept["value"][i])
        return strength * (acted + hp["value"] * worth + gap(kept["see"][i], see.log_softmax(-1)) + gap(kept["feel"][i], feel.log_softmax(-1)))
    return extra


def importance(core, kept, samples, seed):
    """Diagonal Fisher information of the policy at the old weights: the mean squared gradient of the log chance of an action drawn
    from the policy itself, at steps drawn from the stored lives."""
    g, dev = torch.Generator().manual_seed(seed), kept["obs"].device
    n, T = kept["a"].shape
    lives, steps = torch.randint(0, n, (samples,), generator=g), torch.randint(0, T, (samples,), generator=g)
    core.train()  # a GPU passes gradients back through a GRU only in training mode
    total = {k: torch.zeros_like(p) for k, p in core.named_parameters()}
    for i, t in zip(lives.tolist(), steps.tolist()):
        y, _ = core(kept["obs"][i:i + 1, :t + 1], core.start(1, dev))
        chance = core.act(y[:, -1]).log_softmax(-1)[0]
        a = int(torch.multinomial(chance.detach().exp().cpu(), 1, generator=g))
        core.zero_grad(set_to_none=True); chance[a].backward()
        for k, p in core.named_parameters():
            if p.grad is not None: total[k] += p.grad.detach() ** 2
    core.zero_grad(set_to_none=True)
    return {k: v / samples for k, v in total.items()}


def penalty(core, weight, strength):
    """An extra loss that pulls each weight back towards its old value, the harder the more the old policy depended on it."""
    old = {k: p.detach().clone() for k, p in core.named_parameters()}
    def extra(now, u, j): return strength / 2 * sum((weight[k] * (p - old[k]) ** 2).sum() for k, p in now.named_parameters())
    return extra


def protection(method, strength, kept, weight, core, seed, hp):
    """The extra loss that goes with one way of training, or none."""
    if method == "rehearsal": return rehearsal(kept, strength, 80_000 + seed, hp)
    if method in ("penalty", ADDED): return penalty(core, weight, strength)
    if method == "no protection": return None
    raise ValueError(f"unknown way of training: {method}")


@torch.no_grad()
def energy(core, rules, n, seed, device):
    core.eval()
    return float(learn.live(core, Valley(n, rules, seed, device), rng=dice(seed + 7, device))["r"].sum(1).mean())


def both(core, seed, c, device):
    """Energy, good choices after a rule change and outcomes foreseen, in the first world and the mirrored one, on the same new lives."""
    out = {}
    for name, rules in (("first", TRAIN), ("mirrored", MIRROR)):
        m = evaluate.measure(core, rules, c["lives"], seed, device)
        out[name] = dict(energy=m["score"], after_change=None if np.isnan(m["adapted"]) else m["adapted"], outcome=None if np.isnan(m["outcome"]["balanced"]) else m["outcome"]["balanced"])
    return out


def settings(c, updates): return {**learn.HYPER, "balance_meals": True, "updates": updates, "worlds": c["worlds"], "lr": c["lr"]}


def learn_mirrored(c, net, kept, weight, method, strength, seed, test_seed, out, tag, device, say):
    """One copy of one network, trained on in the mirrored world in one way. Skipped if its result is already saved."""
    f = out / f"{tag}.json"
    if f.exists(): return json.loads(f.read_text())
    core, hp, t = copy.deepcopy(net), settings(c, c["updates"]), time.time()
    extra = protection(method, strength, kept, weight, core, seed, hp)
    point = lambda k, u: dict(update=u, first=energy(k, TRAIN, c["curve_lives"], c["curve_seed"] + seed, device), mirrored=energy(k, MIRROR, c["curve_lives"], c["curve_seed"] + seed, device))
    result, curve = dict(method=method, strength=strength, seed=seed, test_seed=test_seed, before=both(core, test_seed, c, device)), [point(core, 0)]

    def watch(k, opt, r):
        u = r["update"]
        if u % c["curve_every"] == 0 or u == c["updates"]: curve.append(point(k, u))
        if u in (c["snapshot"], c["updates"]):
            learn.save(out / f"{tag}_u{u}.pt", k, dict(method=method, strength=strength, seed=seed, update=u))
            result["early" if u == c["snapshot"] else "end"] = both(k, test_seed, c, device)
        if u % 100 == 0: say(f"{tag}: update {u}, mirrored energy {r['score']:.1f}, first-world energy {curve[-1]['first']:.1f}")
        k.train()  # measuring leaves the network in evaluation mode, in which a GPU cannot learn

    _, hist = learn.train("standard", seed + 600, device, rules=MIRROR, hp=hp, keep=watch, core=core, extra=extra)
    result.update(curve=curve, training_energy=[h["score"] for h in hist], seconds=time.time() - t, device=str(device))
    f.write_text(json.dumps(result))
    say(f"{tag} done in {(time.time() - t) / 60:.1f} min: first world {result['before']['first']['energy']:.1f} -> {result['end']['first']['energy']:.1f}, mirrored {result['end']['mirrored']['energy']:.1f}")
    return result


def old_test(c, net, seed, test_seed, out, device, say):
    """H8 exactly as in stage 1b: 60 updates in the mirrored world with their own step-size schedule and no protection."""
    f = out / f"h8_{seed}.json"
    if f.exists(): return json.loads(f.read_text())
    before = evaluate.habits(net, TRAIN, c["lives"], test_seed, device)["score"]
    again = evaluate.habits(net, TRAIN, c["lives"], 900_000 + seed, device)["score"]
    core, _ = learn.train("standard", seed + 500, device, rules=MIRROR, hp=settings(c, c["snapshot"]), core=copy.deepcopy(net))
    learn.save(out / f"h8_{seed}.pt", core, dict(seed=seed, update=c["snapshot"]))
    result = dict(seed=seed, before=before, after=evaluate.habits(core, TRAIN, c["lives"], test_seed, device)["score"], stage1b_lives=dict(before=again, after=evaluate.habits(core, TRAIN, c["lives"], 900_000 + seed, device)["score"]))
    f.write_text(json.dumps(result))
    say(f"seed {seed}, H8 as before: kept {result['after'] / before:.0%} of first-world energy")
    return result


def shares(r, at="end"):
    """Both as shares of the first-world energy the network had before."""
    before = r["before"]["first"]["energy"]
    return dict(kept=r[at]["first"]["energy"] / before, mirrored=r[at]["mirrored"]["energy"] / before)


def choose(rows, method):
    """The rule for choosing a strength, fixed before practice: the one whose weaker share is largest."""
    return max((r for r in rows if r["method"] == method), key=lambda r: min(r["kept"], r["mirrored"]))


def stand_in(c, path, seed, device):
    """For a rehearsal away from the trained networks only."""
    torch.manual_seed(seed)
    return Core().to(device).eval()


def network(c, path, seed, device, rehearsal_run):
    if (ROOT / path).exists(): return learn.load(ROOT / path, device)[0]
    if rehearsal_run: return stand_in(c, path, seed, device)
    raise FileNotFoundError(path)


def check(c, out, device, say, rehearsal_run=False):
    seed = 11
    net = network(c, c["practice_network"], seed, device, rehearsal_run)
    kept = first_world_lives(net, c["store_lives"], 70_000 + seed, device)
    weight = importance(copy.deepcopy(net), kept, c["fisher_samples"], 90_000 + seed)
    runs = [("no protection", 0)] + [("rehearsal", s) for s in c["rehearsal_strengths"]] + [("penalty", s) for s in c["penalty_strengths"]]
    rows = []
    for method, s in runs:
        r = learn_mirrored(c, net, kept, weight, method, s, seed, c["practice_test_seed"], out, f"practice_{METHODS[method]}_{s}", device, say)
        rows.append(dict(method=method, strength=s, **shares(r)))
    mark = c["criteria"]
    result = dict(network=c["practice_network"], rows=rows, chosen={m: choose(rows, m)["strength"] for m in ("rehearsal", "penalty")},
                  pass_possible=any(r["method"] == "rehearsal" and r["kept"] >= mark["kept"] and r["mirrored"] >= mark["mirrored"] for r in rows))
    (out / "practice.json").write_text(json.dumps(result, indent=1))
    for r in rows: say(f"practice, {r['method']} {r['strength'] or ''}: kept {r['kept']:.0%} of first-world energy, mirrored world {r['mirrored']:.0%} of it")
    say(f"practice: a pass is {'possible' if result['pass_possible'] else 'NOT possible'}; chosen strengths {result['chosen']}")
    return result


def scored(c, out, device, say, rehearsal_run=False):
    if any(c[k] is None for k in STRENGTHS.values()): raise ValueError("the strengths are not fixed yet: run --check, write them into the config and publish the protocol first")
    strength = {"no protection": 0, **{m: c[k] for m, k in STRENGTHS.items()}}
    for seed in c["seeds"]:
        net, test_seed = network(c, c["network"].format(seed=seed), seed, device, rehearsal_run), c["test_seed"] + 10 * seed
        old_test(c, net, seed, test_seed, out, device, say)
        kept = first_world_lives(net, c["store_lives"], 70_000 + seed, device)
        weight = importance(copy.deepcopy(net), kept, c["fisher_samples"], 90_000 + seed)
        for method, tag in METHODS.items(): learn_mirrored(c, net, kept, weight, method, strength[method], seed, test_seed, out, f"{tag}_{seed}", device, say)


def report(c, out):
    g, seeds = c["criteria"], c["seeds"]
    R = {m: [json.loads((out / f"{t}_{s}.json").read_text()) for s in seeds] for m, t in METHODS.items()}
    old = [json.loads((out / f"h8_{s}.json").read_text()) for s in seeds]
    measures = {}
    for m, runs in R.items():
        d = {}
        for at in ("early", "end"):
            for k in ("kept", "mirrored"): d[f"{k}_{at}"] = interval(np.array([shares(r, at)[k] for r in runs]))
        for when in ("before", "end"):
            for world in ("first", "mirrored"):
                for k in ("energy", "after_change", "outcome"):
                    x = [r[when][world][k] for r in runs]
                    d[f"{when}_{world}_{k}"] = None if any(v is None for v in x) else interval(np.array(x))
        measures[m] = d
    gain = interval(np.array(measures["rehearsal"]["kept_end"]["seeds"]) - np.array(measures["no protection"]["kept_end"]["seeds"]))
    pct = lambda q: f"{q['mean']:.0%} [{q['low']:.0%}, {q['high']:.0%}]"
    R1 = measures["rehearsal"]
    rows = [dict(id="M1", what=f"rehearsal keeps at least {g['kept']:.0%} of its first-world energy", found=pct(R1["kept_end"]), result="pass" if R1["kept_end"]["mean"] >= g["kept"] else "fail"),
            dict(id="M2", what=f"rehearsal earns at least {g['mirrored']:.0%} of that energy in the mirrored world", found=pct(R1["mirrored_end"]), result="pass" if R1["mirrored_end"]["mean"] >= g["mirrored"] else "fail"),
            dict(id="M3", what="rehearsal keeps more than no protection (95% interval of the difference above zero)", found=pct(gain), result="pass" if gain["low"] > 0 else "fail")]
    h8 = interval(np.array([x["after"] / x["before"] for x in old]))
    again = interval(np.array([x["stage1b_lives"]["after"] / x["stage1b_lives"]["before"] for x in old]))
    D = dict(criteria=rows, passed=all(x["result"] == "pass" for x in rows), strengths={m: c[k] for m, k in STRENGTHS.items()},
             snapshot=c["snapshot"], h8=dict(fresh_lives=h8, stage1b_lives=again, result="pass" if h8["mean"] >= g["kept"] else "fail"), gain=gain, measures=measures, devices=sorted({r["device"] for runs in R.values() for r in runs}))
    (out / "summary.json").write_text(json.dumps(D, indent=1))
    return D


def show(D, say):
    for h in D["criteria"]: say(f"{h['id']}: {h['result'].upper()} {h['what']}: {h['found']}")
    for m, d in D["measures"].items(): say(f"{m}: first world kept {d['kept_end']['mean']:.0%}, mirrored world {d['mirrored_end']['mean']:.0%} (after {D['snapshot']} updates: {d['kept_early']['mean']:.0%} and {d['mirrored_early']['mean']:.0%})")
    say(f"H8 as before, reported: {D['h8']['result']}, kept {D['h8']['fresh_lives']['mean']:.0%} on new lives, {D['h8']['stage1b_lives']['mean']:.0%} on stage 1b's lives")
    say(f"all three criteria passed: {D['passed']}")


def main():
    a = argparse.ArgumentParser()
    for x in ("--check", "--report", "--rehearse"): a.add_argument(x, action="store_true")
    a.add_argument("--folder")  # where a rehearsal writes, instead of a new scratch folder
    a = a.parse_args()
    c = json.loads(CONFIG.read_text(encoding="utf-8"))
    out = ROOT / "results" / "mind_stage3c"
    if a.rehearse or a.folder:  # other seeds, so that nothing is learned about the scored lives
        out = pathlib.Path(a.folder or tempfile.mkdtemp())
        c.update(test_seed=990_000, practice_test_seed=980_000, curve_seed=970_000, lives=64, curve_lives=16, curve_every=2, updates=4, snapshot=2, worlds=32, store_lives=64, fisher_samples=8, rehearsal_strengths=[1], penalty_strengths=[400], rehearsal_strength=1, penalty_strength=400, added_penalty_strength=40)
    out.mkdir(parents=True, exist_ok=True)
    def say(x):
        line = f"{time.strftime('%H:%M:%S')} {x}"; print(line, flush=True)
        with open(out / "log.txt", "a", encoding="utf8") as f: f.write(line + "\n")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.report: return show(report(c, out), say)
    if device == "cuda" and not card_is_free(say): return say("the card is busy: nothing was started")
    say(f"stage 3c{' rehearsal' if a.rehearse else ' practice' if a.check else ''} on {torch.cuda.get_device_name() if device == 'cuda' else 'processor'}, torch {torch.__version__}; files {[(f, digest(f)) for f in FILES]}")
    if a.check: check(c, out, device, say); say("practice finished"); return
    if a.rehearse: check(c, out, device, say, rehearsal_run=True)
    scored(c, out, device, say, rehearsal_run=a.rehearse)
    show(report(c, out), say)
    say(f"rehearsal finished, in {out}" if a.rehearse else "stage 3c finished")


if __name__ == "__main__": main()
