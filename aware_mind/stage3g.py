"""Stage 3g: the fact reader retrained where some places break their region's rule. The method is stage 3b's: only the reader
learns and the core stays frozen. Two things differ: one in `odd_one_in` of the places it learns from keeps its own berry
whatever its region's rule says, and the facts it reads fade with the half-life that the lifelong study uses.

    python -m aware_mind.stage3g              train and check the first network's reader (or show its saved check)
    python -m aware_mind.stage3g --rest       the other networks, only if the first one met the mark
    python -m aware_mind.stage3g --rehearse   a tiny pass through both in a scratch folder, to find crashes before the real one
"""
import argparse
import json
import pathlib
import tempfile
import time

import torch

from . import learn
from .semantic import NO_SWAP, ClaimReader, Claims, evidence, load_reader, places, rule_of_thumb, rules, save_reader
from .stage3 import card_is_free, digest
from .stage3b import figures, visit
from .together import odd_places
from .world import Places

ROOT = pathlib.Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "mind_stage3g.json"
FILES = ("configs/mind_stage3g.json", *(f"aware_mind/{f}.py" for f in ("world", "core", "learn", "semantic", "stage3", "stage3b", "together", "stage3g")))


def lesson(n, c, made):
    """New regions to learn from: the visited places, one in `odd_one_in` of them odd, and further places that follow the rule.
    The same generator seed gives the same regions and places with and without odd ones."""
    rule = rules(n, made)
    old, new = places(rule, c["visited"], made), places(rule, c["new"], made, balanced=True)
    old["odd"] = torch.zeros(n * c["visited"], dtype=torch.bool)
    if c["odd_one_in"]:
        odd, kept = odd_places(rule, [old], c["odd_one_in"], made)
        old["odd"] = odd.flatten()
        old["good"] = torch.where(old["odd"], kept.flatten(), old["good"])
    return rule, old, new


def train_reader(core, reader, seed, c, device="cpu", updates=900, worlds=256, hp=None, log=None):
    """As stage3b.train_reader, with the lesson above. Only the reader learns."""
    hp = {**learn.HYPER, "balance_meals": True, **(hp or {})}
    torch.manual_seed(seed)
    core.requires_grad_(False).train()  # a GPU passes gradients back through a GRU only in training mode; nothing in the core is updated
    n = max(1, worlds // c["visited"])
    made = torch.Generator().manual_seed(160_000 + seed)
    rng = torch.Generator(device=device).manual_seed(150_000 + seed)
    first, second = Places(n * c["visited"], NO_SWAP, 130_000 + seed, device), Places(n * c["new"], NO_SWAP, 140_000 + seed, device)
    opt, hist, t0 = torch.optim.Adam(reader.parameters(), lr=hp["lr"], eps=1e-5), [], time.time()
    for u in range(updates):
        for g in opt.param_groups: g["lr"] = hp["lr"] * (1 - .9 * u / updates)
        _, old, new = lesson(n, c, made)
        first.born, second.born = old["good"].to(device), new["good"].to(device)
        store = Claims(); store.add(old, learn.live(core, first, rng=rng))
        x = evidence(store.counts(n, c["half_life"]), new["region"], new["traits"]).to(device)
        with torch.no_grad(): h = reader(x)
        B = learn.live(core, second, rng=rng, h=h)
        T = B["r"].shape[1]
        adv, last = torch.zeros_like(B["r"]), 0.
        for t in reversed(range(T)):
            nv = B["val"][:, t + 1] if t + 1 < T else 0.
            last = B["r"][:, t] + hp["gamma"] * nv - B["val"][:, t] + hp["gamma"] * hp["lam"] * last
            adv[:, t] = last
        B["ret"] = adv + B["val"]
        B["adv"] = (adv - adv.mean()) / (adv.std() + 1e-8)
        for _ in range(hp["epochs"]):
            for i in torch.randperm(len(x), generator=rng, device=device).chunk(hp["parts"]):
                total, _ = learn.losses(core, {k: v[i] for k, v in B.items()}, (1., 1.), hp, h=reader(x[i]))
                opt.zero_grad(); total.backward()
                torch.nn.utils.clip_grad_norm_(reader.parameters(), hp["max_grad"])
                opt.step()
        m = figures(B, c["early_steps"])
        rec = dict(update=u + 1, first_meal_right=m["first_meal_right"], early=m["early"], energy=m["energy"], seconds=round(time.time() - t0, 1))
        hist.append(rec)
        if log: log(rec)
    core.eval()
    return reader.eval(), hist


@torch.no_grad()
def check(core, reader, seed, c, device):
    """Regions never used in training: the first meal at places never visited, from facts gathered with and without odd places."""
    base, out = c["check_seed"] + 10 * seed, {}
    for name, every in (("odd", c["odd_one_in"]), ("no_odd", 0)):
        _, old, new = lesson(c["regions"], {**c, "odd_one_in": every}, torch.Generator().manual_seed(base))
        claims = Claims(); claims.add(old, visit(core, old["good"], base + 1, device))
        for half_life in (c["half_life"], c["report_half_life"]):
            x = evidence(claims.counts(c["regions"], half_life), new["region"], new["traits"]).to(device)
            m = figures(visit(core, new["good"], base + 3, device, h=reader(x)), c["early_steps"])
            said = rule_of_thumb(x).cpu()
            out[f"{name}_hl{half_life}"] = dict(first_meal_right=m["first_meal_right"], early=m["early"], energy=m["energy"], counting_rule=float(torch.where(said == 0, .5, (said == new["good"]).float()).mean()))
    return out


def met(result, c):
    """The mark set before training: at the study's half-life, with and without odd places."""
    return all(result["retrained"][f"{name}_hl{c['half_life']}"]["first_meal_right"] >= c["criteria"]["first_meal_right"] for name in ("odd", "no_odd"))


def one(c, out, dev, say, seed):
    """Train one reader and check it beside the earlier one. A saved check is returned as it is."""
    f = out / f"check_{seed}.json"
    if f.exists(): return json.loads(f.read_text())
    t = time.time()
    core, _ = learn.load(ROOT / c["network"].format(seed=seed), dev)
    before = {k: v.clone() for k, v in core.state_dict().items()}
    torch.manual_seed(seed)
    reader = ClaimReader(state=core.size).to(dev)
    reader, hist = train_reader(core, reader, seed, c, dev, c["updates"], c["worlds"], log=lambda r: r["update"] % 25 == 0 and say(f"seed {seed}: update {r['update']}, first meal right {r['first_meal_right']:.0%}, energy {r['energy']:.1f}"))
    if any(not torch.equal(v, before[k]) for k, v in core.state_dict().items()): raise RuntimeError("the frozen core changed")
    save_reader(out / f"reader_{seed}.pt", reader, dict(seed=seed, updates=c["updates"], odd_one_in=c["odd_one_in"], half_life=c["half_life"]))
    earlier, _ = load_reader(ROOT / c["earlier_reader"].format(seed=seed), dev)
    result = dict(seed=seed, device=str(dev), minutes=round((time.time() - t) / 60, 1), retrained=check(core, reader, seed, c, dev), earlier=check(core, earlier, seed, c, dev), history=hist)
    f.write_text(json.dumps(result))
    return result


def show(result, c, say):
    for name in ("odd", "no_odd"):
        for half_life in (c["half_life"], c["report_half_life"]):
            a, b = result["retrained"][f"{name}_hl{half_life}"], result["earlier"][f"{name}_hl{half_life}"]
            say(f"seed {result['seed']}, {'with' if name == 'odd' else 'without'} odd places, half-life {half_life}: first meal right {a['first_meal_right']:.1%} retrained, {b['first_meal_right']:.1%} earlier reader, {a['counting_rule']:.1%} counting rule")
    say(f"seed {result['seed']}: mark of {c['criteria']['first_meal_right']:.0%} at half-life {c['half_life']}, with and without odd places: {'MET' if met(result, c) else 'NOT MET'}")


def main():
    a = argparse.ArgumentParser()
    for x in ("--rest", "--rehearse"): a.add_argument(x, action="store_true")
    a = a.parse_args()
    c = json.loads(CONFIG.read_text(encoding="utf-8"))
    out = ROOT / "results" / "mind_stage3g"
    if a.rehearse:  # other seeds for the check, so that nothing is learned about the one that counts
        out = pathlib.Path(tempfile.mkdtemp())
        c.update(check_seed=990_000, regions=4, updates=2, worlds=32, seeds=c["seeds"][:2])
    out.mkdir(parents=True, exist_ok=True)
    def say(x):
        line = f"{time.strftime('%H:%M:%S')} {x}"; print(line, flush=True)
        with open(out / "log.txt", "a", encoding="utf8") as f: f.write(line + "\n")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if a.rest:
        first = out / f"check_{c['first_seed']}.json"
        if not first.exists() or not met(json.loads(first.read_text()), c): return say("the first reader has not met the mark: nothing was started")
    if dev == "cuda" and not card_is_free(say): return say("the card is busy: nothing was started")
    say(f"stage 3g{' rehearsal' if a.rehearse else ''} on {torch.cuda.get_device_name() if dev == 'cuda' else 'processor'}, torch {torch.__version__}; files {[(f, digest(f)) for f in FILES]}")
    seeds = c["seeds"] if a.rehearse else [s for s in c["seeds"] if s != c["first_seed"]] if a.rest else [c["first_seed"]]
    for seed in seeds: show(one(c, out, dev, say, seed), c, say)
    say("rehearsal finished" if a.rehearse else "stage 3g finished")


if __name__ == "__main__": main()
