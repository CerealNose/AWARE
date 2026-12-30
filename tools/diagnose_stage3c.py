"""Exploratory, written after stage 3c was scored: why did rehearsal's networks gather less energy in the first world while
choosing and predicting about as well as before? Nothing is trained and nothing here changes the stage 3c result.

Questions fixed before looking:
  H1  Fewer meals, or worse choices?        energy = meals x (1.5 x share good - 0.5), which is an identity
  H2  Less decisive?                        are the action chances flatter, and does sharpening them give the energy back?
  H3  Taking the first world for mirrored?  after a move, which view shift does the network's own next-view prediction expect?

    python tools/diagnose_stage3c.py [--runs FOLDER] [--out FOLDER] [--lives N]

FOLDER for --runs holds mind_stage1b/B_<seed>.pt and mind_stage3c/rehearsal_<seed>_u{60,600}.pt.
The lives are new (seed 1,800,000 + 10 x network seed) and must not be used to score a later stage.

With --follow-up, two checks added after seeing the answers to H1 to H3 (first world, rehearsal 600):
  F1  Is the mistake spread evenly, or do some lives stay wrong?  lives grouped by the world their predictions expect
  F2  Does it go wrong only on its own paths?  the original network acts for the first 40 steps while rehearsal 600 reads
      along, then rehearsal 600 takes over
"""
import argparse
import json
import pathlib
import sys
import time

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aware_mind import baselines, learn  # noqa: E402
from aware_mind.world import MIRROR, TRAIN, Valley  # noqa: E402

SEEDS = (11, 12, 13, 14, 15)
LIVES_SEED = 1_800_000
SLICE = 20  # steps in one slice of a life
AGES = ((0, 1), (1, 3), (3, 10), (10, 50), (50, 200))  # steps of a life, for the question of which world it expects
WORLDS = {"first": TRAIN, "mirrored": MIRROR}


@torch.no_grad()
def lived(core, rules, n, seed, temperature=1.0, lead=None, until=0):
    """One life each, as the scoring lives it (at temperature 1), keeping what the questions need. Temperature 0 takes the likeliest action.
    With `lead`, that network chooses the first `until` actions and `core` only reads along."""
    w = Valley(n, rules, seed)
    pick = torch.Generator().manual_seed(seed + 7)
    obs, h, prev = w.reset(), core.start(n), torch.full((n,), 4)
    dist = w.patch.abs().sum(1)
    led = lead.start(n) if lead is not None else None
    K = {k: [] for k in ("r", "ate", "good", "entropy", "move", "bump", "stay", "reverse", "seen", "closer", "told", "mirrored")}
    for t in range(rules.life):
        y, h = core(obs[:, None], h)
        y = y[:, 0]
        logit = core.act(y)
        logp = logit.log_softmax(-1)
        a = logit.argmax(-1) if temperature == 0 else torch.multinomial((logit / temperature).softmax(-1), 1, generator=pick)[:, 0]
        if t < until:
            z, led = lead(obs[:, None], led)
            a = torch.multinomial(lead.act(z[:, 0]).softmax(-1), 1, generator=pick)[:, 0]
        view, pos, good = w.view(), w.pos.clone(), w.good.clone()
        obs, r, ate, _ = w.step(a)
        move = a < 4
        # nearest berry of the good kind in view: did this step bring the agent closer to it?
        d0, i = torch.where(view == good[:, None], dist, 99).min(1)
        seen = d0 < 99
        closer = seen & ((pos + w.patch[i] - w.pos).abs().sum(1) < d0)
        # which shift of the view does the network's own prediction expect for this move?
        guess = core.foresee(y, a)[0].argmax(-1)
        plain, flipped = baselines.shifted(view, a), baselines.shifted(view, torch.where(move, a ^ 1, a))
        differ = move[:, None] & (plain >= 0) & (flipped >= 0) & (plain != flipped)
        as_plain, as_flipped = ((guess == plain) & differ).sum(1), ((guess == flipped) & differ).sum(1)
        for k, v in zip(K, (r, ate, good, -(logp.exp() * logp).sum(-1), move, move & (w.pos == pos).all(-1), a == 4, move & (prev < 4) & (a == (prev ^ 1)),
                            seen, closer, as_plain != as_flipped, as_flipped > as_plain)):
            K[k].append(v)
        prev = a
    return {k: torch.stack(v, 1) for k, v in K.items()}


def summarise(L):
    meal, right = L["ate"] > 0, L["ate"] == L["good"]
    share = lambda a, b: float(a.sum() / b.sum().clamp_min(1))
    out = dict(energy=float(L["r"].sum(1).mean()), meals=float(meal.sum(1).float().mean()), right=share(meal & right, meal),
               entropy=float(L["entropy"].mean()), bumps=share(L["bump"], L["move"]), stays=float(L["stay"].float().mean()),
               reverses=share(L["reverse"], L["move"]), good_in_view=float(L["seen"].float().mean()), steps_closer=share(L["closer"], L["seen"]))
    cut = lambda x: x.float().unflatten(1, (-1, SLICE))
    out["energy_by_slice"] = cut(L["r"]).sum(2).mean(0).tolist()
    out["meals_by_slice"] = cut(meal).sum(2).mean(0).tolist()
    out["right_by_slice"] = (cut(meal & right).sum((0, 2)) / cut(meal).sum((0, 2)).clamp_min(1)).tolist()
    out["bumps_by_slice"] = (cut(L["bump"]).sum((0, 2)) / cut(L["move"]).sum((0, 2)).clamp_min(1)).tolist()
    out["expects_mirrored_by_age"] = [share(L["mirrored"][:, a:b], L["told"][:, a:b]) for a, b in AGES]
    out["moves_telling_by_age"] = [float(L["told"][:, a:b].float().mean()) for a, b in AGES]
    return out


@torch.no_grad()
def same_states(old, new, n, seed):
    """Both networks read the very same lives, the old network's own in the first world, so only their reactions differ."""
    L = learn.live(old, Valley(n, TRAIN, seed), rng=torch.Generator().manual_seed(seed + 7))
    p = {k: c.act(c(L["obs"], c.start(n))[0]).log_softmax(-1) for k, c in (("old", old), ("new", new))}
    a, b = p["old"].argmax(-1), p["new"].argmax(-1)
    differ = a != b
    return dict(divergence=float((p["old"].exp() * (p["old"] - p["new"])).sum(-1).mean()),
                entropy_old=float(-(p["old"].exp() * p["old"]).sum(-1).mean()), entropy_new=float(-(p["new"].exp() * p["new"]).sum(-1).mean()),
                likeliest_differs=float(differ.float().mean()),
                of_those_the_mirror_move=float(((b == (a ^ 1)) & (a < 4) & differ).sum() / differ.sum().clamp_min(1)))


def by_expected_world(L):
    """Lives grouped by which world the network's predictions expect on its telling moves after step 40."""
    told, mirrored = L["told"][:, 40:].sum(1).float(), L["mirrored"][:, 40:].logical_and(L["told"][:, 40:]).sum(1).float()
    share, some = mirrored / told.clamp_min(1), told >= 5
    out = {}
    for name, m in (("expects first", share < .2), ("mixed", (share >= .2) & (share <= .8)), ("expects mirrored", share > .8)):
        m = m & some
        out[name] = dict(lives=float(m.float().mean()), energy=float(L["r"].sum(1)[m].mean()) if m.any() else None,
                         bumps=float(L["bump"][m].sum() / L["move"][m].sum().clamp_min(1)) if m.any() else None)
    return out


def follow_up(runs, out, n):
    D = {}
    for seed in SEEDS:
        before = learn.load(runs / "mind_stage1b" / f"B_{seed}.pt")[0]
        after = learn.load(runs / "mind_stage3c" / f"rehearsal_{seed}_u600.pt")[0]
        s = LIVES_SEED + 10 * seed
        own = {w: lived(after, rules, n, s) for w, rules in WORLDS.items()}
        groups = {w: by_expected_world(L) for w, L in own.items()}
        D[str(seed)] = dict(groups=groups, before=summarise(lived(before, TRAIN, n, s)), own=summarise(own["first"]),
                            handed_over=summarise(lived(after, TRAIN, n, s, lead=before, until=40)))
        (out / "follow_up.json").write_text(json.dumps(D))
    for w in WORLDS:
        print(f"{w} world, rehearsal 600: lives grouped by the world its predictions expect after step 40")
        for seed in SEEDS:
            print(f"  seed {seed}: " + "; ".join(f"{k}: {g['lives']:.0%} of lives, energy {g['energy'] or 0:.1f}, bumps {g['bumps'] or 0:.0%}" for k, g in D[str(seed)]["groups"][w].items()))
    mean = lambda f: sum(f(D[str(s)]) for s in SEEDS) / len(SEEDS)
    print("\nhand-over at step 40, mean of five networks (energy and share of moves into a wall, by slice of life)")
    for i in (1, 2, 3, 4, 9):
        print(f"  steps {i * SLICE + 1}-{(i + 1) * SLICE}: " + "; ".join(f"{k} {mean(lambda d: d[k]['energy_by_slice'][i]):.2f} energy, {mean(lambda d: d[k]['bumps_by_slice'][i]):.1%} bumps" for k in ("before", "own", "handed_over")))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--runs", default=str(ROOT / "results"))
    a.add_argument("--out", default=str(ROOT / "results" / "mind_stage3c_diagnosis"))
    a.add_argument("--lives", type=int, default=1024)
    a.add_argument("--follow-up", action="store_true")
    a = a.parse_args()
    runs, out = pathlib.Path(a.runs), pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.follow_up: return follow_up(runs, out, a.lives)
    D, t = {}, time.time()
    for seed in SEEDS:
        nets = {"before": learn.load(runs / "mind_stage1b" / f"B_{seed}.pt")[0],
                **{f"rehearsal {u}": learn.load(runs / "mind_stage3c" / f"rehearsal_{seed}_u{u}.pt")[0] for u in (60, 600)}}
        s = LIVES_SEED + 10 * seed
        d = {name: {w: summarise(lived(c, rules, a.lives, s)) for w, rules in WORLDS.items()} for name, c in nets.items()}
        d["sharpened"] = {name: {str(k): summarise(lived(nets[name], TRAIN, a.lives, s, k))["energy"] for k in (0.5, 0)} for name in ("before", "rehearsal 600")}
        d["same_states"] = same_states(nets["before"], nets["rehearsal 600"], min(a.lives, 512), s)
        D[str(seed)] = d
        (out / "diagnosis.json").write_text(json.dumps(D))
        print(f"seed {seed} done after {time.time() - t:.0f} s", flush=True)

    mean = lambda f: sum(f(D[str(s)]) for s in SEEDS) / len(SEEDS)
    for world in WORLDS:
        print(f"\n{world} world, mean of five networks          " + "".join(f"{n:>16}" for n in ("before", "rehearsal 60", "rehearsal 600")))
        for k in ("energy", "meals", "right", "entropy", "bumps", "stays", "reverses", "good_in_view", "steps_closer"):
            print(f"  {k:<40}" + "".join(f"{mean(lambda d: d[n][world][k]):16.3f}" for n in ("before", "rehearsal 60", "rehearsal 600")))
        for k, label in (("expects_mirrored_by_age", "expects mirrored, steps"), ("energy_by_slice", "energy, steps"), ("right_by_slice", "share good, steps")):
            names = [f"{x + 1}-{y}" for x, y in AGES] if k == "expects_mirrored_by_age" else [f"{i * SLICE + 1}-{(i + 1) * SLICE}" for i in range(10)]
            for i, nm in enumerate(names):
                print(f"  {label + ' ' + nm:<40}" + "".join(f"{mean(lambda d: d[n][world][k][i]):16.3f}" for n in ("before", "rehearsal 60", "rehearsal 600")))
    print("\nfirst world, energy lost by rehearsal 600, split exactly into its two parts")
    for s in SEEDS:
        x, y = D[str(s)]["before"]["first"], D[str(s)]["rehearsal 600"]["first"]
        fewer, worse = (x["meals"] - y["meals"]) * (1.5 * x["right"] - .5), y["meals"] * 1.5 * (x["right"] - y["right"])
        print(f"  seed {s}: {x['energy']:.1f} -> {y['energy']:.1f} = lost {x['energy'] - y['energy']:.1f}: fewer meals {fewer:.1f}, worse choices {worse:.1f}"
              f" | meals {x['meals']:.1f} -> {y['meals']:.1f}, share good {x['right']:.3f} -> {y['right']:.3f}")
    print("\nfirst world, energy when the action chances are sharpened (temperature 1, 0.5, likeliest only)")
    for n in ("before", "rehearsal 600"):
        print(f"  {n:<14}" + "".join(f"{v:8.1f}" for v in (mean(lambda d: d[n]["first"]["energy"]), mean(lambda d: d["sharpened"][n]["0.5"]), mean(lambda d: d["sharpened"][n]["0"]))))
    print("\nsame states, before against rehearsal 600")
    for s in SEEDS: print(f"  seed {s}: " + ", ".join(f"{k} {v:.3f}" for k, v in D[str(s)]["same_states"].items()))


if __name__ == "__main__": main()
