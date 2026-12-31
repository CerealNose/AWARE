"""Stage 3e: how fast should the store forget? Visits are noisy and brief, one new place each, and a region's rule may change at any
time. Everything that forgets, learned or fixed, works on the same stored meals. This file makes the streams of visits and judges the
counting rule on them; nothing here changes an earlier stage."""
from dataclasses import replace

import torch

from . import learn
from .semantic import NO_SWAP, TRAITS, Claims, evidence, good, places, rule_of_thumb, rules
from .world import Places


def noisy(reliability, life):
    """A visit in which a berry does what its kind usually does only `reliability` of the time, and no change happens mid-visit."""
    return replace(NO_SWAP, reliable=reliability, life=life)


def stream(n, visits, period, rng):
    """`n` regions and `visits` visits to each. Every `period` visits the two trait values trade berries, counting from a different
    point in each region; a period of 0 means never."""
    rule = rules(n, rng)
    phase = torch.randint(0, period, (n,), generator=rng) if period else torch.zeros(n, dtype=torch.long)
    codes = torch.randint(0, 8, (n, visits), generator=rng)
    return dict(trait=rule["trait"], first=rule["first"], phase=phase, period=period, traits=(codes[..., None] >> torch.arange(TRAITS)) & 1)


def rule_at(s, visit):
    """Each region's rule at this visit."""
    if not s["period"]: return dict(trait=s["trait"], first=s["first"])
    flipped = torch.div(visit + s["phase"], s["period"], rounding_mode="floor") % 2 == 1
    return dict(trait=s["trait"], first=torch.where(flipped, 5 - s["first"], s["first"]))


def visited(s):
    """Every visit of a stream as one flat batch of places, visit by visit."""
    n, V = s["traits"].shape[:2]
    region = torch.arange(n).repeat(V)
    traits = s["traits"].transpose(0, 1).reshape(n * V, TRAITS)
    born = torch.cat([good(rule_at(s, v), torch.arange(n), s["traits"][:, v]) for v in range(V)])
    return dict(region=region, traits=traits, good=born, place=torch.arange(n * V), visit=torch.arange(V).repeat_interleave(n))


def first_meals(ate, meals):
    """Which kind was eaten at each step, keeping only the first `meals` meals of each life."""
    return ate * ((ate > 0).cumsum(1) <= meals)


def lived_store(core, s, meals, world_rules, seed, device):
    """Every visit of a stream, lived blank by `core`. Returns the store of the first `meals` meals of each visit, and how many
    visits had fewer."""
    where = visited(s)
    w = Places(len(where["region"]), world_rules, seed, device)
    w.born = where["good"].to(device)
    lived = learn.live(core, w, rng=torch.Generator(device=device).manual_seed(seed + 7))
    ate = lived["ate"].cpu()
    store = Claims()
    store.add(where, dict(ate=first_meals(ate, meals), r=lived["r"].cpu()))
    return store, int(((ate > 0).sum(1) < meals).sum())


def new_places(s, per, rng):
    """`per` never-visited places in every region, each trait combination equally often."""
    p = places(dict(trait=s["trait"], first=s["first"]), per, rng, balanced=True)
    return p["region"], p["traits"]


def counting_right(store, s, at, half_life, region, traits):
    """How often the counting rule is right at new places, knowing the visits before visit `at`. Where the counts do not say, half."""
    n = len(s["trait"])
    said = rule_of_thumb(evidence(store.before(at).counts(n, half_life), region, traits))
    born = good(rule_at(s, at), region, traits)
    return float(torch.where(said == 0, .5, (said == born).float()).mean())


def one_rate_verdict(acc, within):
    """`acc` is {half-life: {condition: accuracy}}. Finds the single half-life whose worst shortfall from a condition's own best
    half-life is smallest. One rate is enough if that shortfall is at most `within`."""
    conditions = list(next(iter(acc.values())))
    best = {c: max(a[c] for a in acc.values()) for c in conditions}
    short = {h: max(best[c] - a[c] for c in conditions) for h, a in acc.items()}
    h = min(short, key=short.get)
    return dict(half_life=h, shortfall=short[h], enough=short[h] <= within, best=best, best_at={c: max(acc, key=lambda k: acc[k][c]) for c in conditions}, shortfalls=short)
