"""Stage 3f: can forgetting be learned when changes come at unpredictable times? Visits are noisy and brief, one new place each, as in
3e, but here a region's two trait values may trade berries before any visit, with a fixed chance, so there is no timetable to learn.
This file makes those streams, judges the counting rule on them, and gives the exact observer that marks what a rule could reach.
Nothing here changes an earlier stage."""
import math

import torch

from . import learn
from .forget import first_meals
from .semantic import TRAITS, Claims, evidence, good, rule_of_thumb, rules
from .world import Places

STATES = tuple((k, f) for k in range(TRAITS) for f in (2, 3))  # the six rules a region can have: which trait, and the berry at its value 0


def stream(n, visits, rate, rng):
    """`n` regions and `visits` visits to each. Before every visit but the first, a region's trait values trade berries with chance
    `rate`. One more change is drawn than there are visits, so that the visit after the last can be asked about."""
    rule = rules(n, rng)
    change = torch.rand(n, visits + 1, generator=rng) < rate
    change[:, 0] = False
    codes = torch.randint(0, 8, (n, visits), generator=rng)
    return dict(trait=rule["trait"], first=rule["first"], change=change, traits=(codes[..., None] >> torch.arange(TRAITS)) & 1)


def rule_at(s, visit):
    """Each region's rule at this visit."""
    flipped = s["change"][:, :visit + 1].sum(1) % 2 == 1
    return dict(trait=s["trait"], first=torch.where(flipped, 5 - s["first"], s["first"]))


def visited(s):
    """Every visit of a stream as one flat batch of places, visit by visit."""
    n, V = s["traits"].shape[:2]
    region = torch.arange(n).repeat(V)
    traits = s["traits"].transpose(0, 1).reshape(n * V, TRAITS)
    born = torch.cat([good(rule_at(s, v), torch.arange(n), s["traits"][:, v]) for v in range(V)])
    return dict(region=region, traits=traits, good=born, place=torch.arange(n * V), visit=torch.arange(V).repeat_interleave(n))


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


def right_by_region(said, s, at, region, traits):
    """The share of right choices at new places in each region, given the berry said for each place (0 where unsure: half)."""
    born = good(rule_at(s, at), region, traits)
    return torch.where(said == 0, .5, (said == born).double()).reshape(len(s["trait"]), -1).mean(1)


def counting_says(store, regions, half_life, region, traits):
    """The counting rule's berry for each new place."""
    return rule_of_thumb(evidence(store.counts(regions, half_life), region, traits))


def since_change(store, s, at):
    """Only the meals eaten since each region last changed: what a reference told the change times would count."""
    last = torch.where(s["change"][:, :at + 1], torch.arange(at + 1), 0).amax(1)
    r = store.rows
    keep = (r["visit"] < at) & (r["visit"] >= last[r["region"]])
    return Claims({k: v[keep] for k, v in r.items()})


def likelihoods(store, regions, visits, reliability):
    """(regions, visits, rules): the log chance of each visit's stored meals under each of the six rules."""
    r = store.rows
    traits = torch.stack([r[f"t{i}"] for i in range(TRAITS)], 1)
    fed, at = r["outcome"] > 0, r["region"] * visits + r["visit"]
    usual, unusual = (torch.tensor(math.log(p), dtype=torch.float64) for p in (reliability, 1 - reliability))
    out = torch.zeros(regions * visits, len(STATES), dtype=torch.float64)
    for j, (k, f) in enumerate(STATES):
        best = torch.where(traits[:, k] == 0, f, 5 - f)
        out[:, j].index_add_(0, at, torch.where((r["berry"] == best) == fed, usual, unusual))
    return out.reshape(regions, visits, len(STATES))


def beliefs(like, rate, swaps=False):
    """(regions, visits + 1, rules): what an exact observer holds before each visit, knowing the chance of a change but not when.
    With `swaps` it also knows that a change trades the berries. Without, it takes a change to mean that any rule may now hold,
    which is what a rule that can only forget does."""
    n, visits, size = like.shape
    other = torch.tensor([STATES.index((k, 5 - f)) for k, f in STATES])
    p = torch.full((n, size), 1 / size, dtype=torch.float64)
    out = [p]
    for v in range(visits):
        p = p * like[:, v].exp()
        p = p / p.sum(1, keepdim=True)
        p = (1 - rate) * p + rate * (p[:, other] if swaps else 1 / size)
        out.append(p)
    return torch.stack(out, 1)


def observer_says(belief, region, traits):
    """The berry the observer holds more likely at each new place (`belief` is (regions, rules)), 0 where the two are level."""
    two = torch.stack([torch.where(traits[:, k] == 0, f, 5 - f) == 2 for k, f in STATES], 1)
    p = (belief[region] * two).sum(1)
    return torch.where(p > .5 + 1e-9, 2, torch.where(p < .5 - 1e-9, 3, 0))
