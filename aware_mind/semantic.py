"""Stage 3b: facts about traits, learned at some places and used at places never visited.

Places are grouped in regions, and every place shows three traits. In each region one of the traits decides which berry is good; the
others mean nothing. The store is told each place's region and traits, and counts, for every trait value, how often each berry fed or
harmed. A small reader turns those counts, for a new place's own traits, into the state a life starts from. The program counts the
evidence; the reader learns which trait to trust. The core is not changed, and neither part is ever told the region's rule."""
from dataclasses import replace

import torch
from torch import nn

from .world import TRAIN

TRAITS = 3
NO_SWAP = replace(TRAIN, changes=((1000, 1001),))  # the good berry stays the same for the whole visit
FIELDS = ("region", "place", "visit", "t0", "t1", "t2", "berry", "outcome")


def rules(n, rng):
    """Each region's hidden rule: which trait decides, and the good berry (2 or 3) where that trait is 0. Value 1 has the other."""
    return dict(trait=torch.randint(0, TRAITS, (n,), generator=rng), first=torch.randint(2, 4, (n,), generator=rng))


def swapped(rule):
    """The same regions after the rule changes: the two trait values trade berries."""
    return dict(trait=rule["trait"], first=5 - rule["first"])


def good(rule, region, traits):
    """The good berry at each place."""
    value = traits[torch.arange(len(region)), rule["trait"][region]]
    return torch.where(value == 0, rule["first"][region], 5 - rule["first"][region])


def places(rule, per, rng, balanced=False):
    """`per` places in every region, region by region. Balanced: each of the 8 trait combinations equally often, so that a choice
    made on a trait that does not decide is right at exactly half the places of a region."""
    n = len(rule["trait"])
    if balanced:
        if per % 8: raise ValueError("a balanced set needs a multiple of 8 places")
        codes = torch.arange(8).repeat(per // 8)
        codes = torch.stack([codes[torch.randperm(per, generator=rng)] for _ in range(n)])
    else: codes = torch.randint(0, 8, (n, per), generator=rng)
    traits = (codes.flatten()[:, None] >> torch.arange(TRAITS)) & 1
    region = torch.arange(n).repeat_interleave(per)
    return dict(region=region, traits=traits, good=good(rule, region, traits), place=torch.arange(n * per), visit=torch.arange(per).repeat(n))


class Claims:
    """One row per meal eaten: region, place, visit number within the region, the place's traits, berry kind (2 or 3) and the energy
    it gave. Rows are only ever added, so every claim can be traced to the meals behind it."""

    def __init__(s, rows=None):
        s.rows = rows or {k: torch.zeros(0, dtype=torch.float32 if k == "outcome" else torch.long) for k in FIELDS}

    def __len__(s): return len(s.rows["region"])

    def add(s, where, lived):
        """Remember every meal of one visit to each place in `where` (what `places` returns); `lived` is what learn.live returns."""
        ate = lived["ate"].cpu()
        world, step = (ate > 0).nonzero(as_tuple=True)
        new = dict(region=where["region"][world], place=where["place"][world], visit=where["visit"][world], berry=ate[world, step], outcome=lived["r"].cpu()[world, step].float(), **{f"t{i}": where["traits"][world, i] for i in range(TRAITS)})
        s.rows = {k: torch.cat([s.rows[k], new[k]]) for k in FIELDS}

    def before(s, visit):
        """The store as it stood before this visit number."""
        keep = s.rows["visit"] < visit
        return Claims({k: v[keep] for k, v in s.rows.items()})

    def counts(s, regions, half_life=None):
        """Weighted meals as (regions, trait, value, 4): berry A fed, A harmed, B fed, B harmed. With a half-life, a meal counts
        half as much for every `half_life` visits made to its region since."""
        size = regions * TRAITS * 2 * 4
        if not len(s): return torch.zeros(regions, TRAITS, 2, 4)
        r = s.rows
        weight = torch.ones(len(s))
        if half_life:
            latest = torch.zeros(regions, dtype=torch.long).scatter_reduce(0, r["region"], r["visit"], "amax", include_self=False)
            weight = .5 ** ((latest[r["region"]] - r["visit"]).float() / half_life)
        kind = (r["berry"] == 3).long() * 2 + (r["outcome"] < 0).long()
        at = torch.cat([(r["region"] * TRAITS + i) * 8 + r[f"t{i}"] * 4 + kind for i in range(TRAITS)])
        return torch.bincount(at, weights=weight.repeat(TRAITS), minlength=size).float().reshape(regions, TRAITS, 2, 4)

    def shuffled(s, seed):
        """A control: the same meals, with each place's meals filed under the traits of another place of its region."""
        rng = torch.Generator().manual_seed(seed)
        out = {k: v.clone() for k, v in s.rows.items()}
        for region in s.rows["region"].unique():
            here = s.rows["region"] == region
            names = s.rows["place"][here].unique()
            if len(names) < 2: continue
            order = names[torch.randperm(len(names), generator=rng)]
            for a, b in zip(order, order.roll(-1)):  # one cycle through the places, so none keeps its own
                mine, theirs = here & (s.rows["place"] == a), (here & (s.rows["place"] == b)).nonzero()[0, 0]
                for i in range(TRAITS): out[f"t{i}"][mine] = s.rows[f"t{i}"][theirs]
        return Claims(out)

    def save(s, path): torch.save(dict(format=1, **s.rows), path)

    @classmethod
    def load(cls, path):
        d = torch.load(path, map_location="cpu", weights_only=True)
        if d.pop("format") != 1: raise ValueError("unknown claims format")
        return cls({k: d[k] for k in FIELDS})


def evidence(counts, region, traits):
    """What the reader is shown for each place, as (places, trait, 8): for the value this place has and then for the other value,
    how one-sided each berry's meals were and how many there were."""
    both = counts[region]  # (places, trait, value, 4)
    here = both.gather(2, traits[:, :, None, None].expand(-1, -1, 1, 4))[:, :, 0]
    other = both.gather(2, (1 - traits)[:, :, None, None].expand(-1, -1, 1, 4))[:, :, 0]
    def side(c):
        fed, harmed = c[..., 0::2], c[..., 1::2]
        return torch.cat([(fed - harmed) / (fed + harmed + 1), torch.log1p(fed + harmed) / 5], -1)
    return torch.cat([side(here), side(other)], -1)


def rule_of_thumb(x):
    """A reference with no agent: trust the trait whose two values disagree most about the berries, and take what it says. Returns
    the berry (2 or 3), or 0 where the counts do not say."""
    lean = lambda i: x[..., i] - x[..., i + 1]  # how much more one-sided towards berry A than towards berry B
    here, other = lean(0), lean(4)
    trait = (here - other).abs().argmax(1)
    at = here[torch.arange(len(x), device=x.device), trait]
    return torch.where(at > 0, 2, torch.where(at < 0, 3, 0))


class ClaimReader(nn.Module):
    """Claims about each trait in, starting state out. The same small network reads every trait and says how far to trust it, so it
    cannot favour a trait by its position. With no claims the state is blank, and the core behaves as it does without a store."""

    def __init__(s, width=64, state=192):
        super().__init__()
        s.width, s.size = width, state
        s.trait = nn.Sequential(nn.Linear(8, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU())
        s.trust = nn.Linear(width, 1)
        s.out = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, state))
        nn.init.zeros_(s.out[-1].weight); nn.init.zeros_(s.out[-1].bias)  # training starts from the unchanged agent

    def read(s, x):
        e = s.trait(x)
        leaned = s.trust(e)[..., 0].softmax(1)
        return (leaned[..., None] * e).sum(1), leaned

    def forward(s, x):
        pooled, _ = s.read(x)
        return (torch.tanh(s.out(pooled)) * x.flatten(1).any(1, keepdim=True))[None]  # tanh: the range a GRU state can take

    def leaned(s, x):
        """How much weight each trait got, as (places, trait)."""
        return s.read(x)[1]


def save_reader(path, reader, extra):
    torch.save(dict(format=1, width=reader.width, state=reader.size, weights={k: v.cpu() for k, v in reader.state_dict().items()}, extra=extra), path)


def load_reader(path, device="cpu"):
    d = torch.load(path, map_location=device, weights_only=True)
    if d["format"] != 1: raise ValueError("unknown reader format")
    r = ClaimReader(d["width"], d["state"]).to(device)
    r.load_state_dict(d["weights"])
    return r.eval(), d["extra"]
