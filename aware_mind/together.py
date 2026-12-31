"""Both memories in one life. An individual goes from place to place, and each visit is one life of the frozen core. What it eats
is stored by place (stage 3a) and counted by trait within its region (stage 3b). A visit starts from this place's latest meals if
it has been there, otherwise from what its region's meals say about its traits, otherwise blank.

The choice between the two memories is a programmed rule, not something learned. Neither reader is trained here: both are the
ones saved by stages 3a and 3b. The good berry never changes during a visit in these places.

A later study (docs/mind/CHOOSER.md) adds odd places, which break their region's rule, and a second programmed rule for the
choice: a place that showed what its region led one to expect last time starts from the region's facts, any other from its own
meals. Both are off unless asked for, and then everything here is as it was for docs/mind/TOGETHER.md."""
from itertools import zip_longest

import torch

from .memory import Store, knows
from .semantic import NO_SWAP, TRAITS, Claims, evidence, rule_of_thumb, swapped
from .semantic import places as draw_places
from .semantic import rules as draw_rules
from .world import Valley

HALF_LIFE = 2  # visits to a region after which a meal counts half: the setting of stage 3b, chosen by hand
BLANK, PLACE, FACTS = 0, 1, 2
ROUTES = ("nothing", "this place's meals", "its region's facts")
WARM, SCORED, REVERSED = 0, 1, 2


class Memory:
    """What is remembered, by one individual or by many side by side (their places and regions then have different numbers)."""

    def __init__(s, regions, store=None, claims=None):
        s.regions, s.store, s.claims = regions, store or Store(), claims or Claims()

    def add(s, where, lived, visit):
        """Remember one visit. `where` gives, for each world, its place, region, traits and how often the region had been visited."""
        s.store.add(where["place"], lived, visit)
        s.claims.add(where, lived)

    def data(s): return dict(regions=s.regions, store=s.store.rows, claims=s.claims.rows)

    @classmethod
    def from_data(cls, d): return cls(d["regions"], Store(dict(d["store"])), Claims(dict(d["claims"])))


class Recall:
    """Turns what is remembered into the state a visit starts from."""

    def __init__(s, place_reader, fact_reader, half_life=HALF_LIFE, by_agreement=False):
        s.place_reader, s.fact_reader, s.half_life, s.by_agreement = place_reader, fact_reader, half_life, by_agreement

    @torch.no_grad()
    def start(s, memory, place, region, traits, use_place=True, use_facts=True, meals_from=None):
        """The starting state for each world, which memory it came from, and what a plain rule reading that memory says is good
        (2 or 3, or 0). `meals_from` is a control: read another place's meals where this place has some of its own."""
        device = next(s.place_reader.parameters()).device
        n = len(place)
        nothing = torch.zeros(n, s.place_reader.k, 4)
        own = memory.store.recent(place, s.place_reader.k) if use_place else nothing
        meals = own if meals_from is None or not use_place else memory.store.recent(meals_from, s.place_reader.k)
        x = evidence(memory.claims.counts(memory.regions, s.half_life), region, traits) if use_facts else torch.zeros(n, TRAITS, 8)
        by_place = own.flatten(1).any(1) & use_place
        if s.by_agreement and use_place and use_facts:
            by_place = by_place & ~(s.agreed(memory, place, region, traits, own) & x.flatten(1).any(1))
        by_facts = x.flatten(1).any(1) & use_facts & ~by_place
        route = torch.where(by_place, PLACE, torch.where(by_facts, FACTS, BLANK))
        h = torch.zeros(1, n, s.place_reader.size, device=device)
        if by_place.any(): h[0, by_place.to(device)] = s.place_reader(meals[by_place].to(device))[0]
        if by_facts.any(): h[0, by_facts.to(device)] = s.fact_reader(x[by_facts].to(device))[0]
        says = torch.where(by_place, knows(meals), torch.where(by_facts, rule_of_thumb(x), 0))
        return h, route, says

    def agreed(s, memory, place, region, traits, own):
        """Whether each place showed what its region had led one to expect, at the last visit at which something was eaten there.
        Expected: what a plain count of the region's meals said before that visit. Showed: the verdict of the latest meal there.
        Both are read from what is stored, so nothing extra is kept. False where the region said nothing then, and where nothing
        has been eaten at the place. `own` is each place's latest meals."""
        rows, n = memory.claims.rows, len(place)
        if not len(memory.claims): return torch.zeros(n, dtype=torch.bool)
        if len(region.unique()) != n: raise ValueError("one place of a region at a time")
        size = int(max(rows["place"].max(), place.max())) + 1
        last = torch.full((size,), -1).scatter_reduce(0, rows["place"], rows["visit"], "amax", include_self=False)[place]
        cut = torch.zeros(int(max(rows["region"].max(), region.max())) + 1, dtype=torch.long)
        cut[region] = last.clamp(min=0)  # the visit number, within its region, of each place's last visit
        keep = rows["visit"] < cut[rows["region"]]
        then = Claims({k: v[keep] for k, v in rows.items()})
        said = rule_of_thumb(evidence(then.counts(memory.regions, s.half_life), region, traits))
        return (said > 0) & (knows(own) == said)


class Copies(Valley):
    """Several copies of each world with the same starting layout and good berry, so that comparisons start alike."""

    def __init__(s, born, copies, seed, device="cpu"):
        s.born, s.copies = born.to(device), copies
        super().__init__(len(born), NO_SWAP, seed, device)

    def reset(s):
        n = len(s.born)
        s.n, s.row = n, torch.arange(n, device=s.dev)
        super().reset()
        s.good = s.born.clone()
        for k in ("grid", "pos", "good", "switch", "last_action", "last", "taste"):
            x = getattr(s, k)
            setattr(s, k, x.repeat(s.copies, *[1] * (x.dim() - 1)))
        s.n, s.row = n * s.copies, torch.arange(n * s.copies, device=s.dev)
        return s.observe()


def odd_places(rule, sets, every, rng):
    """Which places are odd and the berry each of those keeps, as (regions, places of the region). In each set of a region one
    place in `every` is drawn, taken in turn from those whose deciding trait is 0 and 1, so that neither berry gains by it. The
    berry an odd place keeps is the one its region's rule did not give it when it was drawn."""
    R, odds, owns = len(rule["trait"]), [], []
    for x in sets:
        per = len(x["good"]) // R
        if per % every: raise ValueError(f"a set of {per} places cannot have one odd place in {every}")
        traits, odd = x["traits"].reshape(R, per, TRAITS), torch.zeros(R, per, dtype=torch.bool)
        for r in range(R):
            value = traits[r, :, rule["trait"][r]]
            a, b = ((value == v).nonzero()[:, 0] for v in (0, 1))
            a, b = a[torch.randperm(len(a), generator=rng)].tolist(), b[torch.randperm(len(b), generator=rng)].tolist()
            if int(torch.randint(2, (1,), generator=rng)): a, b = b, a
            turns = [k for pair in zip_longest(a, b) for k in pair if k is not None]
            odd[r, turns[:per // every]] = True
        odds.append(odd); owns.append(5 - x["good"].reshape(R, per))
    return torch.cat(odds, 1), torch.cat(owns, 1)


def journey(individuals, c, seed):
    """Where each individual goes, visit by visit, fixed before anything is lived. First `warmup` new places in each region; then,
    mixed together, `new` further new places and `returns` visits to places already seen; then every region's rule is reversed
    and the same again with `after_new` and `after_returns`. With `odd_one_in`, one place in that many is odd and keeps its own
    berry whatever its region's rule does. Returns tensors of shape (visits, individuals)."""
    rng = torch.Generator().manual_seed(seed)
    R = c["regions"]
    blocks = (c["warmup"], c["new"], c["after_new"])
    per = sum(blocks)  # places that each region has
    out = {k: [] for k in ("place", "region", "traits", "good", "phase", "returned", "region_visit", "other_place", "wrong_traits", "odd")}
    for who in range(individuals):
        rule = draw_rules(R, rng)
        sets = [draw_places(rule, c["warmup"], rng), draw_places(rule, c["new"], rng, balanced=True), draw_places(swapped(rule), c["after_new"], rng, balanced=True)]
        traits = torch.cat([x["traits"].reshape(R, -1, TRAITS) for x in sets], 1)  # (regions, places of the region, traits)
        order = torch.stack([torch.randperm(per, generator=rng) for _ in range(R)])  # one cycle through each region's places
        wrong = torch.empty_like(traits)
        for r in range(R): wrong[r, order[r]] = traits[r, order[r].roll(-1)]
        if c.get("odd_one_in"): odd, kept = odd_places(rule, sets, c["odd_one_in"], rng)
        else: odd, kept = torch.zeros(R, per, dtype=torch.bool), None
        seen, count, rows = [[] for _ in range(R)], [0] * R, []
        for phase, returns, first, last in ((WARM, 0, 0, blocks[0]), (SCORED, c["returns"], blocks[0], blocks[0] + blocks[1]), (REVERSED, c["after_returns"], blocks[0] + blocks[1], per)):
            slots = [(r, k) for r in range(R) for k in range(first, last)] + [(r, None) for r in range(R) for _ in range(returns)]
            now = swapped(rule) if phase == REVERSED else rule
            for i in torch.randperm(len(slots), generator=rng).tolist():
                r, k = slots[i]
                back = k is None
                if back: k = seen[r][int(torch.randint(len(seen[r]), (1,), generator=rng))]
                here = traits[r, k]
                value = int(here[now["trait"][r]])
                good = int(now["first"][r]) if value == 0 else 5 - int(now["first"][r])
                if odd[r, k]: good = int(kept[r, k])
                me = who * R * per + r * per + k
                others = [who * R * per + q * per + j for q in range(R) for j in seen[q] if (q, j) != (r, k)]
                other = others[int(torch.randint(len(others), (1,), generator=rng))] if others else me
                rows.append((me, who * R + r, here, good, phase, back, count[r], other, wrong[r, k], bool(odd[r, k])))
                count[r] += 1
                if not back: seen[r].append(k)
        for key, column in zip(out, zip(*rows)):
            out[key].append(torch.stack(list(column)) if key in ("traits", "wrong_traits") else torch.tensor(column))
    return {k: torch.stack(v, 1) for k, v in out.items()}
