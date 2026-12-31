"""The living agent's places and memory. Each life is a visit to a place. What it eats there is kept by place and counted by trait
within the place's region, and a visit starts from whichever of the two the chooser picks (together.Recall). The places are built
as in docs/mind/TOGETHER.md: the good berry never changes during a visit and every place follows its region's rule. Unlike that
study, visits have no end and no rule is ever reversed. Nothing is trained here, and the chooser is a programmed rule."""
import torch

from .memory import load_reader, save_reader
from .semantic import TRAITS, good
from .semantic import load_reader as load_fact_reader
from .semantic import rules as draw_rules
from .semantic import save_reader as save_fact_reader
from .together import Memory, Recall

REGIONS = 4
RETURN = .5  # chance that a visit goes back to a place already seen, once its region has one


class Visits:
    def __init__(s, place_reader, fact_reader, extras):
        s.recall, s.extras = Recall(place_reader, fact_reader), extras

    @classmethod
    def begin(cls, files, training, size, seed):
        """A new individual: its own regions and rules, and nothing remembered. `files` are the two saved readers."""
        (place, pe), (facts, fe) = load_reader(files[0]), load_fact_reader(files[1])
        for reader, extra in ((place, pe), (facts, fe)):
            if reader.size != size or extra.get("seed") != training.get("seed") or training.get("version", "B") != "B":
                raise ValueError("these memory readers were not trained on this network; run with --no-memory, or use the stage 1b network they were trained on")
        s = cls(place, facts, [pe, fe])
        s.rng = torch.Generator().manual_seed(seed)
        s.rule = draw_rules(REGIONS, s.rng)
        s.memory, s.places, s.count, s.on, s.here, s.ate, s.r = Memory(REGIONS), [], [0] * REGIONS, True, None, [], []
        return s

    @torch.no_grad()
    def go(s):
        """Choose the next place and recall what there is to recall. Returns the starting state and the good berry there."""
        region = int(torch.randint(REGIONS, (1,), generator=s.rng))
        seen = [i for i, p in enumerate(s.places) if p["region"] == region]
        back = bool(seen) and float(torch.rand(1, generator=s.rng)) < RETURN
        if back: place = seen[int(torch.randint(len(seen), (1,), generator=s.rng))]
        else:
            place = len(s.places)
            s.places.append(dict(region=region, traits=torch.randint(0, 2, (TRAITS,), generator=s.rng)))
        at = s._at(place, region)
        h, route, says = s.recall.start(s.memory, at["place"], at["region"], at["traits"], use_place=s.on, use_facts=s.on)
        s.here = dict(place=place, region=region, returned=back, route=int(route), says=int(says), visit=s.count[region], good=int(good(s.rule, at["region"], at["traits"])))
        s.count[region] += 1
        s.ate, s.r = [], []
        return h, s.here["good"]

    def _at(s, place, region): return dict(place=torch.tensor([place]), region=torch.tensor([region]), traits=s.places[place]["traits"][None])

    def record(s, ate, r): s.ate.append(int(ate)); s.r.append(float(r))

    def leave(s, life):
        """Keep the visit just lived. `life` numbers visits in the order they were made."""
        if not s.ate: return
        where = dict(s._at(s.here["place"], s.here["region"]), visit=torch.tensor([s.here["visit"]]))
        s.memory.add(where, dict(ate=torch.tensor([s.ate]), r=torch.tensor([s.r])), life)
        s.ate, s.r = [], []

    # --- persistence: the readers travel with the individual, as its core does
    def state(s, folder):
        tmp, readers = folder / "reader.tmp", []
        for save, reader, extra in zip((save_reader, save_fact_reader), (s.recall.place_reader, s.recall.fact_reader), s.extras):
            save(tmp, reader, extra); readers.append(tmp.read_bytes()); tmp.unlink()
        return dict(readers=readers, rule=s.rule, places=s.places, count=s.count, on=s.on, here=s.here, ate=s.ate, r=s.r, rng=s.rng.get_state(), memory=s.memory.data())

    @classmethod
    def restore(cls, d, folder):
        tmp, loaded = folder / "reader.tmp", []
        for load, saved in zip((load_reader, load_fact_reader), d["readers"]):
            tmp.write_bytes(saved); loaded.append(load(tmp)); tmp.unlink()
        s = cls(loaded[0][0], loaded[1][0], [loaded[0][1], loaded[1][1]])
        s.rng = torch.Generator(); s.rng.set_state(d["rng"])
        s.rule, s.places, s.count, s.on, s.here = d["rule"], d["places"], list(d["count"]), d["on"], d["here"]
        s.ate, s.r, s.memory = list(d["ate"]), list(d["r"]), Memory.from_data(d["memory"])
        return s
