"""One continuing individual: a trained core living in one valley, with its state, its records and its identity kept across restarts.

What happened is written to a journal. The journal is a record that people and the language interface can read. The core itself does
not read it: within a life its only memory is its recurrent state.

Given the two saved memory readers, each life is instead a visit to a place (visits.py): what it eats is kept, and a later visit
starts from what is remembered. Without them it lives in one valley and starts every life blank, as before.
"""
import datetime
import json
import os
import pathlib
import sqlite3
import uuid

import torch

from . import VERSION
from .evaluate import expectation
from .learn import load, save
from .semantic import NO_SWAP
from .visits import Visits
from .world import ACTIONS, KINDS, TRAIN, Places, Rules, Valley

FORMAT = 1


def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


class Mind:
    def __init__(s, folder, core_file=None, seed=0, rules=TRAIN, readers=None):
        """`readers` gives a new individual places and memory; `rules` then does not apply. A saved individual stays as it was born."""
        s.folder = pathlib.Path(folder)
        s.folder.mkdir(parents=True, exist_ok=True)
        s.db = sqlite3.connect(s.folder / "journal.db")
        s.db.executescript("""create table if not exists events(step integer primary key, life integer, moment integer, at text, action text, chance real, foreseen real, cells real, ate text, energy real, expect_a real, expect_b real);
            create table if not exists notes(at text, kind text, text text);
            create table if not exists visits(life integer primary key, at text, place integer, region integer, returned integer, started integer, meals integer, first_energy real, energy real);""")
        s.saved = s.folder / "mind.pt"
        if s.saved.exists(): s._restore()
        else:
            if core_file is None: raise FileNotFoundError("no saved mind here, and no trained core given")
            s.core, s.training = load(core_file)
            s.identity = dict(id=str(uuid.uuid4()), name="AWARE", born=now(), version=VERSION)
            s.rng = torch.Generator().manual_seed(seed)
            s.visits = Visits.begin(readers, s.training, s.core.size, seed + 2) if readers else None
            s.world, s.steps, s.lives, s.energy, s.seed = Places(1, NO_SWAP, seed + 1) if s.visits else Valley(1, rules, seed + 1), 0, 1, 0., seed
            if s.visits: s._arrive()
            else: s.h, s.obs = s.core.start(1), s.world.observe()
            s.note("born", f"core trained on {s.training.get('steps', 0)} steps, seed {s.training.get('seed')}")
            s.save()
        s.last = None

    def note(s, kind, text):
        s.db.execute("insert into notes values(?,?,?)", (now(), kind, text)); s.db.commit()

    @torch.no_grad()
    def tick(s):
        """Perceive, update the state, foresee, choose, act, and compare what happened with what was foreseen."""
        before = s.world.view()
        y, s.h = s.core(s.obs[:, None], s.h)
        y = y[:, 0]
        p = s.core.act(y).softmax(-1)
        a = torch.multinomial(p, 1, generator=s.rng)[:, 0]
        options = torch.arange(len(ACTIONS))
        see, feel = s.core.foresee(y.expand(len(ACTIONS), -1), options)
        feel = feel.softmax(-1)
        s.obs, r, ate, over = s.world.step(a)
        after, i = s.world.view(), int(a)
        hit = float((see[i].argmax(-1) == after[0]).float().mean())
        e = expectation(s.core, s.h, a, r, ate)[0].tolist()
        s.steps += 1; s.energy += float(r)
        if s.visits: s.visits.record(ate, r)
        s.last = dict(step=s.steps, life=s.lives, moment=s.world.t, action=ACTIONS[i], chances=p[0].tolist(), value=float(s.core.value(y)), outcomes=feel.tolist(), view=before[0].tolist(), foreseen=see[i].argmax(-1).tolist(),
                      after=after[0].tolist(), cells=hit, ate=KINDS[int(ate)] if int(ate) else "", energy=float(r), expect=e, state=y[0].tolist(), perception=s.core.perceive(s.obs)[0].tolist())
        s.db.execute("insert or replace into events values(?,?,?,?,?,?,?,?,?,?,?,?)", (s.steps, s.lives, s.world.t, now(), ACTIONS[i], float(p[0, i]), float(feel[i, 2] - feel[i, 0]), hit, s.last["ate"], float(r), *e))
        if over: s.new_life()
        if s.steps % 50 == 0: s.db.commit()
        return s.last

    def new_life(s):
        """End this life where it stands and begin the next."""
        v = s.visits
        if v and v.ate:
            eaten = [r for a, r in zip(v.ate, v.r) if a]
            s.db.execute("insert or replace into visits values(?,?,?,?,?,?,?,?,?)", (s.lives, now(), v.here["place"], v.here["region"], v.here["returned"], v.here["route"], len(eaten), eaten[0] if eaten else None, sum(v.r)))
            v.leave(s.lives)
        s.lives += 1
        if v: s._arrive()
        else: s.h, s.obs = s.core.start(1), s.world.reset()

    def _arrive(s):
        s.h, good = s.visits.go()
        s.world.born = torch.tensor([good], device=s.world.dev)
        s.obs = s.world.reset()

    def use_memory(s, on):
        """The off switch. It takes effect at the next visit; what is eaten is kept either way."""
        if s.visits: s.visits.on = bool(on); s.note("memory", "on" if on else "off")

    # --- what can be asked; everything is read from records or from the core, never invented
    def recent(s, n=200):
        q = s.db.execute("select count(*), avg(cells), sum(ate!=''), sum(energy>0), sum(energy<0), sum(energy), sum(ate!='' and (foreseen>0)=(energy>0)) from (select * from events order by step desc limit ?)", (n,)).fetchone()
        return dict(zip(("steps", "cells", "meals", "fed", "harmed", "energy", "outcomes_right"), (x or 0 for x in q)))

    def meals(s, n=8): return s.db.execute("select step, ate, energy from events where ate!='' order by step desc limit ?", (n,)).fetchall()

    def visits_made(s, n=14): return s.db.execute("select life, place, region, returned, started, meals, first_energy, energy from visits order by life desc limit ?", (n,)).fetchall()

    def first_meals_by_start(s):
        """For each way a visit can start: visits with a meal, and in how many of them the first meal fed it."""
        return {k: (n, fed) for k, n, fed in s.db.execute("select started, count(first_energy), coalesce(sum(first_energy>0), 0) from visits group by started")}

    def totals(s): return dict(zip(("meals", "fed", "harmed"), (x or 0 for x in s.db.execute("select sum(ate!=''), sum(energy>0), sum(energy<0) from events").fetchone())))

    # --- persistence
    def save(s, name="mind.pt"):
        s.db.commit()
        path = s.folder / name
        core = s.folder / "core.tmp"
        save(core, s.core, s.training)
        d = dict(format=FORMAT, core=core.read_bytes(), identity=json.dumps(s.identity), rules=json.dumps(vars(s.world.rules)), h=s.h, obs=s.obs, rng=s.rng.get_state(), world=s.world.state(), steps=s.steps, lives=s.lives, energy=s.energy, seed=s.seed)
        if s.visits: d["visits"] = s.visits.state(s.folder)
        tmp = path.with_suffix(".tmp")
        torch.save(d, tmp); os.replace(tmp, path); core.unlink()
        return path

    def _restore(s, name="mind.pt"):
        d = torch.load(s.folder / name, weights_only=True)
        if d["format"] != FORMAT: raise ValueError(f"unknown state format {d['format']}")
        core = s.folder / "core.tmp"
        core.write_bytes(d["core"])
        s.core, s.training = load(core); core.unlink()
        s.identity, r = json.loads(d["identity"]), json.loads(d["rules"])
        r["changes"] = tuple(map(tuple, r["changes"]))
        s.rng = torch.Generator(); s.rng.set_state(d["rng"])
        s.visits = Visits.restore(d["visits"], s.folder) if "visits" in d else None
        s.world = (Places if s.visits else Valley)(1, Rules(**r)); s.world.restore(d["world"])
        s.h, s.obs, s.steps, s.lives, s.energy, s.seed = d["h"], d["obs"], d["steps"], d["lives"], d["energy"], d["seed"]
        s.db.execute("delete from events where step>?", (s.steps,)); s.db.execute("delete from visits where life>=?", (s.lives,)); s.db.commit()  # after a crash, forget records newer than the saved state

    def restore(s, name="mind.pt"): s._restore(name); s.last = None

    def close(s): s.save(); s.db.close()
