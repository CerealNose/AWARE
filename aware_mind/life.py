"""One continuing individual: a trained core living in one valley, with its state, its records and its identity kept across restarts.

What happened is written to a journal. The journal is a record that people and the language interface can read. The core itself does
not read it: its only memory is its recurrent state.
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
from .world import ACTIONS, KINDS, TRAIN, Rules, Valley

FORMAT = 1


def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


class Mind:
    def __init__(s, folder, core_file=None, seed=0, rules=TRAIN):
        s.folder = pathlib.Path(folder)
        s.folder.mkdir(parents=True, exist_ok=True)
        s.db = sqlite3.connect(s.folder / "journal.db")
        s.db.executescript("""create table if not exists events(step integer primary key, life integer, moment integer, at text, action text, chance real, foreseen real, cells real, ate text, energy real, expect_a real, expect_b real);
            create table if not exists notes(at text, kind text, text text);""")
        s.saved = s.folder / "mind.pt"
        if s.saved.exists(): s._restore()
        else:
            if core_file is None: raise FileNotFoundError("no saved mind here, and no trained core given")
            s.core, s.training = load(core_file)
            s.identity = dict(id=str(uuid.uuid4()), name="AWARE", born=now(), version=VERSION)
            s.rng = torch.Generator().manual_seed(seed)
            s.world, s.steps, s.lives, s.energy, s.seed = Valley(1, rules, seed + 1), 0, 1, 0., seed
            s.h, s.obs = s.core.start(1), s.world.observe()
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
        s.last = dict(step=s.steps, life=s.lives, moment=s.world.t, action=ACTIONS[i], chances=p[0].tolist(), value=float(s.core.value(y)), outcomes=feel.tolist(), view=before[0].tolist(), foreseen=see[i].argmax(-1).tolist(),
                      after=after[0].tolist(), cells=hit, ate=KINDS[int(ate)] if int(ate) else "", energy=float(r), expect=e, state=y[0].tolist(), perception=s.core.perceive(s.obs)[0].tolist())
        s.db.execute("insert or replace into events values(?,?,?,?,?,?,?,?,?,?,?,?)", (s.steps, s.lives, s.world.t, now(), ACTIONS[i], float(p[0, i]), float(feel[i, 2] - feel[i, 0]), hit, s.last["ate"], float(r), *e))
        if over:
            s.lives += 1
            s.h, s.obs = s.core.start(1), s.world.reset()
        if s.steps % 50 == 0: s.db.commit()
        return s.last

    # --- what can be asked; everything is read from records or from the core, never invented
    def recent(s, n=200):
        q = s.db.execute("select count(*), avg(cells), sum(ate!=''), sum(energy>0), sum(energy<0), sum(energy), sum(ate!='' and (foreseen>0)=(energy>0)) from (select * from events order by step desc limit ?)", (n,)).fetchone()
        return dict(zip(("steps", "cells", "meals", "fed", "harmed", "energy", "outcomes_right"), (x or 0 for x in q)))

    def meals(s, n=8): return s.db.execute("select step, ate, energy from events where ate!='' order by step desc limit ?", (n,)).fetchall()

    def totals(s): return dict(zip(("meals", "fed", "harmed"), (x or 0 for x in s.db.execute("select sum(ate!=''), sum(energy>0), sum(energy<0) from events").fetchone())))

    # --- persistence
    def save(s, name="mind.pt"):
        s.db.commit()
        path = s.folder / name
        core = s.folder / "core.tmp"
        save(core, s.core, s.training)
        d = dict(format=FORMAT, core=core.read_bytes(), identity=json.dumps(s.identity), rules=json.dumps(vars(s.world.rules)), h=s.h, obs=s.obs, rng=s.rng.get_state(), world=s.world.state(), steps=s.steps, lives=s.lives, energy=s.energy, seed=s.seed)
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
        s.world = Valley(1, Rules(**r)); s.world.restore(d["world"])
        s.h, s.obs, s.steps, s.lives, s.energy, s.seed = d["h"], d["obs"], d["steps"], d["lives"], d["energy"], d["seed"]
        s.db.execute("delete from events where step>?", (s.steps,)); s.db.commit()  # after a crash, forget records newer than the saved state

    def restore(s, name="mind.pt"): s._restore(name); s.last = None

    def close(s): s.save(); s.db.close()
