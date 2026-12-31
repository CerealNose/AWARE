"""Does the living agent in the app do what the study code does, with the real saved networks? Each visit's starting state,
actions, energies and kept rows are rebuilt with the study's own loop and compared exactly; then the individual is closed,
reopened and compared with one that was never closed. A check of the program, not a measurement of the agent.

    python tools/check_app.py [--visits 100]
"""
import argparse
import hashlib
import json
import pathlib
import sys
import tempfile

import torch

sys.path.insert(0, str(root := pathlib.Path(__file__).resolve().parents[1]))

from aware_mind import learn, life
from aware_mind.memory import load_reader
from aware_mind.semantic import NO_SWAP, good
from aware_mind.semantic import load_reader as load_fact_reader
from aware_mind.together import ROUTES, Memory, Recall
from aware_mind.world import ACTIONS, Places


def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def same(a, b): return all(torch.equal(a[k], b[k]) for k in a)


def main():
    p = argparse.ArgumentParser(); p.add_argument("--visits", type=int, default=100); p.add_argument("--out", default=root / "results" / "mind_chooser2" / "app_check.json")
    a = p.parse_args(); torch.set_num_threads(2)
    core = root / "results" / "mind_stage1b" / "core.pt"
    readers = (root / "results" / "mind_stage3" / "reader_11.pt", root / "results" / "mind_stage3g" / "reader_11.pt")
    c = json.loads((root / "configs" / "mind_chooser2.json").read_text(encoding="utf-8"))
    study_recall = Recall(load_reader(readers[0])[0], load_fact_reader(readers[1])[0], half_life=c["half_life"], by_agreement=True)  # the study's chooser, built here, not taken from the app
    out = dict(visits=a.visits, files={f.relative_to(root).as_posix(): digest(f) for f in (core, *readers)},
               starts_identical=0, actions_and_energies_identical=0, good_berry_as_built=0, visits_to_odd_places=0, starts_from={r: 0 for r in ROUTES})
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        m = life.Mind(tmp / "a", core, seed=0, readers=readers)
        study = Memory(4)
        for visit in range(1, a.visits + 1):
            at = m.visits.here
            place, region = torch.tensor([at["place"]]), torch.tensor([at["region"]])
            traits = m.visits.places[at["place"]]["traits"][None]
            h, route, _ = study_recall.start(study, place, region, traits)
            odd, ruled = bool(m.visits.places[at["place"]]["odd"]), int(good(m.visits.rule, region, traits))
            out["good_berry_as_built"] += int(at["good"] == (5 - ruled if odd else ruled) == int(m.world.good[0]))
            out["visits_to_odd_places"] += int(odd)
            out["starts_identical"] += int(torch.equal(h, m.h) and int(route) == at["route"])
            out["starts_from"][ROUTES[int(route)]] += 1
            world = Places(1, NO_SWAP)
            world.restore({k: v.clone() if torch.is_tensor(v) else v for k, v in m.world.state().items()})
            world.reset = world.observe  # the valley as the agent found it; the study's loop must not draw another
            rng = torch.Generator(); rng.set_state(m.rng.get_state())
            with torch.no_grad(): lived = learn.live(m.core, world, rng=rng, h=m.h)
            steps = [m.tick() for _ in range(200)]
            out["actions_and_energies_identical"] += int(lived["a"][0].tolist() == [ACTIONS.index(x["action"]) for x in steps]
                                                         and torch.equal(lived["r"][0], torch.tensor([x["energy"] for x in steps], dtype=lived["r"].dtype)))
            study.add(dict(place=place, region=region, visit=torch.tensor([at["visit"]]), traits=traits), lived, visit)
        out["kept_rows_identical"] = same(study.store.rows, m.visits.memory.store.rows) and same(study.claims.rows, m.visits.memory.claims.rows)
        out["meals_kept"], out["places"] = len(m.visits.memory.store), len(m.visits.places)
        out["odd_places"] = sum(p["odd"] for p in m.visits.places)

        # close in the middle of a visit, reopen, and compare with an individual that lived straight through
        for _ in range(100): m.tick()
        state, steps_lived = m.h.clone(), m.steps
        m.close()
        again = life.Mind(tmp / "a")
        out["reopened_state_identical"] = bool(torch.equal(again.h, state) and again.steps == steps_lived)
        after = [again.tick()["action"] for _ in range(500)]
        straight = life.Mind(tmp / "b", core, seed=0, readers=readers)
        for _ in range(steps_lived): straight.tick()
        out["actions_after_reopening_identical"] = after == [straight.tick()["action"] for _ in range(500)]
        out["memory_after_reopening_identical"] = bool(same(again.visits.memory.store.rows, straight.visits.memory.store.rows)
                                                       and same(again.visits.memory.claims.rows, straight.visits.memory.claims.rows))
        again.close(); straight.close()
    out["passed"] = bool(out["starts_identical"] == out["actions_and_energies_identical"] == out["good_berry_as_built"] == a.visits and all(out["starts_from"].values()) and out["odd_places"] > 0
                         and all(out[k] for k in ("kept_rows_identical", "reopened_state_identical", "actions_after_reopening_identical", "memory_after_reopening_identical")))
    out["torch"] = torch.__version__
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.out).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["passed"] else 1)


if __name__ == "__main__": main()
