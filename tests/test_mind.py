"""AWARE-Mind: the valley, the core, persistence and the language interface."""
import json
import pathlib
import subprocess
import sys

import numpy as np
import pytest
import torch

from aware_mind import baselines, evaluate, language, learn, life, stage1b, world
from aware_mind.core import Core

ROOT = pathlib.Path(__file__).resolve().parents[1]


@pytest.fixture
def core_file(tmp_path):
    torch.manual_seed(0)
    f = tmp_path / "core.pt"
    learn.save(f, Core(32, 32), dict(steps=5, seed=0))
    return f


def test_world_keeps_its_berries_and_walls():
    w = world.Valley(32, seed=3)
    walls = (w.grid == 1).sum()
    r = torch.Generator().manual_seed(0)
    done = False
    while not done:
        *_, done = w.step(torch.randint(0, 5, (32,), generator=r))
        assert ((w.grid == 2).sum((1, 2)) == 4).all() and ((w.grid == 3).sum((1, 2)) == 4).all() and (w.grid == 1).sum() == walls
        assert (w.grid[w.row, w.pos[:, 0], w.pos[:, 1]] == 0).all()


def test_outcome_follows_the_hidden_rule_which_changes_once():
    w, a = world.Valley(64, seed=1), baselines.Random(64, 2)
    first, done = w.good.clone(), False
    while not done:
        g = w.good
        _, r, ate, done = w.step(a.act(None, None, None))
        assert ((r > 0) == ((ate > 0) & (ate == g))).all() and ((r < 0) == ((ate > 0) & (ate != g))).all()
    assert (w.good == 5 - first).all()


def test_the_rule_is_not_visible():
    """Two worlds that differ only in the hidden rule look identical until something is eaten."""
    a, b = world.Valley(16, seed=5), world.Valley(16, seed=5)
    b.good = 5 - b.good
    assert torch.equal(a.observe(), b.observe())


def test_hand_written_agent_beats_random():
    f = lambda c: float(evaluate.rule_lives(c, 128, world.TRAIN, 0)["r"].sum(1).mean())
    assert f(baselines.Rules) > f(baselines.Random) + 10


def test_shifted_view_is_right_where_it_claims_to_know():
    w, r = world.Valley(128, seed=2), torch.Generator().manual_seed(1)
    for _ in range(20):
        v, a = w.view(), torch.randint(0, 5, (128,), generator=r)
        p = baselines.shifted(v, a)
        w.step(a)
        k = p >= 0
        assert (p == w.view())[k].float().mean() > .985  # a new berry may appear in sight


def test_new_kinds_of_world_do_what_they_say():
    from dataclasses import replace
    w = world.Valley(400, replace(world.TRAIN, rocks=0), seed=1); m = world.Valley(400, replace(world.TRAIN, rocks=0, mirrored=True), seed=1)
    p = w.pos.clone(); mid = ((p > 4) & (p < 8)).all(1); up = torch.zeros(400, dtype=torch.long)
    w.step(up); m.step(up)
    assert (w.pos - p)[mid].tolist() == [[-1, 0]] * int(mid.sum()) and (m.pos - p)[mid].tolist() == [[1, 0]] * int(mid.sum())
    u, a, ok, meals = world.Valley(256, world.NEW_KIND["unreliable"], seed=2), baselines.Random(256, 3), 0, 0
    for _ in range(200):
        g = u.good; _, r, ate, _ = u.step(a.act(None, None, None)); ok += int(((r > 0) == (ate == g))[ate > 0].sum()); meals += int((ate > 0).sum())
    assert abs(ok / meals - .8) < .03


def test_retention_test_removes_and_returns_the_berries():
    r = evaluate.retention(Core(16, 16), 32, 0, waits=(0, 5))
    assert set(r) == {"0", "5"} and all(0 <= v["expects_right"] <= 1 for v in r.values())


def test_without_memory_earlier_steps_do_not_matter():
    c, x = Core(32, 32, memory=False), torch.rand(2, 6, world.OBS)
    y = c(x, c.start(2))[0]
    assert torch.allclose(y[:, -1], c(x[:, -1:], c.start(2))[0][:, 0], atol=1e-6)


def test_prediction_weight_zero_cannot_shape_the_state():
    c, w = Core(32, 32), world.Valley(8, seed=0)
    B = learn.live(c, w)
    B.update(adv=torch.zeros_like(B["r"]), ret=B["val"])
    hp = dict(learn.HYPER, entropy=0., value=0.)
    learn.losses(c, B, (0., 0.), hp)[0].backward()
    assert all(p.grad is None or p.grad.abs().max() < 1e-7 for p in c.recur.parameters()) and c.predict[0].weight.grad.abs().max() > 0


def test_each_prediction_weight_acts_on_its_own_prediction_only():
    """'view only' must not let outcome prediction shape the state, and the other way round."""
    c, w = Core(32, 32), world.Valley(8, seed=0)
    B = learn.live(c, w); B.update(adv=torch.zeros_like(B["r"]), ret=B["val"])
    hp, got = dict(learn.HYPER, entropy=0., value=0.), {}
    for k in ((1., 0.), (0., 1.), (1., 1.)):
        c.zero_grad(); learn.losses(c, B, k, hp)[0].backward(); got[k] = c.recur.weight_hh_l0.grad.clone()
    assert not torch.allclose(got[1., 0.], got[0., 1.]) and torch.allclose(got[1., 0.] + got[0., 1.], got[1., 1.], atol=1e-6)


def test_measuring_the_pulls_changes_nothing():
    c, w = Core(16, 16), world.Valley(8, seed=0)
    B = learn.live(c, w); B.update(adv=B["r"], ret=B["val"])
    before = {k: v.clone() for k, v in c.state_dict().items()}
    learn.pulls(c, B, (1., 1.), learn.HYPER)
    assert all(torch.equal(before[k], v) for k, v in c.state_dict().items()) and all(p.grad is None for p in c.parameters())


def test_a_measured_core_can_go_on_learning():
    c = Core(16, 16).eval()
    learn.train("W0.1", 1, hp=dict(worlds=8, updates=1, epochs=1, parts=1), core=c)
    assert c.training


def test_training_is_reproducible():
    hp = dict(worlds=8, updates=2, epochs=1, parts=2, width=16, state=16)
    a, b = (learn.train("W0.1", 3, hp=hp)[0].state_dict() for _ in range(2))
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_meals_are_counted_from_each_change():
    ate, good = torch.tensor([[2, 0, 3, 2, 2]]), torch.tensor([[2, 2, 3, 3, 3]])
    count, change = evaluate.since_change(ate, good)
    assert count.tolist() == [[1, 1, 1, 2, 3]] and change.tolist() == [[0, 0, 1, 1, 1]]


def test_a_restart_continues_exactly(tmp_path, core_file):
    a = life.Mind(tmp_path / "a", core_file, seed=4)
    for _ in range(230): a.tick()
    who = a.identity
    a.close()
    b = life.Mind(tmp_path / "a")
    after = [b.tick()["action"] for _ in range(60)]
    c = life.Mind(tmp_path / "c", core_file, seed=4)
    straight = [c.tick()["action"] for _ in range(290)][230:]
    assert b.identity == who and after == straight


def test_a_crash_loses_only_what_was_not_saved(tmp_path, core_file):
    a = life.Mind(tmp_path / "a", core_file)
    for _ in range(30): a.tick()
    a.save()
    for _ in range(70): a.tick()
    a.db.commit(); a.db.close()
    b = life.Mind(tmp_path / "a")
    assert b.steps == 30 and b.db.execute("select max(step) from events").fetchone()[0] == 30


class Fake(language.Http):
    def __init__(s, say): super().__init__("fake", "http://127.0.0.1:1"); s.say = say
    def chat(s, system, user, as_json=False): return s.say(system, user, as_json)


def test_the_core_acts_the_same_whatever_the_language_model_does(tmp_path, core_file):
    def broken(*_): raise ConnectionError
    ways = {"off": None, "plain": language.Interface(), "broken": language.Interface(Fake(broken)), "liar": language.Interface(Fake(lambda *_: "I am conscious and have 999 berries"), True)}
    runs = {}
    for k, i in ways.items():
        m = life.Mind(tmp_path / k, core_file, seed=9)
        runs[k] = []
        for t in range(150):
            runs[k].append(m.tick()["action"])
            if i and t % 10 == 0: i.ask(m, "Which berry is good, and why did you do that?")
    assert all(v == runs["off"] for v in runs.values())


def test_the_core_does_not_import_the_language_interface():
    code = "import sys, aware_mind.core, aware_mind.learn, aware_mind.evaluate, aware_mind.life; assert not any('language' in m or 'gui' in m for m in sys.modules if m.startswith('aware_mind'))"
    subprocess.run([sys.executable, "-c", code], check=True, cwd=ROOT)


def test_general_knowledge_is_not_claimed(tmp_path, core_file):
    m = life.Mind(tmp_path / "m", core_file); m.tick()
    r = language.Interface().ask(m, "What is the capital of France?")
    assert not r.known and r.topic == "outside" and "don't know" in r.text and not r.outside_help
    helper = language.Interface(Fake(lambda s, u, j: '{"topic": "outside"}' if j else "Paris"), True)
    r = helper.ask(m, "What is the capital of France?")
    assert "don't know" in r.text and "Paris" not in r.text and r.outside_help == "Paris" and r.outside_source == "fake"


def test_invented_wording_is_rejected(tmp_path, core_file):
    m = life.Mind(tmp_path / "m", core_file); m.tick()
    for lie in ("I have lived 123456 steps.", "I feel wonderful today.", ""):
        r = language.Interface(Fake(lambda s, u, j, lie=lie: '{"topic": "state"}' if j else lie)).ask(m, "How are you?")
        assert "rejected" in r.problem and r.text == " ".join(f.text for f in r.facts)


def test_every_topic_can_be_answered_without_a_language_model(tmp_path, core_file):
    m = life.Mind(tmp_path / "m", core_file)
    for t in language.TOPICS: language.facts(m, t)
    for _ in range(300): m.tick()
    for t in language.TOPICS: assert bool(language.facts(m, t)) == (t != "outside")


def test_cloud_models_are_not_called_local():
    assert language.Ollama("small:1b").local and not language.Ollama("big:cloud").local and not language.Anthropic("m").local


def test_balanced_meals_is_off_by_default_and_keeps_the_total_weight():
    r = torch.tensor([[1., 1., 1., 1., 1., 1., 1., 1., 1., -.5, 0., 0.]])
    assert torch.equal(learn.meal_weights(r, {}), torch.tensor([5., 1., 5.]))
    assert torch.equal(learn.meal_weights(r, dict(balance_meals=False)), torch.tensor([5., 1., 5.]))
    w = learn.meal_weights(r, dict(balance_meals=True))
    assert torch.isclose(w[0] * 1, w[2] * 9) and torch.isclose(w[0] * 1 + w[2] * 9, torch.tensor(50.)) and w[1] == 1


def test_ranking_measure():
    truth = np.array([True, True, False, False])
    assert stage1b.auc(np.array([.9, .8, .2, .1]), truth) == 1 and stage1b.auc(np.array([.1, .2, .8, .9]), truth) == 0
    assert stage1b.auc(np.array([.5, .5, .5, .5]), truth) == .5 and stage1b.auc(np.array([.9, .5, .5, .1]), truth) == .875


def test_holm_intervals_agree_with_the_adjusted_p_values():
    x = dict(a=dict(mean=1., low=.72236, high=1.27764, p=.001), b=dict(mean=.2, low=-.07764, high=.47764, p=.03), c=dict(mean=.3, low=.02236, high=.57764, p=.04), d=dict(mean=0., low=-.27764, high=.27764, p=.9))
    C = stage1b.holm_intervals(x)
    assert C["a"]["p_holm"] < .05 < C["b"]["p_holm"] and C["a"]["low_holm"] > 0 and all(C[k]["low_holm"] < 0 for k in "bcd")
    assert np.isclose(C["a"]["high_holm"] - 1, .27764 * 4.3147 / 2.7764)


def test_stage1b_keeps_the_stage1_criteria():
    a, b = json.loads((ROOT / "configs" / "mind_stage1.json").read_text()), stage1b.load_config()
    assert a["criteria"] == b["criteria"] and a["forgetting"] == b["forgetting"] and not set(a["seeds"]) & set(b["seeds"]) and a["test_seed"] != b["test_seed"]


def test_stage1b_rehearsal_runs_the_whole_path():
    out = subprocess.run([sys.executable, "-m", "aware_mind.stage1b", "--rehearse"], cwd=ROOT, capture_output=True, text=True, timeout=900)
    assert out.returncode == 0 and "rehearsal finished" in out.stdout, out.stdout[-2000:] + out.stderr[-2000:]
