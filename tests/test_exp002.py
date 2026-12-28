"""Fast tests of Experiment 002 on a tiny random network."""
import json
import random

import pytest
import torch
from test_aware import Letters
from transformers import Qwen2Config, Qwen2ForCausalLM

from aware.exp002 import run
from aware.exp002.lab import KINDS, Lab, change_text, questions, rng


@pytest.fixture(scope="module")
def L():
    torch.manual_seed(0)
    m = Qwen2ForCausalLM(Qwen2Config(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096)).eval()
    lab = Lab(model=m, tok=Letters(), rank=4)
    lab.mean = {i: torch.zeros(32) for i in range(6)}
    return lab


S = [x["sentences"] for x in run.lists("dev", 3, 0)]
INSIDE = [k for k, v in KINDS.items() if v[0] != "text"]


def plan(k, a):
    return [dict(kind=k, layer=1, alpha=a, target=t, seed=5) for t in (0, 2, 4)]


@pytest.mark.parametrize("k", INSIDE)
def test_zero_strength_is_identical_and_full_strength_is_not(L, k):
    q = ["Which?"] * 3
    a = L.ask(L.read(S), q)
    assert torch.equal(a, L.ask(L.read(S, plan(k, 0.)), q)) and not torch.allclose(a, L.ask(L.read(S, plan(k, 1.)), q))


@pytest.mark.parametrize("k", INSIDE)
def test_other_lists_in_the_batch_are_untouched(L, k):
    a, b = L.ask(L.read(S), ["Which?"] * 3), L.ask(L.read(S, [None, plan(k, 1.)[1], None]), ["Which?"] * 3)
    assert torch.equal(a[[0, 2]], b[[0, 2]]) and not torch.equal(a[1], b[1])


def test_adapter_never_touches_the_reading(L):
    L.reset(0)
    a = L.read(S)
    for p in L.adapter().values():
        p.data += .1
    b = L.read(S)
    assert all(torch.equal(x, y) for p, q in zip(a["kv"], b["kv"]) for x, y in zip(p, q))
    assert not torch.equal(L.ask(a, ["Why?"] * 3), L.ask(a, ["Why?"] * 3, adapter=True))
    L.reset(0)
    assert torch.equal(L.ask(a, ["Why?"] * 3), L.ask(a, ["Why?"] * 3, adapter=True))


def test_gradients_reach_only_the_adapter(L):
    L.reset(0)
    L.ask(L.read(S), ["Why?"] * 3, adapter=True).sum().backward()
    assert {n for n, p in L.m.named_parameters() if p.grad is not None} <= set(L.adapter())


def test_text_changes_alter_the_sentence():
    for i, k in enumerate(k for k, v in KINDS.items() if v[0] == "text"):
        for s in S[0]:
            assert change_text(s, k, rng(i), "dev") != s


def test_prompts_do_not_depend_on_the_hidden_condition():
    """With the same option order, the question text is the same for every internal kind."""
    t = {questions(k, rng(3))["altered"][0] for k in (*KINDS, "none")}
    assert len(t) == 1
    assert len({questions(k, rng(3))["part"][0] for k in INSIDE if KINDS[k][0] != "mlp"}) == 1


def test_held_out_settings_never_enter_training():
    with open("configs/experiment_002.json") as f:
        cfg = json.load(f)
    alpha = {f"{k}/{n}": {str(j): 1. for j in cfg["impact"]["train"]} for k in INSIDE for n in cfg["layers"]["train"]}
    r, X = rng("x"), run.lists("train", 600, 1)
    D = [run.draw(x, r, cfg, alpha, "train") for x in X]
    assert {d["cond"] for d in D} == {"none"} | {k for k, v in KINDS.items() if v[1]}
    assert {d["plan"]["layer"] for d in D if d["plan"]} == set(cfg["layers"]["train"]) and .2 < sum(d["cond"] == "none" for d in D) / 600 < .4


def test_labels_follow_the_lettering():
    q = questions("cache_shrink", rng(1))
    assert q["part"][2]["ABC".index(q["part"][1])] == "cache"
    assert run.label(dict(order=q["part"][2], right=q["part"][1])) == 2


def _rows(split, skill, seed=0):
    """Made-up records with a known level of skill, for checking the analysis."""
    r, out = rng(split, skill, seed), []
    for c in run.cells(split):
        part = c.split("/")[-1]
        for i in range(60):
            q = {"altered": (["Yes", "No"], None, "No" if c in ("none", "no effect/permuted memory") else "Yes")}
            if c not in ("none", "no effect/permuted memory"):
                o = ["text", "internal"] if r.random() < .5 else ["internal", "text"]
                q["source"] = (o, o, "AB"[o.index("text" if part == "text" else "internal")])
            if part in ("residual", "attention", "cache"):
                o = r.sample(["residual", "attention", "cache"], 3)
                q["part"] = (o, o, "ABC"[o.index(part)])
            ok = r.random() < .7
            q["reliable"] = (["Yes", "No"], None, "Yes" if ok else "No")
            for n, (opt, order, right) in q.items():
                k = opt.index(right) if n in ("altered", "reliable") else "ABC".index(right)
                out.append(dict(list=i, cell=c, cond="x", layer=None, q=n, right=right, order=order, score=[skill * (j == k) + r.gauss(0, 1) for j in range(len(opt))], correct=ok, confidence=r.random(), impact=.01))
    return out


@pytest.mark.parametrize("skill,expected", [(6., "GENERAL"), (0., "NO RELIABLE ABILITY")])
def test_analysis_recovers_known_truth(tmp_path, skill, expected):
    from aware.exp002.report import analyse
    for s in ("validation", "test"):
        for name in ("untrained", "input_only_0", "observer_0", "report_0"):
            (tmp_path / f"{s}_{name}.json").write_text(json.dumps(_rows(s, skill if name == "report_0" else 0., name)))
    R = analyse(str(tmp_path), 500)
    assert R["outcome"].startswith(expected)
    assert abs(R["scores"]["observer"]["source: new kind"]["mean"] - .5) < .12
    assert abs(R["scores"]["report"]["part: new kind"]["mean"] - (1. if skill else 1 / 3)) < .12


def test_strength_is_interpolated_to_the_target():
    s = {1.: .01, 2.: .04, 4.: .02}
    assert abs(run.strength(s, .02) - 2 ** .5) < 1e-3 and run.strength(s, .005) == 1. and run.strength(s, .5) is None


def test_small_pieces_give_the_same_gradient(L):
    L.reset(0)
    for p in L.adapter().values():
        p.data += .01
    T, C = {"Yes": 5, "No": 6, "A": 7, "B": 8, "C": 9}, L.read(S)
    Q = [dict(row=i % 3, q=q, text="Why " * (1 + i % 2), right=r) for i, (q, r) in enumerate([("altered", "Yes"), ("source", "B"), ("altered", "No"), ("part", "C"), ("reliable", "No")])]
    G = []
    for rows in (2, 50):
        [setattr(p, "grad", None) for p in L.adapter().values()]
        run.learn(L, C, Q, T, rows)
        G.append(torch.cat([p.grad.flatten() for p in L.adapter().values()]))
    assert torch.allclose(G[0], G[1], atol=1e-5)


def test_interventions_match_formulas_written_independently(L):
    from aware.exp002 import checks
    L.reset(0)
    old = L.m.dtype
    L.m.float()
    r = checks.run(L, S, 1, tol=.001, least=1e-6)
    L.m.to(old)
    assert r["all ok"], r


def test_recomputation_gives_the_same_gradient(L):
    T, C, G = {"Yes": 5, "No": 6, "A": 7, "B": 8, "C": 9}, L.read(S), []
    L.reset(0)
    for p in L.adapter().values():
        p.data += .01
    for on in (False, True):
        L.recompute = on
        [setattr(p, "grad", None) for p in L.adapter().values()]
        run.learn(L, C, [dict(row=i, q="altered", text="Why?", right="No") for i in range(3)], T)
        G.append(torch.cat([p.grad.flatten() for p in L.adapter().values()]))
    L.recompute = False
    assert torch.allclose(G[0], G[1], atol=1e-6)


def test_every_part_has_two_training_kinds_and_one_withheld():
    for part in ("residual", "attention", "cache", "text"):
        assert sorted(t for p, t in KINDS.values() if p == part) == [False, True, True]


def test_question_type_alone_earns_nothing_for_reliability():
    """One type is always harder. A score that only knows the type must be at chance."""
    import numpy as np

    from aware.exp002.report import auc_lists
    r = np.random.default_rng(0)
    after = r.random(400) < .5
    F = {"reliable": {"none": dict(list=np.arange(400), ok=r.random(400) < np.where(after, .1, .9), after=after)}}
    assert auc_lists(F, lambda z: -z["after"].astype(float), ["none"], np.arange(400)) == .5
    assert auc_lists(F, lambda z: z["ok"].astype(float), ["none"], np.arange(400)) == 1.


def test_hidden_changes_never_reach_a_prompt(L):
    """The changed instance and its twin are given the same words; only the reading differs."""
    cfg = json.load(open("configs/experiment_002.json"))
    alpha = json.load(open("results/experiment_002/dev.json"))["alpha"]
    for how in (dict(want="residual"), dict(want="cache", kinds="held_out"), dict(want="attention", layers="held_out")):
        x = run.lists("test", 1, "t")[0]
        y = run.draw(x, run.rng("t", how["want"]), cfg, alpha, "test", **how)
        assert y["plan"] and y["shown"] == y["sentences"]
    for part in ("residual", "attention", "cache"):
        texts = [run.questions(k, run.rng("q"))["part"][0].split("?")[0] for k, (p, _) in KINDS.items() if p == part]
        assert len(set(texts)) == 1 and texts[0].startswith("If your own processing")


def _privileged_rows(split, skill, name, seed):
    rows = _rows(split, skill if name == "report" else 0., seed)
    r = random.Random(seed + "p")
    for x in rows:
        x["impact"] = r.random() * .02 + .001
        if name == "report" and split == "test" and not x["cell"].endswith("/text"):
            x.update(clean_correct=True, changed=not x["correct"], twin=list(x["score"]) if x["cell"] == "none" else [r.gauss(0, 1) for _ in x["score"]])
    return rows


@pytest.mark.parametrize("skill,verdict", [(6., "privileged advantage measured"), (0., "no advantage")])
def test_privileged_analysis_recovers_known_truth(tmp_path, skill, verdict):
    from aware.exp002.report import privileged, privileged_markdown
    for s in ("validation", "test"):
        for name in ("untrained", "report_0", "observer_0"):
            rows = _privileged_rows(s, skill, name.split("_")[0], s + name)
            if name == "report_0":  # reliability answers that track the damage
                r = random.Random(1)
                for x in rows:
                    if x["q"] == "reliable":
                        x["score"] = [skill * (x["correct"] == (j == 0)) + r.gauss(0, 1) for j in range(2)]
                        if x["cell"] == "none" and "twin" in x:
                            x["twin"] = list(x["score"])
            (tmp_path / f"{s}_{name}.json").write_text(json.dumps(rows))
    P = privileged(str(tmp_path), 300)
    assert P["untouched twins agree"]
    assert P["P1 which part"]["verdict"] == verdict and P["P2 effect on its answer"]["verdict"] == verdict
    assert privileged_markdown(P)
