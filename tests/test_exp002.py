"""Fast tests of Experiment 002 on a tiny random network."""
import json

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
    q = questions("cache_noise", rng(1))
    assert q["part"][2]["ABC".index(q["part"][1])] == "cache"
    assert run.label(dict(order=q["part"][2], right=q["part"][1])) == 2
