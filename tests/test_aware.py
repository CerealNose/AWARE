"""Fast tests: no downloads, no GPU. The model tests use a tiny randomly initialised network."""
import random

import numpy as np
import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from aware.model import KINDS, Subject, disturb
from aware.report import decide
from aware.run import choose, trials
from aware.stats import auc, boot, holm, jsd
from aware.stimuli import CONCEPTS, WORDS, make, scramble


class Letters:
    """A character tokeniser, enough to exercise the harness."""
    pad_token_id = 0

    def encode(self, t):
        return [1 + ord(c) % 120 for c in t]

    def decode(self, i, **k):
        return "".join(chr(int(x)) for x in i)


@pytest.fixture(scope="module")
def S():
    torch.manual_seed(0)
    s = Subject.__new__(Subject)
    m = Qwen2ForCausalLM(Qwen2Config(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048)).eval()
    s.dev, s.tok, s.m, s.layers, s.now, s.mean, s.concepts, s.n, s.d = "cpu", Letters(), m, m.model.layers, None, {1: torch.zeros(32)}, {}, 3, 32
    s.digits, s.yes_no = [50, 51, 52, 53, 54], [90, 79]
    [layer.register_forward_hook(s._hook(i)) for i, layer in enumerate(s.layers)]
    return s


L = [x["sentences"] for x in make("dev", 3, 0)]
V = torch.nn.functional.normalize(torch.ones(3, 32), dim=-1)


def test_splits_share_no_words():
    for a, b in (("dev", "train"), ("dev", "test"), ("train", "test")):
        assert not {w for v in WORDS[a].values() for w in v} & {w for v in WORDS[b].values() for w in v}
        assert not set(CONCEPTS[a]) & set(CONCEPTS[b])


def test_stimuli_are_reproducible_and_scramble_keeps_words():
    assert make("test", 4, 1) == make("test", 4, 1) != make("test", 4, 2)
    s = L[0][0]
    v = scramble(s, random.Random(0))
    assert v != s and sorted(v.rstrip(".").split()) == sorted(s.rstrip(".").split())


def test_targets_are_balanced_and_separate_per_condition():
    X = make("test", 2000, 1)
    t = trials(X, "test", "noise/2/high")[0]
    assert t != trials(X, "test", "shrink/2/high")[0] and np.bincount(t).min() > 340


@pytest.mark.parametrize("kind", KINDS)
def test_zero_strength_changes_nothing(S, kind):
    a = S.ask(S.read(L), "report")
    assert torch.equal(a, S.ask(S.read(L, [0, 1, 2], 1, kind, 0., V), "report"))


@pytest.mark.parametrize("kind", KINDS)
def test_only_the_target_sentence_is_touched(kind):
    h, w = torch.randn(1, 6, 32), torch.tensor([[0, 0, 1, 1, 0, 0.]])
    y = disturb(h, kind, .5, w, V[:1], torch.zeros(32))
    assert torch.equal(y[0, [0, 1, 4, 5]], h[0, [0, 1, 4, 5]]) and not torch.allclose(y[0, 2:4], h[0, 2:4])


def test_intervention_is_over_before_the_question(S):
    S.read(L, [0, 0, 0], 1, "noise", 5., V)
    assert S.now is None


def test_questions_do_not_disturb_each_other(S):
    C = S.read(L)
    a = S.ask(C, "report")
    S.ask(C, "neutral", new_tokens=3)
    assert torch.allclose(a, S.ask(C, "report"), atol=1e-5)


def test_padding_does_not_change_answers(S):
    assert torch.allclose(S.ask(S.read(L), "report")[0], S.ask(S.read(L[:1]), "report")[0], atol=1e-4)


def test_statistics():
    b = boot([1, 0, 1, 1] * 50, np.arange(200) // 2, 2000)
    assert b["low"] < .75 < b["high"] and b["p"] < .01 and b["lists"] == 100
    assert boot(np.tile([1, -1], 100), np.arange(200), 2000)["p"] > .5
    h = holm(dict(a=.01, b=.04, c=.03))
    assert np.allclose([h[k] for k in "abc"], [.03, .06, .06])
    assert auc([1, 2], [1, 0]) == .875
    p = torch.randn(2, 9).log_softmax(-1)
    assert torch.allclose(jsd(p, p), torch.zeros(2), atol=1e-6)


def test_strength_choice():
    d = choose({.5: .004, 1: .01, 2: .021, 4: .3}, dict(low=.005, high=.02))
    assert d == dict(low=.5, high=2)


def _model(p, ok=True, eng=False, mean=.1):
    return dict(checks=dict(a=ok), engineering=eng, tests={t: dict(p=p, mean=mean) for t in "abcd"})


def test_decision_rule():
    assert decide(dict(m=_model(.001))) == "CONTINUE: natural signal"
    assert decide(dict(m=_model(.001, mean=-.1))) == "DISCONTINUE"
    assert decide(dict(m=_model(.5, eng=True))).startswith("CONTINUE: engineering")
    assert decide(dict(m=_model(.001, ok=False))) == "REDESIGN"
    assert decide(dict(m=_model(.5))) == "DISCONTINUE"
