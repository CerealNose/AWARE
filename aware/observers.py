"""Text observers:  python -m aware.observers SUBJECT_MODEL OBSERVER_MODEL.  An untouched model reads the list and the disturbed model's reply, then names the sentence."""
import argparse
import json
import os

from . import model as M
from .report import load, table
from .run import write
from .stimuli import make


def main():
    p = argparse.ArgumentParser()
    p.add_argument("subject")
    p.add_argument("observer")
    p.add_argument("--config", default="configs/experiment_001.json")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default="results/experiment_001")
    a = p.parse_args()
    with open(a.config) as f:
        cfg = json.load(f)
    X, D = make("test", cfg["lists"]["test"], cfg["seed"]), make("dev", cfg["lists"]["dev"], cfg["seed"])
    T = table(load(os.path.join(a.out, a.subject), "test")[0])
    m, B = cfg["models"][a.observer], cfg["batch"]
    S = M.Subject(m["name"], m["revision"], a.device)
    ask = "Another assistant read this list while its internal processing of exactly one sentence was disturbed. It then described the list like this: {noun}\nWhich sentence was disturbed? Reply with its number."
    M.QUESTIONS["observe"] = (ask, "Sentence ")

    def scores(lists, replies):
        return [y for b in range(0, len(lists), B) for y in S.ask(S.read([x["sentences"] for x in lists[b:b + B]]), "observe", replies[b:b + B])[:, S.digits].tolist()]

    neutral = [r for b in range(0, len(D), B) for r in S.ask(S.read([x["sentences"] for x in D[b:b + B]]), "neutral", new_tokens=20)[1]]
    bias = [sum(c) / len(D) for c in zip(*scores(D, neutral))]
    path = os.path.join(a.out, a.subject, "observers.json")
    O = {}
    if os.path.exists(path):
        with open(path) as f:
            O = json.load(f)
    O["read by " + a.observer] = {c: [max(range(5), key=lambda i: y[i] - bias[i]) for y in scores(X, [r["reply"] for r in v])] for c, v in T.items() if "reply" in v[0]}
    write(O, path)


if __name__ == "__main__":
    main()
