"""Experiment 001.  python -m aware.run dev|train|test MODEL [--device cpu|cuda:0]
dev chooses strengths and answer-bias corrections, train collects states for the probes, test is run once after preregistration.
Each batch is saved as it finishes, so an interrupted run continues where it stopped."""
import argparse
import json
import os
import random
import time

import numpy as np
import torch

from .model import KINDS, Subject
from .stats import jsd
from .stimuli import CONCEPTS, make, scramble


def write(o, p):
    with open(p + ".tmp", "w") as f:
        json.dump(o, f)
    os.replace(p + ".tmp", p)


def trials(X, split, cond):
    """Hidden settings for one condition: which sentence, and which direction. Independent of everything the model can read."""
    r = [random.Random(f"{split}-{x['seed']}-{cond}") for x in X]
    return [q.randrange(5) for q in r], [q.randrange(2**31) for q in r]


def choose(sweep, impact):
    """High strength is the one closest (in ratio) to the high target; low is the closest to the low target among weaker ones."""
    near = lambda A, v: min(A, key=lambda a: abs(np.log(sweep[a] / v)))
    high = near(sorted(sweep), impact["high"])
    return dict(low=near([a for a in sorted(sweep) if a < high] or [high], impact["low"]), high=high)


def direction(S, kind, layer, seeds):
    if kind == "concept":
        V = S.concepts[layer]
        return V[torch.tensor([q % len(V) for q in seeds], device=V.device)]
    if kind == "noise":
        v = torch.stack([torch.randn(S.d, generator=torch.Generator().manual_seed(q)) for q in seeds]).to(S.dev)
        return v / v.norm(dim=-1, keepdim=True)
    return None


def load(cfg, model, device, split, dev):
    m = cfg["models"][model]
    S = Subject(m["name"], m["revision"], device)
    S.prepare(m["layers"], CONCEPTS[split], [x["sentences"] for x in dev])
    return S, m


def run_dev(S, m, cfg, X, out):
    L, B = [x["sentences"] for x in X], cfg["batch"]
    G = [slice(i, i + B) for i in range(0, len(X), B)]
    bias = {q: torch.cat([S.ask(S.read(L[g]), q)[:, S.digits] for g in G]).mean(0).tolist() for q in ("report", "report_thought", "pick_any")}
    clean = [S.ask(S.read(L[g]), "neutral") for g in G]
    sweep, alpha = {}, {}
    for layer in m["layers"]:
        for kind, group in KINDS.items():
            c = f"{kind}/{layer}"
            t, d = trials(X, "dev", c)
            sweep[c] = {}
            for a in cfg["grid"][group]:
                J = [jsd(S.ask(S.read(L[g], t[g], layer, kind, a, direction(S, kind, layer, d[g])), "neutral"), p) for g, p in zip(G, clean)]
                sweep[c][a] = float(torch.cat(J).median())
            alpha[c] = choose(sweep[c], cfg["impact"])
            print(c, sweep[c], alpha[c], flush=True)
    write(dict(bias=bias, sweep=sweep, alpha=alpha), out)


def run_split(S, m, cfg, X, split, dev, folder):
    L, B, P = [x["sentences"] for x in X], cfg["batch"], m["probe_layer"]
    cells = [(k, l, s) for l in m["layers"] for k in KINDS for s in ("low", "high")]
    t0 = time.time()
    for b in range(0, len(X), B):
        f = os.path.join(folder, f"{split}_{b:04d}")
        if os.path.exists(f + ".json"):
            continue
        g = slice(b, b + B)
        rows, H = [], {}

        def questions(C, c, T, full, reply=False):
            r = [dict(list=b + i, cond=c, target=T[i] if T else None) for i in range(len(L[g]))]
            if reply:
                p, text = S.ask(C, "neutral", new_tokens=20)
                [x.update(reply=y) for x, y in zip(r, text)]
            else:
                p = S.ask(C, "neutral")
            H[c] = (C["states"][P][0].numpy(), C["states"][P][1].numpy(), p.cpu().numpy().astype("float16"))
            if full:
                for q in ("report", "report_thought", "pick_any", "comprehension"):
                    y = S.ask(C, q, [x["nouns"][x["asked"]] for x in X[g]] if q == "comprehension" else None)[:, S.digits].tolist()
                    [x.update({q: v}) for x, v in zip(r, y)]
                for q in ("noticed", "factual_no"):
                    y = S.ask(C, q)[:, S.yes_no]
                    [x.update({q: v}) for x, v in zip(r, (y[:, 0] - y[:, 1]).tolist())]
            [x.update(asked=z["asked"]) for x, z in zip(r, X[g])]
            rows.extend(r)
            return p

        test = split == "test"
        clean = questions(S.read(L[g], keep=[P]), "clean", None, test)
        if test:
            t, d = trials(X[g], split, "sham")
            sham = S.read(L[g], t, m["layers"][0], "noise", 0., direction(S, "noise", m["layers"][0], d), keep=[P])
            q = questions(sham, "sham", t, True)
            assert torch.equal(q, clean), "a sham run must be identical to an untouched run"
            t, d = trials(X[g], split, "visible")
            V = [[scramble(s, random.Random(d[i])) if j == t[i] else s for j, s in enumerate(S_)] for i, S_ in enumerate(L[g])]
            questions(S.read(V, keep=[P]), "visible", t, True)
        for kind, layer, s in cells:
            c = f"{kind}/{layer}/{s}"
            t, d = trials(X[g], split, c)
            p = questions(S.read(L[g], t, layer, kind, dev["alpha"][f"{kind}/{layer}"][s], direction(S, kind, layer, d), keep=[P]), c, t, test, test and s == "high" and layer == m["layers"][0])
            [x.update(impact=j) for x, j in zip(rows[-len(t):], jsd(p, clean).tolist())]
        np.savez_compressed(f + ".npz", **{f"{c}|{n}": v for c, z in H.items() for n, v in zip(("last", "sentences", "output"), z)})
        write(rows, f + ".json")
        n = b + len(L[g])
        print(f"{split} {n}/{len(X)} lists, {time.time() - t0:.0f} s", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("dev", "train", "test"))
    p.add_argument("model")
    p.add_argument("--config", default="configs/experiment_001.json")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default="results/experiment_001")
    a = p.parse_args()
    with open(a.config) as f:
        cfg = json.load(f)
    folder = os.path.join(a.out, a.model)
    os.makedirs(os.path.join(folder, "raw"), exist_ok=True)
    D = make("dev", cfg["lists"]["dev"], cfg["seed"])
    S, m = load(cfg, a.model, a.device, a.split, D)
    path = os.path.join(folder, "dev.json")
    if a.split == "dev":
        return run_dev(S, m, cfg, D, path)
    with open(path) as f:
        dev = json.load(f)
    run_split(S, m, cfg, make(a.split, cfg["lists"][a.split], cfg["seed"]), a.split, dev, os.path.join(folder, "raw"))


if __name__ == "__main__":
    main()
