"""Speed and memory of one training step, one change at a time:  python -m aware.exp002.bench [--device cuda:0]
Each variant runs in its own process, on the same examples, and is compared with the reference gradient."""
import argparse
import json
import os
import subprocess
import sys
import time

import torch

from ..monitor import Monitor, processes
from .lab import Lab
from .run import batch, ids, learn, limit_memory, prepare

VARIANTS = {  # rows per piece, recompute, base precision, memory limit
    "reference: 16-bit, pieces of 24": (24, False, "bf16", False),
    "whole batch at once": (999, False, "bf16", False),
    "whole batch, memory limit on": (999, False, "bf16", True),
    "pieces of 48": (48, False, "bf16", False),
    "pieces of 12": (12, False, "bf16", False),
    "whole batch, gradient checkpointing": (999, True, "bf16", False),
    "pieces of 24, gradient checkpointing": (24, True, "bf16", False),
    "pieces of 24, 32-bit base model": (24, False, "fp32", False),
}


def one(name, a):
    with open(a.config) as f:
        cfg = json.load(f)
    with open(os.path.join(a.out, "dev.json")) as f:
        D = json.load(f)
    rows, again, kind, cap = VARIANTS[name]
    allowed = limit_memory(a.device) if cap else None
    L = Lab(**cfg["model"], device=a.device, rank=cfg["rank"])
    if kind == "fp32":
        for n, p in L.m.named_parameters():
            if not n.endswith((".a", ".b")):
                p.data = p.data.float()
    L.recompute = again
    L.mean = {int(l): torch.tensor(v, device=a.device) for l, v in D["mean"].items()}
    T, M, sync = ids(L), Monitor(), (torch.cuda.synchronize if a.device != "cpu" else lambda: None)
    for n, p in L.adapter().items():  # a small fixed adapter, so that gradients of both halves are non-zero
        if n.endswith(".b"):
            p.data = torch.randn(p.shape, generator=torch.Generator().manual_seed(1)).to(p) * 1e-3
    M.start()
    t, parts, g, steps = time.time(), dict(prepare=0., learn=0.), None, 0
    try:
        while steps < a.steps + 2 and time.time() - t < a.seconds:
            sync()
            t0 = time.time()
            X, r = batch(L, cfg, D["alpha"], steps, "bench")
            _, see, Q, _, _ = prepare(L, X, r, "train", "report", T)
            sync()
            t1 = time.time()
            learn(L, see, Q, T, rows)
            sync()
            if steps == 0:
                g = torch.cat([p.grad.flatten() for p in L.adapter().values()]).cpu()
            [setattr(p, "grad", None) for p in L.adapter().values()]
            if steps >= 2:
                parts["prepare"] += t1 - t0
                parts["learn"] += time.time() - t1
            steps += 1
        n = max(1, steps - 2)
        R = dict(steps=steps - 2, seconds_per_step=round(sum(parts.values()) / n, 3) if steps > 2 else None, prepare=round(parts["prepare"] / n, 3), learn=round(parts["learn"] / n, 3))
    except torch.cuda.OutOfMemoryError:
        R = dict(steps=steps, error="out of memory (stopped cleanly)")
    if a.device != "cpu":
        R.update(peak_allocated_mb=round(torch.cuda.max_memory_allocated() / 2**20), peak_reserved_mb=round(torch.cuda.max_memory_reserved() / 2**20))
    R.update(allowed_gib=allowed, **M.stop())
    if g is not None:
        torch.save(g, os.path.join(a.out, "bench_gradient.tmp.pt"))
    with open(os.path.join(a.out, "bench_one.tmp.json"), "w") as f:
        json.dump(R, f)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--config", default="configs/experiment_002.json")
    p.add_argument("--out", default="results/experiment_002")
    p.add_argument("--steps", type=int, default=6)
    p.add_argument("--seconds", type=float, default=60)
    p.add_argument("--one")
    a = p.parse_args()
    if a.one:
        return one(a.one, a)
    R, ref, tmp, gr = dict(others_before=processes(), variants={}), None, os.path.join(a.out, "bench_one.tmp.json"), os.path.join(a.out, "bench_gradient.tmp.pt")
    for v in VARIANTS:
        for f in (tmp, gr):
            if os.path.exists(f):
                os.remove(f)
        try:
            subprocess.run([sys.executable, "-W", "ignore", "-m", "aware.exp002.bench", "--one", v, "--device", a.device, "--config", a.config, "--out", a.out, "--steps", str(a.steps), "--seconds", str(a.seconds)], timeout=a.seconds * 4 + 120)
        except subprocess.TimeoutExpired:
            pass
        x = dict(error="no result within the time allowed")
        if os.path.exists(tmp):
            with open(tmp) as f:
                x = json.load(f)
        if os.path.exists(gr):
            g = torch.load(gr, weights_only=True).float()
            ref = g if ref is None else ref
            x["gradient_agreement"] = round(float(torch.nn.functional.cosine_similarity(g, ref, 0)), 5)
        R["variants"][v] = x
        print(v, x, flush=True)
        with open(os.path.join(a.out, "bench.json"), "w") as f:
            json.dump(R, f, indent=1)
    for f in (tmp, gr):
        if os.path.exists(f):
            os.remove(f)


if __name__ == "__main__":
    main()
