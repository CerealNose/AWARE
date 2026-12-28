"""POST-BUDGET evaluation of report seed 1:  python -m aware.exp002.posthoc_seed1

Not part of the preregistered run. That run stopped at its 120-minute limit after seed 1 had been trained and
before it was scored on the test lists. This scores the saved checkpoint with the frozen evaluation code.
No training. Its own 15-minute limit. Output goes to a separate folder; nothing from the run is changed."""
import hashlib
import json
import os
import time

import numpy as np
import torch

from .lab import Lab
from .run import Clock, evaluate, frozen, gpu, limit_memory

RUN, OUT, MINUTES = "results/experiment_002", "results/experiment_002_post_budget", 15


def main(device="cuda:0"):
    with open("docs/FROZEN_002.json") as f:
        if json.load(f) != frozen():
            raise SystemExit("files differ from the frozen ones")
    with open("configs/experiment_002.json") as f:
        cfg = json.load(f)
    with open(os.path.join(RUN, "dev.json")) as f:
        D = json.load(f)
    os.makedirs(OUT, exist_ok=True)
    clock = Clock(os.path.join(OUT, "clock.json"), MINUTES)

    def say(t):
        t = time.strftime("%H:%M:%S ") + t
        print(t, flush=True)
        with open(os.path.join(OUT, "log.txt"), "a", encoding="utf-8") as log:
            log.write(t + "\n")

    weights = os.path.join(RUN, "report_1.pt")
    with open(weights, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    say(f"POST-BUDGET evaluation, no training, limit {MINUTES} min; frozen files verified")
    say(f"checkpoint report_1.pt sha256 {digest}")
    say(f"{torch.cuda.get_device_name(device)}, torch {torch.__version__}, memory allowed {limit_memory(device)} GiB")
    L = Lab(**cfg["model"], device=device, rank=cfg["rank"])
    L.mean = {int(k): torch.tensor(v, device=device) for k, v in D["mean"].items()}
    saved = torch.load(weights, map_location=device, weights_only=True)
    [p.data.copy_(saved[n]) for n, p in L.adapter().items()]
    clock.tick()
    evaluate(L, cfg, D["alpha"], "test", "report", True, os.path.join(OUT, "test_report_1.json"), clock)
    clock.tick()
    say(f"finished, {gpu(device)}, used {clock.used / 60:.1f} min")


if __name__ == "__main__":
    np.random.seed(0)
    main()
