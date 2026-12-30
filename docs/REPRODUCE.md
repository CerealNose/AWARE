# Reproduce experiment 001

Python 3.12 or later. A GPU is optional. The two models need about 5 GB of disk.

```
pip install -e .[dev]
pytest -q
```

For each model (`qwen2.5-0.5b`, `qwen2.5-1.5b`):

```
python -m aware.run dev MODEL
python -m aware.run train MODEL
python -m aware.run test MODEL
python -m aware.observers MODEL qwen2.5-0.5b
python -m aware.observers MODEL qwen2.5-1.5b
```

Then `python -m aware.report`. Add `--device cuda:0` to use a GPU. An interrupted run continues from its last finished batch of 20 lists. Use `--out` to write to a new folder and keep the published results intact.

The published run used a 2-core CPU, bfloat16 weights, PyTorch 2.16 and Transformers 5.27. Another processor or GPU rounds differently, so individual answers can change. Compare intervals, not single trials.

The recorded activations are not in the repository because of their size. `aware.report` needs them, so rebuild them with the `train` and `test` commands. Every model answer is kept in `results/experiment_001/*/raw/*.json`.

# Reproduce experiment 002

A GPU with 12 GB is needed for the timing used here. The published run used an RTX 3060.

```
python -m aware.exp002.run all
python -m aware.exp002.report
```

`all` refuses to start if any file listed in `docs/FROZEN_002.json` differs from the frozen version (tag `prereg-002-frozen`). The run stops at the time limit in `configs/experiment_002.json`, counting all earlier stages. The published run reached it after report seed 1 had trained and before that seed was scored on the test lists. Run `report` on a copy of `results/experiment_002` to leave the published tables intact.

The post-budget scoring of seed 1 and the seed comparison (both added after the preregistration, not part of it):

```
python -m aware.exp002.posthoc_seed1
python -m aware.exp002.posthoc_compare
```

The first needs `report_1.pt`, which training produces. Adapter weights and saved activations are not in the repository.

# Recalculate Stage 3c energy scores

The agent records live on the research branch. Run this Python snippet from the root of a Git clone of AWARE. It reads the published revision directly, so you can leave your working branch and files in place. If Git cannot find the revision, run `git fetch origin artificial-mind` first.

```python
import json
import statistics
import subprocess

revision = "5cacadb7fb443656325e89144ad820fc4d494b61"
for method in ("none", "rehearsal", "penalty", "penalty_added"):
    scores = []
    for seed in range(11, 16):
        path = f"results/mind_stage3c/{method}_{seed}.json"
        run = json.loads(subprocess.check_output(["git", "show", f"{revision}:{path}"]))
        baseline = run["before"]["first"]["energy"]
        scores.append([run["end"][world]["energy"] / baseline for world in ("first", "mirrored")])
    kept, mirrored = map(statistics.mean, zip(*scores))
    print(method, f"{kept:.0%}", f"{mirrored:.0%}")
```

The columns show original energy retained and mirrored energy earned. Divide by each seed’s starting energy before averaging. Expect 0% and 95% without protection, 69% and 64% with rehearsal, 77% and 0% for penalty 400, and 89% and 0% for penalty 40.

This calculation checks the published means. Repeating the [network evaluation](https://github.com/CerealNose/AWARE/blob/5cacadb7fb443656325e89144ad820fc4d494b61/tools/verify_stage3c.py) also requires saved weights, which are excluded from the repository. See the [full results](https://github.com/CerealNose/AWARE/blob/5cacadb7fb443656325e89144ad820fc4d494b61/docs/mind/RESULTS_3C.md) for intervals and pass rules.
