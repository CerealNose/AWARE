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
