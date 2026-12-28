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
