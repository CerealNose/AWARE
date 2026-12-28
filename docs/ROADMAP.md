# Research roadmap

Progress reflects public evidence. Future tests are proposals until their protocols are frozen.

## Published

- [x] [Experiment 001](DISCUSSION_001.md) tested localisation after adding and removing signal.
- [x] [Experiment 002](REPORT_002.md) compared a trained adapter with an untouched twin and outside baselines. Two of six criteria passed.
- [x] [Stage 1 interim observations](mind-progress/stage1-supplement.md) cover 20 agent evaluations. The complete validation programme remains open.

## Next evidence needed

- [ ] Reproduce 001 on a second dataset with a text-only oddity control. Report failures alongside successes.
- [ ] Preregister a stronger outside observer for 002 and compare it on unseen layers and intervention types.
- [ ] Release agent variant definitions, thresholds, implementation and complete per-run records where possible. Document missing and failed runs.
- [ ] Compare matched interaction budgets, fresh seeds and unseen worlds. Report seed variability, forgetting and leakage checks.
- [ ] Test whether the agent distinguishes internal memory or sensor changes from matched environmental changes. Include metadata-only and no-self-model controls.
- [ ] Evaluate any language interface separately so that its answers cannot be mistaken for the agent's own predictions.

## How to help

[Open an issue](https://github.com/CerealNose/AWARE/issues/new) with a specific control, replication result or data correction. For replications, include your commit, model, seed, command, hardware and observed metric. Remove private paths and credentials. See the [reproduction guide](REPRODUCE.md) and [contribution rules](../CONTRIBUTING.md).
