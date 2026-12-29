# Research roadmap

Progress reflects public evidence. Future tests are proposals until their protocols are frozen.

## Published

- [x] [Experiment 001](DISCUSSION_001.md) tested localisation after adding and removing signal.
- [x] [Experiment 002](REPORT_002.md) compared a trained adapter with an untouched twin and outside baselines. Two of six criteria passed.
- [x] [Stage 1 final results](mind-progress/stage1-final.md) cover all 52 runs. No candidate met the prediction threshold.

## AWARE-Mind follow-up

1. Investigate why Qwen fell back to keywords and where LLaVA misclassified questions. Repeat the benchmark on fresh prompts before selecting an interface. Keep the Standard seed 1 fallback labelled unvalidated.
2. Break down prediction errors by berry, time since the switch and evidence available before each meal. Compare against simple memory-based predictors on fresh worlds.
3. Test how well a core retains its first skill after learning another. Compare a memory-preservation method with the unchanged baseline under equal training budgets.
4. Freeze the next protocol before collecting new test results. Keep the Stage 1 thresholds and results intact. Direct tests of self-modelling remain a separate research question.

## Language-model experiments

Experiment 003 remains a pilot. Two diagnostic checks failed. The planned full run is on hold pending a redesigned test. The pilot did not score the main hypotheses.

- [ ] Reproduce 001 on a second dataset with a text-only oddity control. Report failures alongside successes.
- [ ] Preregister a stronger outside observer for 002 and compare it on unseen layers and intervention types.

## Longer-term agent studies

- [ ] Prepare reproducibility materials for independent review.
- [ ] Test whether the agent distinguishes internal memory or sensor changes from matched environmental changes. Include metadata-only and no-self-model controls.
- [ ] Evaluate any language interface separately so that its answers cannot be mistaken for the agent's own predictions.

## How to help

[Open an issue](https://github.com/CerealNose/AWARE/issues/new) with a specific control, replication result or data correction. For replications, include your commit, model, seed, command, hardware and observed metric. Remove private paths and credentials. See the [reproduction guide](REPRODUCE.md) and [contribution rules](../CONTRIBUTING.md).
