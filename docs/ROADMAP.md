# Research roadmap

Progress reflects public evidence. Future tests are proposals until their protocols are frozen.

## Published

- [x] [Experiment 001](DISCUSSION_001.md) tested localisation after adding and removing signal.
- [x] [Experiment 002](REPORT_002.md) compared a trained adapter with an untouched twin and outside baselines. Two of six criteria passed.
- [x] [Stage 1 final results](mind-progress/stage1-final.md) cover all 52 runs. No candidate met the prediction threshold.

## Stage 1b · Final prediction attempt on this valley

**Stage 1b · Protocol published, training pending.** Can equal weighting of harmful and good meals improve prediction? Longer Standard runs reached 79.4%, 77.2% and 79.6%. The target remains 80%. A [rule-informed observer](https://github.com/CerealNose/AWARE/blob/ecc383656229a782cbe7781ad64516ae2c2dc0a3/results/mind_stage1/prediction_ceiling.txt) reached 87.3% on the earlier test.

[Read the fixed protocol](https://github.com/CerealNose/AWARE/blob/ecc383656229a782cbe7781ad64516ae2c2dc0a3/docs/mind/STAGE1B.md) · [View the configuration](https://github.com/CerealNose/AWARE/blob/ecc383656229a782cbe7781ad64516ae2c2dc0a3/configs/mind_stage1b.json) · [Stage 1b on the website](https://cerealnose.github.io/AWARE/#stage1b)

Run Standard (A) and Standard with balanced meal weights (B) for 600 updates each on seeds 11–15. Test on 1,024 fresh lives per test. If either version passes the prediction gate, run five no-memory controls to check full validation. Otherwise stop after ten runs. No further tuning on this valley.

Compare ranking (AUC), probability error (Brier score), energy and adaptation to distinguish better predictions from a greater tendency to predict harm. The 80.7% simple rule is a reference. Neither beating it nor improving AUC is an additional pass condition. Independently verify the results before publication.

Next implementation checks include testing that the default training path stays identical and independently verifying scoring. Persistent memory is outside Stage 1b.

## Other AWARE-Mind questions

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
