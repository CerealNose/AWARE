# Research roadmap

Progress reflects public evidence. Future tests are proposals until their protocols are frozen.

## Published

- [x] [Experiment 001](DISCUSSION_001.md) tested localisation after adding and removing signal.
- [x] [Experiment 002](REPORT_002.md) compared a trained adapter with an untouched twin and outside baselines. Two of six criteria passed.
- [x] [Stage 1 final results](mind-progress/stage1-final.md) cover all 52 runs. No candidate met the prediction threshold.

## Stage 1b · Balanced passed all required checks

The fixed selection rule chose Balanced (B), seed 11. B reached 85.3% balanced meal prediction accuracy (95% interval 83.5–87.1%). Standard (A) reached 78.8% (77.4–80.2%) and missed the 80% threshold. The last-meal rule scored 80.5% on the same lives.

[Final report](mind-progress/stage1b-final.md) · [Read the fixed protocol](https://github.com/CerealNose/AWARE/blob/ecc383656229a782cbe7781ad64516ae2c2dc0a3/docs/mind/STAGE1B.md) · [View the configuration](https://github.com/CerealNose/AWARE/blob/ecc383656229a782cbe7781ad64516ae2c2dc0a3/configs/mind_stage1b.json) · [Stage 1b on the website](https://cerealnose.github.io/AWARE/#stage1b)

## Stage 3a · Completed

All six checks passed. First-meal accuracy was 85.2% with the correct place record, 49.4% with an empty store and 49.3% with shuffled records. A separate scoring implementation checked 215 figures. The restart test reproduced the measured results exactly.

[Results and verification](https://cerealnose.github.io/AWARE/#stage3a) · [Protocol](https://github.com/CerealNose/AWARE/blob/b20d4da5c7227fc7dd831307facb1034d2631399/docs/mind/STAGE3.md) · [Data](mind-progress/data/stage3a-final.csv)

## Semantic memory and forgetting

Stage 3a showed that a record of past meals can guide the first choice on a return visit to a named place. Two questions remain open in Stage 3.

- **Semantic memory.** Can the agent learn a general rule from experiences across places? One proposed test is to give it a new location with no meal history and measure whether a pattern learned elsewhere helps it choose.
- **Forgetting after new learning (H8).** Can the agent learn a second skill and still perform the first? A proposed test would score the original skill before and after training on mirrored movements, then compare ways of preserving it under equal training budgets.

[Stage 3a results](https://github.com/CerealNose/AWARE/blob/9163a52b4a7e581a5f37007ca8bfede3fe4fe656/docs/mind/RESULTS_3.md) · [Scored runs](https://github.com/CerealNose/AWARE/tree/9163a52b4a7e581a5f37007ca8bfede3fe4fe656/results/mind_stage3) · [Verification record](https://github.com/CerealNose/AWARE/blob/9163a52b4a7e581a5f37007ca8bfede3fe4fe656/results/mind_stage3/verify.json) · [Research roadmap](https://github.com/CerealNose/AWARE/blob/artificial-mind/docs/mind/ROADMAP.md)

## Other proposed memory tests

The proposed next test would limit the number of records the agent can keep. Compare keeping the newest meal with retaining several meals when records conflict or go stale. Measure first-meal accuracy, energy and how quickly the agent recovers after a rule change.

A separate test could remove the place identifier to see whether the agent can recognise a location from its observations. Stage 3a supplied that identifier and allowed unlimited storage.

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
