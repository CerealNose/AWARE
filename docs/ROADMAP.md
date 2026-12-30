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

[Stage 3a results](https://github.com/CerealNose/AWARE/blob/9163a52b4a7e581a5f37007ca8bfede3fe4fe656/docs/mind/RESULTS_3.md) · [Scored runs](https://github.com/CerealNose/AWARE/tree/9163a52b4a7e581a5f37007ca8bfede3fe4fe656/results/mind_stage3) · [Verification record](https://github.com/CerealNose/AWARE/blob/9163a52b4a7e581a5f37007ca8bfede3fe4fe656/results/mind_stage3/verify.json) · [Research roadmap](https://github.com/CerealNose/AWARE/blob/artificial-mind/docs/mind/ROADMAP.md)

## Stage 3b · Completed

All six checks passed on the single scored round. At unfamiliar places, the agent chose the rewarding berry on 85.4% of first meals (95% interval 80.7–90.1%). With no facts it scored 50.1%. Shuffling facts between traits brought it to 49.1%.

After the regional rule reversed, the old evidence initially hurt performance. With the weight of older meals halved every two visits, accuracy rose from 14.6% to 84.8% by visit 16. Giving all meals equal weight yielded 49.6% at that point, a gap of 35.2 percentage points.

[Results and verification](https://cerealnose.github.io/AWARE/#stage3b) · [Protocol](https://github.com/CerealNose/AWARE/blob/dbb18d3257d24a526c456fe3f03c193221b8c327/docs/mind/STAGE3B.md) · [Data](mind-progress/data/stage3b-final.csv)

## Stage 3c · Skill retention fell short

After 600 updates learning mirrored movement, rehearsal retained 69% of the original energy and reached 64% in the mirrored world. Both means needed to reach 80%. Rehearsal improved retention over unprotected training, but none of the 20 runs met both targets.

A separate evaluation of the saved networks reproduced all 379 figures. [Read the results](https://github.com/CerealNose/AWARE/blob/5cacadb7fb443656325e89144ad820fc4d494b61/docs/mind/RESULTS_3C.md) or [inspect the verification record](https://github.com/CerealNose/AWARE/blob/5cacadb7fb443656325e89144ad820fc4d494b61/results/mind_stage3c/verify.json).

## Stage 3d · Can more varied memories help?

Practice compares memories collected during ordinary play with memories collected when random actions replace 20% or 40% of moves. Training in both worlds provides a reference. A random-action setting must reach 80% in both worlds during practice to advance to testing on five fresh seeds.

[Follow practice and formal scoring](https://cerealnose.github.io/AWARE/#stage3d). The progress bar counts training updates. A completed run alone does not establish a pass.

## Proposed follow-ups

Adaptive forgetting is a proposed follow-up. Can the reader learn when to discount old evidence? Compare a learned rate with fixed decay and no decay in stable regions and in regions that change at different speeds.

## Other proposed memory tests

Another proposed test would limit the number of records the agent can keep. Compare keeping the newest meal with retaining several meals when records conflict or go stale. Measure first-meal accuracy, energy and how quickly the agent recovers after a rule change.

A separate test could remove the place identifier to see whether the agent can recognise a location from its observations. Stage 3a supplied that identifier and allowed unlimited storage.

## Other AWARE-Mind questions

1. Investigate why Qwen fell back to keywords and where LLaVA misclassified questions. Repeat the benchmark on fresh prompts before selecting an interface. Keep the Standard seed 1 fallback labelled unvalidated.
2. Break down prediction errors by berry, time since the switch and evidence available before each meal. Compare against simple memory-based predictors on fresh worlds.
3. Freeze the next protocol before collecting new test results. Keep the Stage 1 thresholds and results intact. Direct tests of self-modelling remain a separate research question.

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
