# Research report: experiment 002, causal self-monitoring

## Question

When something is changed inside a language model while it reads, can the model report it, say which part was changed, and tell that from a change in its text? Does the changed model have an advantage over outside rivals?

## Method, in brief

Qwen2.5-1.5B-Instruct with frozen weights. A rank-8 adapter is trained to answer questions about hidden changes, then tested on 200 new lists, including kinds, layers, strengths and one part it never trained on. Hypotheses, tests and pass rules were frozen before any validation or test data existed: [preregistration](PREREGISTRATION_002.md), git tag `prereg-002-frozen`. Checks of the interventions came first: [diagnostics](DIAGNOSTICS_002.md).

## Preregistered result

**Trained kinds only.** S1, S2, S4 and P2 failed. S3 and P1 passed. Full tables: [RESULTS.md](../results/experiment_002/RESULTS.md).

## Second seed (post-budget)

The run stopped at its 120-minute limit after report seed 1 had been trained and before it was scored on the test lists. It was scored afterwards from the saved checkpoint (4.4 minutes on the GPU, limit 15, no training). Seed 1 gives the same pass or fail on all six tests. [Comparison](../results/experiment_002_post_budget/COMPARISON.md).

| Test | Seed 0 | Seed 1 | Result in both |
|---|---|---|---|
| S1 changed or not (needed lower limit above 70) | 69.0 [66.8, 71.2] | 70.5 [68.2, 72.8] | fail |
| S2 text or own processing | 92.1 | 84.2 | fail |
| S3 which part (chance 33) | 54.7 | 55.5 | pass |
| S4 will the answer be right (AUC x100) | 78.5 | 77.1 | fail |
| P1 which part against twin and outside rivals | 54.8 | 55.1 | pass |
| P2 effect on its answer (AUC x100) | 76.9 | 75.7 | fail |

## Successful findings

- The trained report names the changed part above chance on kinds it never saw, and above the untouched twin, effect size alone and the outside observer. Both seeds agree.
- On every test of "which part" and "effect on its answer", it beats its untouched twin, so the change does reach the report.

## Failed findings

- Detecting a change in unseen kinds stays at about 70%, short of the bar.
- Text versus processing: a control that never sees the internal change does better (97.3), and the score varies between seeds (92.1 and 84.2).
- Predicting whether its answer will be right: no better than the model's ordinary answer confidence.
- On layers never trained on, naming the part falls to 41.5.

## What can and cannot be concluded

A trained readout of the changed model's memory carries some information about which part was changed. The outside observer learned almost nothing about the part, so it is a weak rival, and a linear classifier on the model's states does better than the report (63.2 on unseen kinds). This is not evidence of consciousness, of general self-awareness or of self-monitoring that existed before training. The idea of testing for access an outside observer lacks comes from earlier work (see the [literature review](LITERATURE_REVIEW.md)), and no novelty is claimed for it. Everything here is preliminary until replicated independently.

See also [limitations](LIMITATIONS.md) and [hardware](HARDWARE.md).
