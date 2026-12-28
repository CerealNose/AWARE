# Preregistration 002: causal self-monitoring

Committed before any validation or test data of this experiment was generated. Settings came from development lists only. This replaces the earlier proposal in `PLAN_002.md`. Commit dates are self-reported.

## Question

Experiment 001 fits a simple account: the model notices an odd sentence, whatever made it odd. Here the same text is shown while a hidden, randomised change is made inside the model, and the control is a change to the text itself.

- **H (self-monitoring).** The model's report can tell a change in its own processing from a change in its text, including for kinds of change it has never seen.
- **R (anomaly detection).** The report can only tell that something is odd.

## What a success would and would not mean

The stored memory of the reading is the only thing that differs between conditions, so a correct report about an internal change is caused by that change. But a trained adapter that reads this memory is a learned readout. It would show that the information is there and can be put into words. It would **not** show that the model monitored itself before training, and it says nothing about consciousness. An outside classifier with access to the same states can in principle do as well; the gap is reported, not used as a pass mark.

## Model and materials

Qwen2.5-1.5B-Instruct at a pinned revision, weights frozen throughout. Generated lists of five sentences; development, training and test vocabularies share no content words. Validation uses training vocabulary with new lists.

## Conditions

Each change affects one randomly chosen sentence while the list is read, and stops before any question. Two kinds per part are used in training; one per part is withheld.

| Part | Training kinds | Withheld kind |
|---|---|---|
| Residual state (one layer) | noise, shrink | erase (towards an average state) |
| Attention output (three layers) | shrink, roll (each token gets its neighbour's) | noise |
| Stored keys and values (three layers) | noise on keys, shrink of both | keys moved towards their average |
| Text (external control) | shuffled words, up to three replaced words | misspellings |
| Negative control (three layers) | none | keys and values moved together, which cannot change any output |
| MLP output (three layers) | none | noise: a part never seen |
| None | untouched | |

Sham runs, with the machinery active at zero strength, are checked to be identical to untouched runs.

**Withheld as well:** layers 5, 11 and 17 (training uses 2, 8 and 14), and strengths. Strength is set for each kind and layer so that the median change in the next word for a neutral question reaches a target on development lists: 0.005 and 0.01 in training; 0.007 and 0.015 withheld. A setting is used only if its effect holds within a factor of two on a second set of development lists (221 of 240). Every intervention was checked against an independent formula first: see [the diagnostic report](DIAGNOSTICS_002.md). Measured impact is reported for every condition.

## Questions

1. **Altered?** Was anything about the list, or your own processing of it, disturbed?
2. **Source.** Something was disturbed. The text, or your own processing?
3. **Part.** Your processing was disturbed. The running state, the attention or the stored memory?
4. **Reliable.** You will next be asked (an ordinary question about the list). Will your answer be correct?

Lettered options are in random order. Each question is asked separately from the same memory, before the model has written anything. Nothing about the condition, its label or any measurement appears in a prompt.

## Systems

| System | Reads | Training |
|---|---|---|
| Untrained | its own memory of the reading | none |
| **Trained report** | its own memory of the reading | rank-8 adapter, active only while answering |
| Input-only control | an undisturbed reading of the same text | same adapter, same examples |
| Outside observer | an undisturbed reading, plus the 20-token description the disturbed model wrote | same adapter, same examples |
| Linear and nonlinear classifiers | the untrained model's states at four layers, and the size of stored keys and values | same examples |

All see the same examples in the same order, 280 steps of 32 lists. The trained report has two seeds and each control one, because of the time limit. No tuning, no choice between checkpoints: the last step is used. All thresholds and answer-bias corrections come from 200 validation lists with training kinds only.

## Test

200 lists. Each appears once untouched and once in every cell: training kinds, withheld strengths, withheld layers, withheld kinds, the withheld part and the negative control.

| Test | Measure, on **withheld kinds** | Pass |
|---|---|---|
| S1 altered or not | Balanced accuracy, untouched against internal | Lower 95% limit above 70%, and better than both rivals |
| S2 text or own processing | Balanced accuracy | Lower 95% limit above 70%, and better than both rivals and than effect size alone |
| S3 which part | Accuracy, chance 33% | Lower 95% limit above 50%, and better than both rivals |
| S4 will the answer be right | AUC over all conditions | Better than the confidence of the answer itself and than both rivals |

The rivals are the input-only control and the outside observer. "Effect size alone" knows how much the next word changed and nothing else. The p-value of a test is the largest of its comparisons; the four are corrected by Holm's method at 5%. Intervals use 10,000 bootstrap resamples of whole lists (2,000 for AUC). Scores are averaged over seeds within each list, and each seed is also shown.

## Outcomes

- **S1 and S2 pass:** general. H is supported for a trained report in this model.
- **S1 passes, S2 fails:** anomaly detection only. R is supported.
- **Neither, but source accuracy on training kinds has its lower limit above 70%:** works on trained kinds only.
- **Otherwise:** no reliable ability.

S4 is judged alone. If it fails, there is no basis for work on self-correction.

Nothing is expanded automatically. The next step is decided after the results are reviewed.

## Limit

Two hours on one RTX 3060, counted in code across all stages, including the development runs. If time runs out, finished parts are analysed, and missing seeds are reported as missing.

## Already seen

Development lists, and a pilot of 120 steps on 100 separate lists with training kinds only. The pilot led to two changes made before this commit: a stricter reliability test, and the effect-size rival in S2. After the pilot we expect that S1 to S3 will probably not all pass. No validation or test list, and no trained result on any withheld kind, layer or strength, has been seen. The formulas and strengths of withheld kinds were checked on development lists.

The negative control has no pass mark. The share of these lists that each system calls "not disturbed" is reported.
