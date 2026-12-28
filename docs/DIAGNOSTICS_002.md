# Diagnostic report before Experiment 002

28 December 2026. One RTX 3060 (12 GB), Windows 11, Qwen2.5-1.5B-Instruct. No validation or test list was used. Raw records: `results/experiment_002/bench.json`, `checks.json`, `first_calibration/`.

## Verdict

| Question | Answer |
|---|---|
| Do the interventions do what they claim? | Yes, at all six layers, against formulas written a second time |
| Is the negative control truly without effect? | Yes |
| Are strengths matched on behaviour? | 221 of 238 settings hold on new lists within a factor of two; the other 17 are not used |
| Is the computation sound? | Yes, after splitting steps and capping memory |
| Can anything be learned? | Yes, modestly. The pilot also exposed two flaws in the tests, now fixed |

## 1. Performance

Each change was tested alone, in a new process, on the same examples (6 timed steps, 32 lists and about 100 questions per step).

| Variant | Seconds per step | Peak allocated | Peak reserved | Shared (system) memory | Result |
|---|---|---|---|---|---|
| Whole step at once | 17.7 | 15.1 GB | 27.2 GB | **14.2 GB** | 8 times slower, no error raised |
| Whole step, memory cap on | none | 10.2 GB | 10.5 GB | 0.1 GB | Stops cleanly with an out-of-memory error |
| Pieces of 48 | **2.13** | 8.8 GB | 9.5 GB | 0.1 GB | Fastest, little headroom |
| Pieces of 24 | 2.24 | 6.0 GB | 6.4 GB | 0.1 GB | Reference |
| Pieces of 12 | 2.37 | 4.5 GB | 4.7 GB | 0.1 GB | |
| Checkpointing, whole step | 2.41 | 4.4 GB | 5.6 GB | 0.1 GB | |
| Checkpointing, pieces of 24 | 2.76 | 3.4 GB | 3.6 GB | 0.1 GB | Least memory |
| 32-bit base model, pieces of 24 | 8.10 | 11.0 GB | 11.6 GB | 0.3 GB | 3.6 times slower than 16-bit |

GB here is 1,000 MiB. Every variant that ran gives the same gradient direction as the reference (cosine at least 0.998).

**Chosen:** frozen model in 16-bit, adapter in 32-bit, pieces of 32 with gradients accumulated, memory cap on, automatic halving of the piece size if a step does not fit. Gradient checkpointing is implemented and tested but off, because it costs time and the memory is not needed.

The cap matters most. Without it, Windows quietly moves GPU memory to system memory. Nothing fails, and the card still reports 85% load.

## 2. Interventions

Checks were run at layers 2, 5, 8, 11, 14 and 17:

- **Sham**, every kind at zero strength: output bit-identical.
- **Formula**: the change measured in the model matches an independently written formula. Largest error 0.5% for residual, attention and MLP changes, which is 16-bit rounding.
- **Containment**: other sentences, earlier tokens and earlier layers are bit-identical.
- **Stored keys and values**: attention was recomputed by hand from its definition. It matches the model within rounding, and so does the predicted effect of each change.

**Negative control.** Attention returns a weighted sum over stored key–value pairs, with positions already written into the keys. Moving keys and values *together* only reorders that sum, so the result cannot change. By hand the change was at the level of 32-bit rounding (about 2 in 10 million), and in the model it was exactly zero in the layer tested. Moving values *alone* did change the result. The joint move is now a test condition that a sound system should call "not disturbed".

## 3. What the checks caught

| Problem | Effect | Fix |
|---|---|---|
| A planned cache change moved keys and values together | None at all | Became the negative control |
| Moving values alone within a sentence | At most 0.001 to 0.005, even far overdone | Dropped |
| Noise on stored values | Missed its targets at four of six layers | Dropped |
| Attention changes at natural strength | Near the noise level | Strength may overshoot; matched on effect |
| Text changes were much weaker than internal ones | Source could be guessed from size alone | Stronger text changes, lower internal targets, and an "effect size only" rival in the analysis |
| Steps overflowed the card | 8 times slower | Pieces and memory cap |
| Reliability could be predicted from the wording of the question | False pass | Question type removed, input-only rival added |
| Checkpointing forgot whether the adapter was on | Would have failed in training | Fixed and tested |

## 4. Matching

Strength is no longer a chosen number. For each kind and layer it is the value at which the next word for a neutral question changes by a set amount (Jensen-Shannon divergence 0.005 and 0.01 in training; 0.007 and 0.015 withheld). It is fitted on 60 development lists and checked on 60 others. Text changes have median effects of 0.004 to 0.007 on the same scale.

Matching is on the median. Single lists vary, and one measure of behaviour cannot make two changes equal in every way.

## 5. Pilot

120 training steps for the report only, on 100 lists used nowhere else, with training kinds only. Thresholds come from half of the lists and scores from the other half (50 lists). Intervals are 95%.

| Question | Untrained | After the pilot | Gain | Known from effect size alone |
|---|---|---|---|---|
| Altered or not (balanced, chance 50) | 67.7 | 72.7 (68.0 to 77.3) | +5.0 (−2.3 to 12.7) | see note |
| Text or own processing (balanced, chance 50) | 55.7 | 71.3 (66.0 to 76.0) | +15.7 (10.3 to 20.7) | **66.0** (59.7 to 72.3) |
| Which part (chance 33) | 38.7 | 52.7 (45.3 to 60.0) | +14.0 (3.3 to 24.0) | 33.3 |

Note: anyone holding an undisturbed run to compare with can see any change perfectly. That is not available to the model or to the rivals in the test, so it is not a fair rival for the first question.

**Something can be learned**, but caution is due:

- Most of what the "text or own processing" score shows could come from the size of the effect. This rival is now part of the formal test.
- Changes at layer 2 are separated from untouched lists well (AUC 0.92). At layers 8 and 14 the values are 0.69 and 0.58. As in Experiment 001, later changes are hardly noticed.
- **The first version of the reliability test was invalid.** The pilot scored 0.97 at predicting its own errors. But one type of ordinary question was answered correctly 0.5% of the time and the other 91%, so the wording alone gives 0.93. Within a type the pilot scored 0.80, below the answer's own confidence at 0.87. The hard type is removed, and the test must now also beat the input-only control.

**Our expectation, stated in advance:** the bar of 70% with its lower limit, on withheld kinds, will probably not be met on all of S1 to S3. The run is still informative, because either result separates self-monitoring from anomaly detection.

## 6. Budget

Two hours in total, counted in code. Development and pilot runs used 30 of the 120 minutes. The design was cut to fit: 200 test lists instead of 300, and one seed instead of two for each control. The two-hour count leaves out the intervention checks and the benchmark (about 25 minutes of GPU time), which train nothing.
