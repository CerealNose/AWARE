# Stage 1b · Longer training and balanced meals

**Pre-training protocol · 29 December 2026.** This document records the design before results. The [configuration](../../configs/mind_stage1b.json) is a specification for the runner. Implementation and verification are pending. No Stage 1b scores are reported here.

## Question

Can a Standard agent predict the outcome of a meal at least 80% of the time on the balanced test? Does giving harmful meals more weight improve discrimination or simply make the agent more cautious?

All four principal Stage 1 configurations passed the other required tests. The three longer Standard runs scored **79.4%, 77.2% and 79.6%**. Harmful meals represented roughly one in eight meals late in these runs. This motivates the intervention, without establishing the cause of the shortfall.

The [reference checks](../../results/mind_stage1/prediction_ceiling.txt) were added after Stage 1 scoring. A last-meal rule expecting harm on the first meal scored 80.7%. An observer with the valley rules scored 87.3%. Both show that 80% is attainable. Neither result is a trained agent score or a new pass threshold.

## Fixed design

Keep the [Stage 1 world, network, scoring and criteria](HYPOTHESES.md) at revision 8d7c428. Train sequentially, pairing A and B on seeds 11, 12, 13, 14 and 15. Use 256 lives per update and 600 updates per run. Complete all ten runs before comparing the candidates.

| Version | Training |
|---|---|
| A | Standard with the original outcome loss |
| B | Standard with equal total weight for good and harmful meals in the outcome loss. Leave the action and view lessons unchanged. |
| Conditional control | Stage 1 no-memory baseline, 600 updates on the same five seeds, only if either candidate passes prediction |

Before training, verify that disabling balanced meals leaves default training identical. Record the runner revision and weighting implementation, including empty-class handling. Do not change the world, cut-off or evaluation procedure. Keep run records separate from Stage 1.

## Prediction gate

Use 1,024 fresh lives per test. As in Stage 1, add the training seed to the test base (900000) and use the shared-life offset of 50000. Use identical evaluation lives for each paired comparison. Score unrounded probabilities, predicting good only above 0.5. Balanced accuracy is the mean of the two class-specific correct rates. Average the five seed scores equally.

H2a requires all three conditions under the Stage 1 interval procedure.

1. Mean balanced accuracy at least 80%, with the lower 95% interval limit above 50%.
2. Next-view accuracy beats the unchanged-view baseline with the lower limit of the paired difference above zero.
3. Newly visible cell accuracy beats the always-empty baseline with the lower limit above zero.

## Caution versus discrimination

Report every seed, mean and 95% t interval over seeds. Compare paired B minus A differences in ROC AUC, Brier score, energy and adaptation. Apply Holm correction across these four two-sided tests at familywise 5%. Report adjusted p-values and corresponding Holm-adjusted intervals separately from the original gate intervals. Higher AUC means better ranking. Lower Brier score means smaller probability errors. Report both class-specific rates to show whether gains come from predicting harm more often.

Neither superiority to 80.7% nor a higher AUC is required for the fixed gate. Disclose a threshold pass without evidence of better ranking. Do not change the decision after seeing scores.

## Validation and stopping rule

If neither candidate passes H2a, stop after ten runs. Otherwise complete all five control runs before claiming validation. Apply Stage 1 H1, H2a, H3, H5a and the leakage check unchanged.

- H1 requires at least 80% of the random-to-handwritten energy gap and a lower interval limit above zero.
- H3 requires at least a 15 percentage point adaptation gain over no memory and a lower limit above zero.
- H5a requires at least 60% of the energy gap and an adaptation advantage with lower limit above zero in each of the four required unseen worlds.
- With meal feedback muted, good choices must average 45–55%. Also report H5b, H7 retention and H8 forgetting as in Stage 1.

Among validated candidates within 10% of the best validated energy, select the highest sum of shared view and outcome accuracy. Use seed 1 of the new series (seed 11), never the best-performing seed. If none qualifies, retain the unvalidated fallback. No third candidate, further tuning or additional attempt on this valley. Persistent memory belongs to a separate Stage 3 decision.

## Reporting

Recompute the results independently and run the tests. Prepare a per-seed table, intervals, decisions and a plain-language explanation for owner review before public release. If validated, load the selected core in the lab and capture a new screenshot. Keep the original Stage 1 results intact.
