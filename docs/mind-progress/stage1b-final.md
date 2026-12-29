# Stage 1b · Balanced passed all required checks

29 December 2026 · 15 of 15 runs complete

The fixed selection rule chose Balanced (B), seed 11. B reached 85.3% balanced meal prediction accuracy (95% interval 83.5–87.1%). Standard (A) reached 78.8% (77.4–80.2%) and missed the 80% threshold. The last-meal rule scored 80.5% on the same lives.

Each version trained for 600 updates on each seed from 11 to 15. Each test used 1,024 fresh lives per seed. B gave harmful and beneficial meals equal total weight in the prediction lesson. Both versions used the same 0.5 cutoff.

## Standard and Balanced · Five seeds each

| Metric | A · Standard | B · Balanced |
| --- | ---: | ---: |
| Balanced prediction accuracy | 78.8% | 85.3% |
| Harmful meals identified | 62.1% | 85.6% |
| Beneficial meals identified | 95.5% | 85.0% |
| Adaptation | 92.0% | 90.8% |
| Energy | 43.26 | 42.78 |
| Ranking (AUC) | 0.932 | 0.927 |
| Brier score (lower is better) | 0.059 | 0.115 |
| Prediction requirement | Failed | Passed |

B caught more harmful meals but misclassified more beneficial ones. The gain fits a more cautious decision rule. Ranking showed no clear improvement (B minus A, Holm-adjusted AUC interval −0.030 to +0.022). Probability estimates were less accurate for B (Brier difference +0.056, adjusted interval +0.037 to +0.074).

## Memory comparison · Five matched seeds

| Metric | A · Standard | B · Balanced | No memory |
| --- | ---: | ---: | ---: |
| Balanced prediction accuracy | 78.8% | 85.3% | 55.3% |
| Adaptation | 92.0% | 90.8% | 64.2% |
| Energy | 43.26 | 42.78 | 28.10 |
| Ranking (AUC) | 0.932 | 0.927 | 0.612 |
| Harmful meals identified | 62.1% | 85.6% | 20.7% |

Across all five seeds, B exceeded the no-memory control by 30.0 percentage points on prediction and 26.6 points on adaptation. The control identified only 20.7% of harmful meals. These results support a role for memory when conditions change within a life.

## Stage 1b in graphs

Each bar shows the five-seed mean. White dots show seeds 11–15 from top to bottom within each row. The dashed line marks the 80% prediction threshold. Select any graph to enlarge it.

[![Standard, Balanced, No memory in order. Balanced prediction accuracy 78.8%, 85.3%, 55.3%. Adaptation after a rule change 92.0%, 90.8%, 64.2%.](figures/stage1b-performance.png)](figures/stage1b-performance.png)

Balanced cleared 80% on every seed. Standard had the highest mean adaptation.

[![Standard, Balanced, No memory in order. Harmful meals identified 62.1%, 85.6%, 20.7%. Beneficial meals identified 95.5%, 85.0%, 89.9%.](figures/stage1b-meals.png)](figures/stage1b-meals.png)

Balanced recognised more harmful meals, but it also missed more beneficial meals.

[![Standard, Balanced, No memory in order. Energy collected 43.26, 42.78, 28.10. Ranking ability (ROC AUC) 0.932, 0.927, 0.612. Probability error (Brier score) 0.059, 0.115, 0.157.](figures/stage1b-quality.png)](figures/stage1b-quality.png)

Standard and Balanced collected similar energy. Standard had the lowest probability error.

## Validation and independent verification

B passed learning, prediction including both view checks, adaptation, transfer to unseen worlds and the leakage check. With taste muted, good choices fell to 50.0%. The separate retention (H7) and forgetting (H8) tests failed. Neither was a required validation criterion.

A separate scoring script re-evaluated all 15 saved models. No figures differed beyond tolerance. The largest absolute rate difference was 0.00000007 and energy scores matched exactly. All 27 automated tests passed. This checks the saved models without retraining them.

## Next · Stage 3 and lasting memory

Stage 3 will need to distinguish forgetting from anticipating a rule change. A follow-up probe varied when berries disappeared. Among B agents that had eaten, 99.6% identified the rewarding berry after a 50-step gap starting at step 9, compared with 3.2% after the same gap starting at step 60. A repeat on fresh lives gave 99.6% and 2.8%.

The proposed next experiment varies the timing of rule changes independently of the gap length and tests whether earlier knowledge survives new learning. Persistent memory remains an open question. The follow-up probe did not change the Stage 1b verdict.

## Per-seed results

| Seed | Version | Balanced prediction accuracy | Harmful meals identified | Beneficial meals identified | Adaptation | Energy | Ranking (AUC) | Brier score (lower is better) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 11 | A | 79.0% | 60.4% | 97.6% | 93.5% | 43.94 | 0.953 | 0.046 |
| 11 | B | 85.0% | 85.2% | 84.8% | 89.9% | 42.05 | 0.931 | 0.112 |
| 11 | No memory | 55.9% | 19.5% | 92.3% | 63.5% | 27.56 | 0.615 | 0.142 |
| 12 | A | 79.4% | 63.6% | 95.1% | 93.3% | 43.45 | 0.932 | 0.061 |
| 12 | B | 85.4% | 86.0% | 84.8% | 91.1% | 42.37 | 0.920 | 0.122 |
| 12 | No memory | 55.5% | 21.9% | 89.1% | 63.6% | 27.96 | 0.609 | 0.161 |
| 13 | A | 79.5% | 64.4% | 94.5% | 89.1% | 41.93 | 0.925 | 0.065 |
| 13 | B | 83.6% | 79.4% | 87.8% | 89.4% | 41.82 | 0.914 | 0.106 |
| 13 | No memory | 56.5% | 24.9% | 88.1% | 66.1% | 28.50 | 0.629 | 0.177 |
| 14 | A | 76.9% | 58.6% | 95.1% | 89.9% | 41.92 | 0.915 | 0.064 |
| 14 | B | 85.1% | 85.6% | 84.7% | 88.6% | 41.93 | 0.924 | 0.118 |
| 14 | No memory | 54.6% | 18.3% | 90.9% | 64.4% | 28.59 | 0.612 | 0.146 |
| 15 | A | 79.3% | 63.7% | 95.0% | 94.1% | 45.05 | 0.934 | 0.060 |
| 15 | B | 87.6% | 92.0% | 83.2% | 94.9% | 45.72 | 0.947 | 0.118 |
| 15 | No memory | 54.0% | 18.9% | 89.1% | 63.4% | 27.91 | 0.594 | 0.160 |

[Download CSV](data/stage1b-final.csv) · [Read the fixed protocol](https://github.com/CerealNose/AWARE/blob/ecc383656229a782cbe7781ad64516ae2c2dc0a3/docs/mind/STAGE1B.md) · [View the configuration](https://github.com/CerealNose/AWARE/blob/ecc383656229a782cbe7781ad64516ae2c2dc0a3/configs/mind_stage1b.json) · [Stage 1b on the website](https://cerealnose.github.io/AWARE/#stage1b)
