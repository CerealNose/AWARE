# AWARE-Mind · Stage 1 log supplement

28 December 2026 · Interim observations through log time 22:28:09

The new log contains 20 completed evaluations and 106 training checkpoints. All 16 overlapping evaluations agree with the [earlier snapshot](2026-12-28.md) on energy, adaptation and outcome prediction. All 36 previously charted training percentages also match. NoP seed 1 appears only in the earlier snapshot. Combining the two sources gives 21 distinct configuration–seed pairs.

## Seed 4 update

Standard finished in 6.7 minutes with energy 31.8, 71% good choices after a change and 75% outcomes foreseen. Its after-change scores across seeds 2–4 were 64%, 83% and 71%. W0.1 reached 50% good choices at training update 50. No final evaluation is available for that run.

## Good choices after an environmental change

| Configuration | Seed 1 | Seed 2 | Seed 3 | Seed 4 |
|---|---:|---:|---:|---:|
| Standard | — | 64% | 83% | **71%** |
| W0.1 | — | 91% | 85% | — |
| W0.03 | — | 90% | 89% | — |
| NoP | 94% | 94% | 94% | — |
| Outcome only | 82% | 80% | 80% | — |
| No memory | 57% | 57% | 58% | — |
| Standard large batch | 51% | 52% | 51% | — |
| NoP large batch | — | 90% | 89% | — |

The bold cell is the new evaluation. A dash means unavailable. On matched seeds 2 and 3, regular NoP averaged 94% and large-batch NoP averaged 89.5%. The log shows 300 versus 150 updates respectively. Different update counts and unverified interaction budgets limit any efficiency comparison.

On seed 3 the no-memory variant reached 60% during training and 58% after a change. These measures answer different questions. The results describe task performance and cannot establish a causal memory effect or self-awareness.

## Data and scope

- [Combined evaluations](data/stage1-combined.csv) identify the source of each row. Overlapping rows use the newer log.
- [Training checkpoints](data/stage1-training.csv) come entirely from the supplied console log. Each row records the update, energy and good-choice percentage.
- The log reports an RTX 3060 and PyTorch 2.14.1+cu126. Percentages are rounded. The log provides no trial-level outcomes, confidence intervals or independent replication. Definitions of NoP and the weights remain unverified.

[Explore the data](https://cerealnose.github.io/AWARE/) · [Validation roadmap](../ROADMAP.md)
