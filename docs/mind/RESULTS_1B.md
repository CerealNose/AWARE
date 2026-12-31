# Stage 1b results

**Version B is validated under the rule fixed in advance. Version A is not.** B gives harmful and good meals equal total weight in the outcome lesson. It foresaw meal outcomes 85.3% of the time [83.5, 87.1] against the 80% mark. A, with the original lesson, reached 78.8% [77.4, 80.2].

**Read the pass together with this.** B does not rank meals better than A. It says "harm" more readily. That raises the balanced score because harmful meals are about 10% of meals and half of the measure. The protocol did not require better ranking, and it asked for this to be said.

Rules: [STAGE1B.md](STAGE1B.md), published before training. Five seeds (11 to 15) per version, 600 updates of 256 lives, 1,024 new lives per test, one RTX 3060. Intervals are 95% t intervals over seeds.

## Criteria

| | A | B |
|---|---|---|
| H1 Learns to forage (share of random-to-handwritten gap, needs 80%) | pass, 172% | pass, 170% |
| **H2a Predicts what its actions do** | **fail** | **pass** |
| H3 Adapts by remembering (needs +0.15) | pass, +0.28 [0.24, 0.32] | pass, +0.27 [0.23, 0.31] |
| H5a Other sizes, amounts and timing | pass | pass |
| H5b Worlds that work differently (reported) | pass | pass |
| H7 Remembers through 50 empty steps, needs 80% (reported) | **fail, 1%** [0, 3] | **fail, 3%** [-1, 7] |
| H8 Keeps its skill after interfering training, needs 80% (reported) | **fail, 34%** [17, 50] | **fail, 26%** [8, 45] |
| Meal feedback muted, good choices (45 to 55%) | clean, 50.2% | clean, 50.0% |

In H2a, both versions also foresaw the next view better than the simple guesses. They differ only on meal outcomes.

H7 is far worse than in Stage 1 (standard 30%, NoP 83%). A follow-up shows that this is not forgetting. See [What H7 actually measured](#what-h7-actually-measured).

## A against B

| Shared lives unless noted | A | B | B minus A | Corrected p |
|---|---|---|---|---|
| Meal outcome foreseen, balanced | 78.8% | 85.3% | +6.5 points [4.3, 8.7] | no test planned |
| Harmful meals called right | 62.1% | 85.6% | | |
| Good meals called right | 95.5% | 85.0% | | |
| Ranking, ROC AUC (higher is better) | 0.932 | 0.927 | -0.004 [-0.023, 0.014] | 0.69 |
| Probability error, Brier (lower is better) | 0.059 | 0.115 | +0.056 [0.044, 0.068] | 0.001 |
| Energy (own lives) | 43.3 | 42.8 | -0.48 [-1.73, 0.76] | 0.69 |
| Good berry chosen after a change (own lives) | 92.0% | 90.8% | -1.2 points [-3.4, 1.0] | 0.61 |

Corrected p is Holm's, over the four planned tests. Holm-adjusted intervals: AUC [-0.030, 0.022], Brier [0.037, 0.074], energy [-2.26, 1.30], adaptation [-4.4, 2.0] points.

B's probabilities are measurably worse. No difference in ranking, energy or adaptation was detected. With five seeds that does not show they are equal.

## Every seed

| Version | Seed | Balanced | Harmful right | Good right | AUC |
|---|---|---|---|---|---|
| A | 11 | 79.0% | 60.4% | 97.6% | 0.953 |
| A | 12 | 79.4% | 63.6% | 95.1% | 0.932 |
| A | 13 | 79.5% | 64.4% | 94.5% | 0.925 |
| A | 14 | 76.9% | 58.6% | 95.1% | 0.915 |
| A | 15 | 79.3% | 63.7% | 95.0% | 0.934 |
| B | 11 | 85.0% | 85.2% | 84.8% | 0.931 |
| B | 12 | 85.4% | 86.0% | 84.8% | 0.920 |
| B | 13 | 83.6% | 79.4% | 87.8% | 0.914 |
| B | 14 | 85.1% | 85.6% | 84.7% | 0.924 |
| B | 15 | 87.6% | 92.0% | 83.2% | 0.947 |
| No memory | 11 to 15 | 54.0% to 56.5% | 18.3% to 24.9% | 88.1% to 92.3% | 0.594 to 0.629 |

The no-memory control was run because B passed: 55.3% balanced [54.1, 56.5], AUC 0.612, energy 28.1, good berry chosen 64.2%.

## References on the same lives

| Predictor | Balanced |
|---|---|
| Remember the last meal, expect harm at the first | 80.5% |
| An observer with the valley's rules | 87.1% |
| The same observer, leaning towards harm | 92.3% |

The observer's AUC is 0.979, so there is real ranking left to learn. Even this observer gains about five points by leaning towards harm, which shows how much the measure rewards caution. A simple rule that remembers one meal is above A and below B.

## What H7 actually measured

Added after scoring. It changes no criterion, and H7 stays recorded as a fail.

In training the rule swaps once, at some step from 60 to 139. H7 removes the berries at step 60, keeps the rule fixed, and asks later what the core expects. A core that has learned the timing should bet on a swap after a long wait, and the test then marks it wrong. A core that had forgotten would score near 50%, not near zero.

`tools/memory_check.py` repeats the test with the empty stretch at different times of life. Share of lives in which the core still ranks the truly good berry first, mean of five cores, among lives that had eaten before the berries vanished (at least 98.9% of lives):

| Berries vanish at step | Empty steps | Asked at step | Chance of a swap by then | A | B |
|---|---|---|---|---|---|
| 34 | 25 | 59 | 0% | 99.9% | 99.6% |
| 9 | 50 | 59 | 0% | 99.0% | 99.6% |
| 60 | 25 | 85 | 32% | 80.0% | 79.9% |
| 60 | 50 | 110 | 64% | 1.3% | 3.2% |
| 100 | 25 | 125 | 65% | 0.6% | 6.8% |

"Chance of a swap" is what the training rules imply for someone who saw none before the berries vanished.

**The same empty stretch gives opposite answers depending on when it happens.** The cores remember which berry was good across 50 empty steps, and reverse their expectation when the training rules make a swap likely. They reverse somewhat early: at 32% chance some cores are already at 50%.

The two versions reverse differently. Late in life, A expects the other berry to feed it (12.6% for the good one, 85.1% for the other, asked at step 110). B turns against the good one and is unsure about the other (4.1% and 45.3%), and in 60% of lives expects harm from both.

Longer empty stretches without any chance of a swap cannot be tested in this valley, because they run past step 60. Stage 1 cores were not rechecked.

**Repeated on a second card.** The same ten cores were checked again on an RTX 4060 (`tools/memory_check_new_lives.py`). A seed gives different lives on that card than on the RTX 3060 (`tools/card_compare.py`, output in `results/mind_stage1b/card_compare.txt`), so this is a repeat on new lives, not a re-measure. `tools/memory_check.py` stops on the RTX 4060 because it cannot reproduce the saved figures; the repeat ran without that requirement. Each of the ten shares in the table above came within 1 point.

## Which core the laboratory shows

The fixed rule selects version B, seed 11 (the first seed, not the best). The Stage 1b screenshots use it. The program still opens the Stage 1 core unless given `--core results/mind_stage1b/core.pt`. (Since 31 December 2026 it opens version B, seed 11 by default, for a new individual kept in a new folder.)

![The laboratory with the Stage 1b core](../screenshots_stage1b/04-virtual-environment.png)

## Checks and limits

- `tools/verify_stage1b.py` measured all 15 saved cores again on the same graphics card, with its own scoring code. No figure differed beyond rounding (largest difference in a rate: 0.00000007). Means, intervals, corrected p-values and decisions were then recomputed separately and agree with the runner's within 0.0004.
- **Not measured again:** retention (H7) and the mirrored-world test (H8). Their pass and fail above come from recomputing the saved run records only.
- The language-interface independence check was not repeated with the new core.
- One valley. Nothing here shows the result carries to another kind of task, and nothing bears on consciousness.
- This was the last planned attempt at H2a on this valley. There is no third version.

## To reproduce

```
python -m aware_mind.stage1b       # ten runs, then the control if a version passes
python tools/verify_stage1b.py
python tools/memory_check.py 3060   # the follow-up on H7; the argument is part of the card's name
python tools/memory_check_new_lives.py   # the repeat on an RTX 4060, with that card's own lives
```

The weighting is `meal_weights` in `aware_mind/learn.py`: within each batch, harmful and good meals get equal total weight and together keep the weight they had before. If a batch holds no meal of one kind, the original weights are used. It is off by default, and a test checks that the default weights are unchanged. File hashes of the code that ran are in the first line of `results/mind_stage1b/log.txt`. Raw runs are in `results/mind_stage1b/runs.tgz`.
