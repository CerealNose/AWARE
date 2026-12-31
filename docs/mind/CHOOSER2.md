# Odd places, second try · The facts reader retrained on odd places

**Protocol, published before formal scoring · 31 December 2026.** No scored results are reported here. Every figure below comes from training checks or practice lives, which are never scored. The design, seeds and pass marks were fixed in an approved plan and in `configs/mind_chooser2.json` before practice. This page was written after practice.

## Question

[The first try](RESULTS_CHOOSER.md) missed three of six marks in practice. Its memory held the answer, since a plain rule reading it was right 98.8% of the time on returns. The reader that turns region facts into a starting state had learned in a world with no odd places, and did badly when they were mixed in. With only that reader retrained on odd places, are all six marks met?

## What changed since the first try

One thing: the facts reader. The five version-B networks from stage 1b (seeds 11 to 15), the place reader from stage 3a, the new chooser, the half-life of 8, the world and the pass marks are as they were.

## Retraining the facts reader (stage 3g)

The method is that of [stage 3b](STAGE3B.md): only the reader learns and the core stays frozen. Two things differ. One in 8 of the places it learns from is odd, and facts fade with a half-life of 8. Training ran for 900 updates of 256 places, three times stage 3b's length. A short trial on one network, made while planning, had reached 70% with odd places; 900 was then fixed before training. The earlier readers are untouched.

The first network's reader had to reach 80%, with and without odd places, before the other four were trained. It did. **Network 12 then missed it without odd places** (75.1%). All five are used, as planned.

First meal right at new rule-following places, in 64 regions not used in training (seed 8900000 + 10 × network seed), half-life 8:

| Network | With odd places: retrained | earlier reader | counting rule | Without: retrained | earlier reader | counting rule |
|---|---|---|---|---|---|---|
| 11 | 83.9% | 53.4% | 95.3% | 84.4% | 84.5% | 100% |
| 12 | 82.7% | 53.0% | 97.7% | 75.1% | 85.7% | 100% |
| 13 | 82.7% | 67.5% | 97.7% | 82.6% | 82.6% | 100% |
| 14 | 82.0% | 70.3% | 98.4% | 83.4% | 82.0% | 100% |
| 15 | 92.5% | 50.8% | 98.4% | 91.0% | 93.1% | 100% |
| **Mean** | **84.8%** | **59.0%** | **97.5%** | **83.3%** | **85.6%** | **100%** |

So retraining removed most of the harm done by odd places, at a cost of about 2 points on average where there are none. [Checks and log](../../results/mind_stage3g), which also hold the figures at half-life 2.

## The world

As in [CHOOSER.md](CHOOSER.md). One place in every 8 is odd: it keeps the berry that its region's rule did not give it, and keeps it when the rule is reversed. Each individual makes 16 new places in each region to fill the memory, then 16 new places and 16 returns, which the pass marks are measured on, then a reversal of every region's rule, with 8 new places and 8 returns. There are 64 individuals for each network.

## Comparisons

All are lived at the same place visits, from the same starting layout and good berry.

| Name | Facts reader | Memory |
|---|---|---|
| Both | retrained | the new chooser, half-life 8 |
| Today's app | earlier | today's chooser, half-life 2 |
| Today's chooser, new reader | retrained | today's chooser, half-life 2. **No pass mark** |
| Facts only | retrained | region facts |
| Place only | none | this place's meals |
| None | none | blank start |
| Wrong | retrained | another place's meals, and facts filed under another place's traits |
| Plain rule | none | no agent: a counting rule reading the same memory through the new chooser |

## Pass marks

Means over the five networks. All must hold. They are the same six as in the first try.

| Mark | Pass condition |
|---|---|
| P1 | First meal right on return visits: at least 80% |
| P2 | First meal right at new places that follow the rule: at least 80% |
| P3 | No memory: 45% to 55% |
| P4 | Wrong memory: 45% to 55% |
| P5 | Returns, both minus facts only: lower 95% limit above zero |
| P6 | Returns in visits 13 to 16 after the reversal, new chooser minus today's app: at least +20 points |

New odd places cannot be predicted, so P2 leaves them out. Odd places seen before count inside P1.

## Practice results

Practice lives use seeds from 8500000. Not test results. Intervals are 95% t intervals over the five networks. [Files](../../results/mind_chooser2/practice).

| Mark | Needed | Found | Result |
|---|---|---|---|
| P1. Returns, both memories | at least 80% | 82.5% [76.9%, 88.2%] | pass |
| P2. New places that follow the rule | at least 80% | 81.0% [74.7%, 87.2%] | pass |
| P3. No memory | 45% to 55% | 49.9% [49.1%, 50.8%] | pass |
| P4. Wrong memory | 45% to 55% | 51.2% [50.1%, 52.3%] | pass |
| P5. Returns, both minus facts only | lower limit above 0 | +8.5 points [+7.6, +9.3] | pass |
| P6. After the reversal, returns, new minus today's app | at least +20 points | +25.3 points [+16.0, +34.5] | pass |

A second process read the memory back from disk and lived the visits after the reversal again, with no difference.

**What practice also showed, against the new system.**

- **P1 and P2 are met as means, not by every network.** Network 12 got 77.5% on returns and 73.8% at new places; network 13 got 79.6% at new places. The lower limit of both intervals is below 80%.
- **Today's app is still better on return visits:** 84.6% against 82.5%. It is far worse at new places (66.9% against 81.0%).
- **After a reversal, today's app recovers faster at new places.** In the last block of visits it got 72.0% there, against 65.8% for both memories.

| First meal right, mean | Returns | New places | Odd places seen before |
|---|---|---|---|
| Both | 82.5% | 81.0% | 81.3% |
| Today's app | 84.6% | 66.9% | 84.5% |
| Today's chooser, new reader | 84.7% | 71.5% | 84.3% |
| Facts only | 74.1% | 80.5% | 20.1% |
| Place only | 84.0% | 49.8% | 83.9% |

## The scored round

One round, on seeds from 8700000, which have not been used. The same code, readers, comparisons and marks. No change is made after it starts. Every comparison and mark is reported, whatever the outcome. The program is changed only if all six marks pass.

## Code and readers

Digests are the first 12 characters of SHA-256, with line endings as LF for text files, as logged by the practice run and the training run:

| File | Digest |
|---|---|
| `configs/mind_chooser2.json` | `aee94c37404e` |
| `aware_mind/world.py` | `e4035e2e343e` |
| `aware_mind/core.py` | `8281ce8f59e7` |
| `aware_mind/learn.py` | `40aa241c5326` |
| `aware_mind/memory.py` | `7002388b0509` |
| `aware_mind/semantic.py` | `4f200e84d2af` |
| `aware_mind/together.py` | `8155174b9db8` |
| `aware_mind/chooser_run.py` | `25f693953693` |
| `configs/mind_stage3g.json` | `810dcf6fb2e6` |
| `aware_mind/stage3g.py` | `9d4d64190e97` |

The retrained readers are not in the repository. So that the scored round can be tied to them:

| Network | Retrained facts reader |
|---|---|
| 11 | `a9b125bc4075` |
| 12 | `ea889947e534` |
| 13 | `3e60d03a90aa` |
| 14 | `df20ff050a5e` |
| 15 | `81a5d2cf6193` |

Run with `python -m aware_mind.chooser_run --config configs/mind_chooser2.json`, adding `--practice` for the practice lives.
