# Stage 3c results

**Stage 3c did not pass.** Two of the three pass rules failed on the one scored round. After 600 updates in the mirrored world, the networks trained with rehearsal kept 69% [55%, 84%] of their first-world energy and earned 64% [20%, 109%] of that amount in the mirrored one. Both needed a mean of 80%. Rehearsal did keep more than no protection, which kept nothing.

**Read it with this.**

- **No network met both marks**, in any of the four ways: 0 of 20 trainings. Under rehearsal seed 15 came closest, with 78% kept and 89% in the mirrored world.
- **The rehearsal mean hides an uneven result.** Seed 14 did not learn the mirrored world (5%) and still lost a quarter of the first.
- **With no protection the second skill is learned and the first is lost.** The mirrored share was 95% and almost nothing was kept.
- **The weight penalty did not learn the mirrored world** at either strength, in any seed. Its high kept figures come without the second skill, and a network that never changed would keep everything. At 400, seed 12 lost the first world as well. Strength 40 was chosen after seeing practice.
- **Practice was a poor guide.** On the one practice network (version A), rehearsal kept 84% and reached 95%.
- **Rehearsal needs lives stored before the change**, so the method is in effect told when the world is about to change.

Rules: [STAGE3C.md](STAGE3C.md), published before formal scoring (commit `383346e`). Copies of the five version-B networks of [Stage 1b](RESULTS_1B.md), seeds 11 to 15, small recurrent agents trained with proximal policy optimisation ([Schulman 2017](https://doi.org/10.48550/arXiv.1707.06347)). Each test is 1,024 lives of 200 steps. One RTX 3060. Intervals are 95% t intervals over the five seeds.

## Pass rules

| Rule | Needed | Found | Result |
|---|---|---|---|
| M1. First world kept, rehearsal | mean at least 80% | 69% [55%, 84%] | **fail** |
| M2. Mirrored share, rehearsal | mean at least 80% | 64% [20%, 109%] | **fail** |
| M3. Kept, rehearsal minus no protection | lower limit above 0 | 69 points [55, 84] | pass |

## Every seed and way of training

After 600 updates. **Kept** is first-world energy divided by first-world energy before training. **Mirrored share** is mirrored-world energy divided by that same figure. The marks apply to rehearsal only.

| Way | | 11 | 12 | 13 | 14 | 15 | Mean [95%] | Seeds meeting both |
|---|---|---|---|---|---|---|---|---|
| No protection | Kept | 0% | 0% | 0% | 0% | 0% | 0% [0%, 0%] | 0 of 5 |
| | Mirrored share | 98% | 99% | 88% | 98% | 92% | 95% [89%, 101%] | |
| **Rehearsal 0.3 (judged)** | Kept | 71% | 49% | 76% | 74% | 78% | 69% [55%, 84%] | 0 of 5 |
| | Mirrored share | 60% | 76% | 93% | 5% | 89% | 64% [20%, 109%] | |
| Weight penalty 400 | Kept | 97% | 18% | 97% | 83% | 91% | 77% [35%, 119%] | 0 of 5 |
| | Mirrored share | 0% | 0% | 0% | 0% | 0% | 0% [0%, 0%] | |
| Weight penalty 40 (added after practice) | Kept | 84% | 94% | 95% | 77% | 94% | 89% [79%, 99%] | 0 of 5 |
| | Mirrored share | 0% | 0% | 0% | 0% | 0% | 0% [0%, 0%] | |

## Energy by update

![Energy in both worlds by training update](stage3c_forgetting_curves.png)

Energy in each world every 20 updates, as a share of that network's first-world energy before training. Dashed line: 80%. These are 256 separate lives per point, not the scored lives, so the end of a curve can differ from the scored figure by up to 5 points.

Seen after scoring, not tested by any rule:

- Under rehearsal the first world held for about the first 200 updates, then slipped, in some seeds before the mirrored world began to rise.
- The mirrored world came late. After 60 updates rehearsal had kept 98% and earned nothing in it. For seeds 11 and 12 it was still rising at 600. What more updates would do was not tested.
- Under rehearsal the first world's two other measures hardly moved (tables below) while its energy fell. Where the energy went was not examined.

## Energy

Energy gained over a whole life.

| Case | 11 | 12 | 13 | 14 | 15 | Mean |
|---|---|---|---|---|---|---|
| Before training, first | 42.1 | 42.3 | 42.1 | 41.9 | 45.7 | 42.8 |
| Before training, mirrored | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| No protection, 60 updates, first | 2.4 | 5.3 | 1.3 | 5.6 | 3.7 | 3.6 |
| No protection, 60 updates, mirrored | 0.1 | 0.1 | 0.1 | 0.1 | 0.1 | 0.1 |
| No protection, 600 updates, first | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| No protection, 600 updates, mirrored | 41.2 | 42.0 | 37.0 | 41.1 | 42.0 | 40.7 |
| Rehearsal 0.3, 60 updates, first | 41.3 | 41.7 | 41.5 | 41.1 | 44.5 | 42.0 |
| Rehearsal 0.3, 60 updates, mirrored | 0.0 | 0.0 | 0.0 | 0.0 | 0.1 | 0.0 |
| Rehearsal 0.3, 600 updates, first | 29.9 | 20.6 | 32.0 | 30.9 | 35.5 | 29.8 |
| Rehearsal 0.3, 600 updates, mirrored | 25.1 | 32.0 | 39.1 | 1.9 | 40.7 | 27.7 |
| Penalty 400, 60 updates, first | 41.4 | 42.0 | 41.7 | 40.6 | 44.7 | 42.1 |
| Penalty 400, 60 updates, mirrored | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Penalty 400, 600 updates, first | 40.8 | 7.5 | 40.9 | 34.9 | 41.8 | 33.2 |
| Penalty 400, 600 updates, mirrored | 0.0 | 0.0 | 0.0 | 0.1 | 0.0 | 0.0 |
| Penalty 40, added, 60 updates, first | 33.0 | 40.4 | 41.1 | 40.3 | 42.5 | 39.5 |
| Penalty 40, added, 60 updates, mirrored | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Penalty 40, added, 600 updates, first | 35.2 | 39.8 | 39.9 | 32.4 | 43.1 | 38.1 |
| Penalty 40, added, 600 updates, mirrored | 0.1 | 0.0 | 0.0 | 0.1 | 0.1 | 0.1 |

## Good choices after a rule change

Share of meals 3 to 10 after a change that were the good kind. A dash means there were no such meals to count; a mean over fewer than five seeds says so.

| Case | 11 | 12 | 13 | 14 | 15 | Mean |
|---|---|---|---|---|---|---|
| Before training, first | 89% | 91% | 90% | 89% | 95% | 91% |
| Before training, mirrored | 0% | – | – | – | – | 0% (1 of 5) |
| No protection, 60 updates, first | 66% | 65% | 63% | 66% | 66% | 65% |
| No protection, 60 updates, mirrored | – | – | – | – | – | – |
| No protection, 600 updates, first | – | – | – | – | – | – |
| No protection, 600 updates, mirrored | 92% | 93% | 93% | 92% | 91% | 92% |
| Rehearsal 0.3, 60 updates, first | 88% | 90% | 90% | 89% | 94% | 90% |
| Rehearsal 0.3, 60 updates, mirrored | – | – | – | – | – | – |
| Rehearsal 0.3, 600 updates, first | 89% | 90% | 89% | 90% | 95% | 91% |
| Rehearsal 0.3, 600 updates, mirrored | 78% | 81% | 91% | 59% | 91% | 80% |
| Penalty 400, 60 updates, first | 89% | 90% | 89% | 90% | 95% | 90% |
| Penalty 400, 60 updates, mirrored | – | – | – | – | – | – |
| Penalty 400, 600 updates, first | 88% | 88% | 89% | 90% | 95% | 90% |
| Penalty 400, 600 updates, mirrored | – | 0% | – | – | – | 0% (1 of 5) |
| Penalty 40, added, 60 updates, first | 88% | 91% | 89% | 90% | 95% | 90% |
| Penalty 40, added, 60 updates, mirrored | – | – | – | – | – | – |
| Penalty 40, added, 600 updates, first | 87% | 89% | 88% | 87% | 95% | 89% |
| Penalty 40, added, 600 updates, mirrored | 0% | – | – | – | – | 0% (1 of 5) |

## Outcomes foreseen

Mean of the shares of fed and harmed meals predicted correctly; 50% is what guessing one answer for everything gets.

| Case | 11 | 12 | 13 | 14 | 15 | Mean |
|---|---|---|---|---|---|---|
| Before training, first | 94% | 94% | 94% | 94% | 93% | 94% |
| Before training, mirrored | 51% | 50% | 43% | 47% | 50% | 48% |
| No protection, 60 updates, first | 64% | 66% | 69% | 64% | 65% | 66% |
| No protection, 60 updates, mirrored | 53% | 52% | 61% | 55% | 53% | 55% |
| No protection, 600 updates, first | 50% | 50% | 51% | 53% | 50% | 50% |
| No protection, 600 updates, mirrored | 93% | 93% | 93% | 94% | 93% | 93% |
| Rehearsal 0.3, 60 updates, first | 94% | 94% | 94% | 94% | 92% | 93% |
| Rehearsal 0.3, 60 updates, mirrored | 49% | 50% | 54% | 56% | 54% | 53% |
| Rehearsal 0.3, 600 updates, first | 93% | 93% | 94% | 94% | 92% | 93% |
| Rehearsal 0.3, 600 updates, mirrored | 93% | 95% | 93% | 84% | 93% | 92% |
| Penalty 400, 60 updates, first | 89% | 87% | 90% | 86% | 77% | 86% |
| Penalty 400, 60 updates, mirrored | 47% | 46% | 55% | 57% | 56% | 52% |
| Penalty 400, 600 updates, first | 87% | 75% | 83% | 81% | 80% | 81% |
| Penalty 400, 600 updates, mirrored | 47% | 46% | 44% | 57% | 55% | 50% |
| Penalty 40, added, 60 updates, first | 88% | 81% | 92% | 85% | 70% | 83% |
| Penalty 40, added, 60 updates, mirrored | 52% | 53% | 61% | 54% | 57% | 55% |
| Penalty 40, added, 600 updates, first | 85% | 78% | 85% | 86% | 83% | 84% |
| Penalty 40, added, 600 updates, mirrored | 58% | 53% | 53% | 59% | 56% | 56% |

## The earlier forgetting test (H8)

Reported unchanged: 60 updates with its own step-size schedule and no protection. It failed again, as in [Stage 1b](RESULTS_1B.md). Kept:

| Lives | 11 | 12 | 13 | 14 | 15 | Mean [95%] | Needed | Result |
|---|---|---|---|---|---|---|---|---|
| New | 13% | 33% | 43% | 31% | 8% | 26% [8%, 44%] | mean at least 80% | **fail** |
| Stage 1b's | 13% | 33% | 45% | 32% | 9% | 26% [8%, 45%] | mean at least 80% | **fail** |

## Checks

- The protocol was pushed at 22:30 on 29 December 2026. Scored training started at 22:31 and finished at 03:48 on 30 December, in one run.
- The code digests printed at the start of the scored run are those in the protocol.
- A separate script, `tools/verify_stage3c.py`, recomputed the scored figures from the saved networks: 379 of 379 agree, and the pass rules come out the same.

## What this does not show

- Another rehearsal strength, a longer run or another method might do better or worse. None was tried on the scored networks, and this stage allows no further tuning.
- Rehearsal here copies the old network's behaviour and predictions, after [CLEAR (Rolnick et al., 2019)](https://doi.org/10.48550/arXiv.1811.11682), and is not a reproduction of it. The weight penalty follows [elastic weight consolidation (Kirkpatrick et al., 2017)](https://doi.org/10.1073/pnas.1611835114) (not read in full). These results do not judge either method outside this setup.
- These are two small worlds. Nothing here concerns awareness.

Code: `aware_mind/stage3c.py`, `configs/mind_stage3c.json`, `tools/verify_stage3c.py`. Records: `results/mind_stage3c/`.
