# Odd places, second try: scored results

**All six pass marks were met on the one scored round.** The pass is narrow: at new places the mean was 80.7% where 80% was needed, and three of the five networks were below 80% there.

**The main findings.**

- **Retraining the facts reader was the one change from the [first try](RESULTS_CHOOSER.md).** With it, first meal right was 82.1% on return visits and 80.7% at new places.
- **Place memory has a job.** At odd places seen before, both memories were right 80.3% of the time and facts only 20.0%. On all returns both beat facts only.
- **Today's app is still better on return visits:** 84.4% against 82.1%. It is far worse at new places (66.9% against 80.7%).
- **After a reversal the new system is better on returns and slower at new places.** In the last block of visits: 68.4% against 42.4% on returns, and 65.6% against 70.5% at new places.
- **The agent still uses much less than its memory holds.** A plain rule reading the same memory was right 98.5% of the time on returns and 97.1% at new places.
- **The energy gain is very small:** +0.17 [+0.02, +0.31] over no memory in the first 50 steps.

Rules and marks: [CHOOSER2.md](CHOOSER2.md), published before scoring. One RTX 3060, 17:22 to 18:00 UTC on 31 December 2026. Intervals are 95% t intervals over the five networks. [Files](../../results/mind_chooser2).

## Pass marks

| Mark | Needed | Found | Result |
|---|---|---|---|
| P1. Returns, both memories | at least 80% | 82.1% [75.6%, 88.7%] | pass |
| P2. New places that follow the rule | at least 80% | 80.7% [73.4%, 87.9%] | pass |
| P3. No memory | 45% to 55% | 50.4% [49.6%, 51.1%] | pass |
| P4. Wrong memory | 45% to 55% | 51.2% [49.7%, 52.8%] | pass |
| P5. Returns, both minus facts only | lower limit above 0 | +7.9 points [+6.3, +9.5] | pass |
| P6. After the reversal, returns, visits 13 to 16, new minus today's app | at least +20 points | +26.0 points [+15.6, +36.4] | pass |

**Restart check:** memory saved at the reversal, read back in a new process, and the later visits lived again gave identical figures (largest difference 0).

## Every network

First meal right, %, returns / new places.

| Network | Both | Today's app | Today's chooser, new reader | Facts only | Place only | None | Wrong |
|---|---|---|---|---|---|---|---|
| 11 | 83.6 / 82.5 | 83.3 / 65.8 | 83.5 / 74.4 | 76.6 / 82.8 | 83.2 / 50.0 | 51.7 / 49.9 | 53.6 / 49.0 |
| 12 | 76.3 / 73.6 | 85.1 / 64.8 | 85.1 / 62.4 | 68.8 / 73.5 | 84.7 / 49.1 | 50.5 / 49.8 | 49.4 / 49.9 |
| 13 | 79.8 / 78.0 | 83.0 / 69.4 | 82.7 / 71.3 | 72.7 / 78.8 | 82.5 / 49.6 | 50.5 / 50.0 | 53.2 / 49.1 |
| 14 | 80.7 / 79.9 | 79.9 / 70.6 | 80.0 / 73.0 | 73.0 / 80.3 | 79.6 / 49.4 | 50.1 / 49.2 | 52.1 / 49.0 |
| 15 | 90.3 / 89.3 | 90.9 / 63.8 | 91.2 / 76.7 | 80.1 / 88.8 | 90.5 / 51.5 | 50.9 / 50.9 | 55.7 / 50.6 |

At odd places seen before:

| Network | Both | Today's app | Facts only | Place only |
|---|---|---|---|---|
| 11 | 79.1 | 81.1 | 21.3 | 83.2 |
| 12 | 79.2 | 81.7 | 27.4 | 84.2 |
| 13 | 78.7 | 82.6 | 19.9 | 81.7 |
| 14 | 77.3 | 80.8 | 20.9 | 81.4 |
| 15 | 87.0 | 90.6 | 10.3 | 92.0 |

**How much the pass rests on one network.** Network 15 scored far above the others. Without it, the other four average 80.1% on returns and 78.5% at new places. This was looked at after scoring; the mark was set on all five.

## Odd and usual places

First meal right, %. Means over networks.

| Memory | All returns | Usual returns | Odd returns | New, usual | New, odd | All |
|---|---|---|---|---|---|---|
| Both | 82.1 | 82.4 | 80.3 | 80.7 | 18.4 | 77.5 |
| Today's app | 84.4 | 84.6 | 83.4 | 66.9 | 29.7 | 73.3 |
| Today's chooser, new reader | 84.5 | 84.6 | 84.2 | 71.5 | 24.1 | 75.1 |
| Facts only | 74.3 | 81.9 | 20.0 | 80.8 | 18.2 | 73.6 |
| Place only | 84.1 | 84.0 | 84.5 | 49.9 | 51.5 | 67.1 |
| None | 50.7 | 50.9 | 49.5 | 50.0 | 50.0 | 50.4 |
| Wrong | 52.8 | 52.7 | 53.4 | 49.5 | 50.3 | 51.2 |
| Plain rule | 98.5 | 98.9 | 95.8 | 97.1 | 1.5 | 91.9 |

A new odd place cannot be foretold, so being wrong there is expected.

**Where the new chooser sent visits.** Odd places seen before went to their own meals 95.2% of the time. Usual places seen before went to the region's facts 86.3% of the time. New places always went to the region's facts.

## Energy

Means per visit.

| | Both | Today's app | Today's chooser, new reader | Facts only | Place only | None | Wrong |
|---|---|---|---|---|---|---|---|
| First 50 steps | 10.74 | 10.66 | 10.70 | 10.65 | 10.71 | 10.57 | 10.32 |
| Whole visit | 44.05 | 43.78 | 43.83 | 44.05 | 43.69 | 43.62 | 43.55 |

## Filling the memory

First meal right, %, by the number of earlier visits to the region (0 to 15).

- **Both:** 49, 58, 60, 62, 66, 65, 64, 67, 67, 69, 69, 69, 70, 73, 76, 75.
- **Today's app:** 49, 58, 59, 62, 64, 64, 61, 61, 61, 61, 57, 60, 58, 57, 59, 61.
- **Today's chooser, new reader:** 49, 57, 59, 62, 65, 66, 65, 64, 65, 65, 67, 66, 65, 66, 68, 69.
- **Facts only:** 48, 57, 60, 62, 66, 66, 64, 66, 68, 69, 68, 71, 70, 72, 75, 76.

## After the rules were reversed

First meal right, %, in blocks of 4 visits to a region. Odd places keep their own berry, so only usual places change. An odd place then agrees with its region's new rule, which is why facts only improves at odd places.

| Memory | Usual returns | Odd returns | All returns | New places |
|---|---|---|---|---|
| Both | 28, 47, 60, 67 | 84, 82, 84, 77 | 36, 52, 63, 68 | 26, 43, 55, 66 |
| Today's app | 18, 27, 34, 37 | 83, 84, 87, 83 | 27, 34, 40, 42 | 45, 53, 64, 71 |
| Today's chooser, new reader | 18, 26, 33, 37 | 82, 85, 86, 82 | 27, 33, 40, 42 | 44, 69, 73, 74 |
| Facts only | 26, 46, 59, 67 | 29, 54, 67, 63 | 27, 47, 60, 67 | 25, 44, 54, 66 |
| Place only | 18, 26, 33, 38 | 82, 85, 88, 85 | 27, 33, 40, 43 | 50, 50, 50, 49 |
| None | 50, 49, 51, 51 | 52, 50, 52, 53 | 51, 49, 51, 51 | 49, 50, 49, 49 |
| Wrong | 49, 51, 53, 52 | 55, 53, 55, 54 | 50, 51, 53, 52 | 53, 48, 50, 50 |

## In the program

All six marks passed, so the program was given odd places, the new chooser and the retrained facts reader. Run with no options, it now opens version B, seed 11, with the place reader of stage 3a and the facts reader of stage 3g.

- About one place in 8 is odd. Each new place is odd by chance, where the study made exactly one in eight odd. AWARE is never told which.
- The memory screen has a new column, Like its region, and the valley screen says when a place is odd.
- A saved individual keeps what it was born with. One made with the earlier facts reader still has no odd places, half-life 2 and the earlier chooser.

Checked on the Windows PC:

- The 96 tests that cover AWARE-Mind passed. In Linux the whole suite of 150 passed.
- Over 100 visits, 14 of them to odd places, the program and the study code gave the same starting state at all 100, and the same actions and energies. The good berry was the one the world was built with at all 100. The 5,204 meals kept, at 43 places of which 7 were odd, matched row for row.
- Closed in the middle of a visit and reopened, an individual carried on exactly as one that was never closed. [The figures](../../results/mind_chooser2/app_check.json).

**The study's percentages were not measured in the program.** Its world differs: visits go on without end, no rule is ever reversed, a visit returns to a known place half the time once its region has one, and there is no separate period that fills the memory before anything counts. The counts on its memory screen come from one individual's own journal and are not a controlled test.

## Limits

- Tested with one odd place in 8 and no other rate. The pass says nothing about more or fewer.
- The lower 95% limits of both 80% marks are below 80%.
- The chooser is a programmed rule and the forgetting is set by hand. Neither is learned.
- Places are visited in an artificial valley with two kinds of berry and three yes-or-no traits.

## Files

[`results/mind_chooser2`](../../results/mind_chooser2): `summary.json`, one file per network, `reload.json`, the run logs, the practice run and the check of the program (`app_check.json`). [`results/mind_stage3g`](../../results/mind_stage3g) holds the retraining log and the check of each reader. Run with `python -m aware_mind.chooser_run --config configs/mind_chooser2.json`. The saved networks and readers are not in the repository.
