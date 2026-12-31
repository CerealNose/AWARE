# Odd places and a new chooser: practice results

**Practice missed three of the six pass marks, so the experiment stopped.** There was no scored round, nothing was retuned, and the program's memory is unchanged. Every figure here is from practice lives. It is not a test result.

**The main findings.**

- **The new design made return visits worse.** First meal right on returns was 66.3% with it and 84.1% with today's. It changed two things at once: the choosing rule and the half-life.
- **The memory held the answer.** A plain rule reading the same memory through the same chooser was right 98.8% of the time on returns and 97.1% at new places.
- **The weak part is what turns region facts into a starting state.** Facts only gave 58.1% on returns. The same core, started from a place's own meals, gave 83.6%.
- **Place memory did get a job.** At odd places seen before, both memories were right 81.4% of the time and facts only 43.5%. But the chooser sent 75.5% of all returns to the facts.
- **Slower forgetting made things worse.** At new places, half-life 2 gave 67.2% and half-life 8 gave 59.2%, on the same practice lives, and was higher in all five networks.
- **Odd places seem to hurt too.** In the earlier scored round, without them, the same reader at half-life 2 was right 84.7% at new places. Here it was 67.2%. The lives differ, so this is not a controlled comparison.

**What went wrong in the planning.** A counting simulation, without the network, suggested the marks could be met. It took for granted that a memory pointing to the right berry would lead to the right first meal about as often as in the earlier round. The plan noted that slower forgetting would feed the fact reader larger counts than it had seen, but this was not tested before practice.

**Not tested:** whether a fact reader trained in a world with odd places and slower forgetting would do better.

Rules and marks: [CHOOSER.md](CHOOSER.md). One RTX 3060, 09:46 to 10:24 UTC on 31 December 2026. Intervals are 95% t intervals over the five networks. [Files](../../results/mind_chooser/practice).

## Pass marks

| Mark | Needed | Found | Result |
|---|---|---|---|
| P1. Returns, both memories | at least 80% | 66.3% [59.8%, 72.7%] | **fail** |
| P2. New places that follow the rule | at least 80% | 59.2% [49.8%, 68.6%] | **fail** |
| P3. No memory | 45% to 55% | 50.0% [49.6%, 50.4%] | pass |
| P4. Wrong memory | 45% to 55% | 49.7% [49.1%, 50.4%] | pass |
| P5. Returns, both minus facts only | lower limit above 0 | +8.2 points [+6.8, +9.6] | pass |
| P6. After the reversal, returns, new minus today's | at least +20 points | +14.9 points [+11.3, +18.5] | **fail** |

**Restart check:** memory saved at the reversal, read back in a new process, and the later visits lived again gave identical figures (largest difference 0).

## Every network

First meal right, %, returns / new places. "None" and "Wrong" are over all marked visits.

| Network | Both | Today's | Facts only | Place only | None | Wrong |
|---|---|---|---|---|---|---|
| 11 | 63.6 / 54.9 | 82.8 / 65.0 | 56.0 / 55.3 | 82.3 / 51.1 | 50.3 | 49.4 |
| 12 | 62.3 / 55.6 | 85.1 / 66.4 | 53.8 / 55.3 | 83.9 / 51.1 | 50.3 | 50.1 |
| 13 | 72.4 / 65.5 | 83.6 / 68.8 | 64.9 / 66.2 | 83.5 / 49.4 | 50.0 | 50.0 |
| 14 | 71.3 / 68.9 | 79.7 / 72.0 | 64.1 / 69.4 | 78.8 / 49.6 | 49.5 | 50.2 |
| 15 | 61.6 / 51.2 | 89.5 / 63.6 | 51.6 / 51.1 | 89.5 / 49.7 | 50.0 | 48.9 |

## Odd and usual places

First meal right, %. Means over networks.

| Memory | All returns | Usual returns | Odd returns | New, usual | New, odd | All |
|---|---|---|---|---|---|---|
| Both | 66.3 | 64.1 | 81.4 | 59.2 | 36.0 | 61.3 |
| Today's | 84.1 | 84.3 | 83.2 | 67.2 | 27.6 | 73.2 |
| Facts only | 58.1 | 60.2 | 43.5 | 59.5 | 36.2 | 57.3 |
| Place only | 83.6 | 83.7 | 83.1 | 50.2 | 50.4 | 66.9 |
| None | 49.9 | 49.8 | 50.6 | 50.1 | 50.4 | 50.0 |
| Wrong | 49.5 | 49.6 | 49.1 | 49.9 | 50.2 | 49.7 |
| Plain rule | 98.8 | 99.1 | 96.3 | 97.1 | 1.7 | 91.9 |

A new odd place cannot be foretold, so being wrong there is expected.

**Where the new chooser sent visits.** Odd places seen before went to their own meals 95.8% of the time. Usual places seen before went to the region's facts 85.9% of the time.

## Energy

Both memories gave no clear gain over none in the first 50 steps: -0.16 [-0.56, +0.24]. Means per visit:

| | Both | Today's | Facts only | Place only | None | Wrong |
|---|---|---|---|---|---|---|
| First 50 steps | 10.41 | 10.68 | 10.32 | 10.75 | 10.57 | 10.17 |
| Whole visit | 43.70 | 43.81 | 43.60 | 43.75 | 43.57 | 43.25 |

## Filling the memory

First meal right, %, by the number of earlier visits to the region (0 to 15).

- **Both (half-life 8):** 51, 56, 61, 62, 58, 62, 63, 60, 60, 61, 56, 57, 56, 54, 54, 54.
- **Today's (half-life 2):** 51, 56, 62, 62, 60, 63, 63, 61, 60, 62, 57, 60, 58, 59, 59, 59.

With half-life 8, first meals got worse once a region had been visited more than about 6 times, from 63% to 54%. With half-life 2 the drop was smaller, from 63% to 59%.

## After the rules were reversed

First meal right, %, in blocks of 4 visits to a region.

| Memory | Returns | New places |
|---|---|---|
| Both | 50, 56, 57, 57 | 46, 50, 50, 52 |
| Today's | 27, 34, 38, 43 | 44, 55, 65, 73 |
| Facts only | 45, 50, 50, 53 | 46, 50, 50, 52 |
| Place only | 27, 33, 39, 43 | 51, 50, 51, 49 |

With half-life 8, new places stayed near chance for all 16 visits after a reversal.

## In the program

The program's memory and chooser are unchanged. Separately from the experiment, two table columns that were cut off on Windows were widened (network weight counts and the claim numbers of stage 1). Checked on the Windows PC: 87 tests passed, and over 100 visits the program and the study code still agreed.
