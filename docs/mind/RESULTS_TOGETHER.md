# Both memories together: results

**All five pass marks were met on the one scored round.** One individual kept both memories and filled them with what it ate while using them. Its first meal was right 84.6% of the time [80.1, 89.1] on return visits and 84.7% [79.2, 90.1] at new places. The mark was 80%. With no memory it was 50.0%, and with the wrong memory 49.8%.

**Read the pass together with this.**

- **Place memory added nothing here.** With the region's facts alone, first meals were right 84.9% on returns and 84.7% at new places. The difference from both memories on returns was +0.3 points [-2.2, +2.8]. A region's facts already cover a place seen before.
- **After a rule reversal, place memory did harm.** In visits 13 to 16 after it, returns were right 37.0% of the time with both memories and 84.0% with facts only. The chooser prefers a place's old meals to the region's newer facts.
- **A plain counting rule does much better than the agent.** Reading the same memory, it was right 100% of the time.
- **The energy gain is small:** +0.30 in the first 50 steps, on 10.58 with no memory, and +0.50 in a whole visit, on 43.59.
- **The parts that manage memory are programmed.** The chooser, the half-life of the facts, the regions and the traits are all engineered. The pass shows that these parts work together in this world. It does not show learned memory management, understanding or consciousness.
- **The mark is on the mean of five networks.** At new places the lower 95% limit is 79.2%, just under 80%. Every single network was above 80% on both kinds of visit.

Protocol: [TOGETHER.md](TOGETHER.md), published before scoring (commit `a1b03a0`). The five version-B networks of [Stage 1b](RESULTS_1B.md), seeds 11 to 15, with the readers of [stage 3a](RESULTS_3.md) and [stage 3b](RESULTS_3B.md), all frozen. 64 individuals per network, 256 visits each. One RTX 3060, 02:01 to 02:30 UTC on 31 December 2026. Intervals are 95% t intervals over networks.

## Pass marks

| Mark | Needed | Found | Result |
|---|---|---|---|
| P1. First meal right on returns, both memories | mean at least 80% | 84.6% [80.1%, 89.1%] | pass |
| P2. First meal right at new places, both memories | mean at least 80% | 84.7% [79.2%, 90.1%] | pass |
| P3. First meal right, no memory | 45% to 55% | 50.0% [49.5%, 50.5%] | pass |
| P4. First meal right, wrong memory | 45% to 55% | 49.8% [49.3%, 50.2%] | pass |
| P5. Early energy, both minus none | lower limit above 0 | +0.30 [+0.24, +0.35] | pass |

**Restart check:** what was remembered at the reversal was saved, read back in a new process, and the later visits were lived again. All 122,880 figures for each network came out identical.

## Every network and comparison

First meal right, %.

| Network | Both, returns | Both, new | None | Wrong | Place only, returns / new | Facts only, returns / new |
|---|---|---|---|---|---|---|
| 11 | 82.5 | 83.6 | 50.4 | 49.7 | 82.4 / 51.0 | 83.7 / 83.8 |
| 12 | 85.3 | 83.6 | 50.0 | 50.2 | 84.3 / 50.0 | 83.5 / 83.1 |
| 13 | 83.6 | 81.6 | 49.3 | 49.9 | 83.2 / 50.5 | 81.6 / 81.3 |
| 14 | 81.1 | 82.2 | 50.3 | 49.7 | 80.1 / 50.4 | 83.4 / 83.0 |
| 15 | 90.5 | 92.3 | 50.0 | 49.3 | 90.2 / 49.1 | 92.3 / 92.2 |
| **Mean** | **84.6** | **84.7** | **50.0** | **49.8** | **84.0 / 50.2** | **84.9 / 84.7** |

Mean energy per visit, over returns and new places together:

| | Both | None | Wrong | Place only | Facts only |
|---|---|---|---|---|---|
| First 50 steps | 10.87 | 10.58 | 10.21 | 10.73 | 10.85 |
| Whole visit (200 steps) | 44.09 | 43.59 | 43.35 | 43.75 | 44.29 |

Early energy, both minus none, by network 11 to 15: +0.30, +0.23, +0.32, +0.28, +0.35. A meal was eaten in 99.98% of visits.

## Filling the memory

The first 16 new places in each region fill the memory and are not scored. First meal right with both memories, by the number of earlier visits to the region (0 to 15):

49, 61, 69, 76, 81, 84, 83, 83, 84, 83, 86, 84, 84, 86, 85, 84 (%).

A new individual starts at chance and passes 80% after about four visits to a region.

## After the rules were reversed

Reported without a pass mark. First meal right, %, in blocks of 4 visits to a region.

| Memory | Returns | New places |
|---|---|---|
| Both | 20, 26, 32, 37 | 36, 56, 73, 83 |
| Facts only | 40, 56, 75, 84 | 37, 55, 72, 83 |
| Place only | 21, 26, 33, 37 | 50, 50, 51, 50 |

With no memory or the wrong memory, every block stayed between 48% and 53%.

A better chooser would trust a place's old meals less once the region's facts disagree with them. That would be a new design and needs its own protocol. Nothing was changed after scoring.

## In the program

All five marks passed, so the program was given places and both memories. Run with no options, it now opens version B, seed 11, with the two readers, as a new individual in a new folder (`mind_state_b`). An individual saved by the earlier program is left as it was. System controls has a switch that turns memory off from the next visit.

Checked on the Windows PC:

- The 85 tests that cover AWARE-Mind passed. In Linux the whole suite of 139 passed.
- Over 100 visits, the program and the study code gave the same starting state at all 100, and the same actions and energies. The 5,223 meals kept, at 50 places, matched row for row.
- Closed in the middle of a visit and reopened, an individual carried on exactly as one that was never closed. [The figures](../../results/mind_together/app_check.json).

**The study's percentages were not measured in the program.** Its world differs: visits go on without end, no rule is ever reversed, a visit returns to a known place half the time, and an individual starts with nothing remembered. The counts on its memory screen come from one individual's own journal and are not a controlled test.

The program also no longer shows the change within a life that stage 1 tested: the good berry now stays the same for a whole visit. A new individual started with `--no-memory` still lives in the earlier world.

## Files

[`results/mind_together`](../../results/mind_together): `summary.json`, one file per network, `reload.json`, the run log, the practice run and the check of the program (`app_check.json`). Run with `python -m aware_mind.together_run`. The saved networks and readers are not in the repository.
