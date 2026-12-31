# Stages 3e and 3f · Learned forgetting: both stopped at their early check

**31 December 2026.** No forgetting rule was built, no reader was trained and nothing was scored. Each stage had a stop rule, fixed in its plan before the check ran but not published before it. Both rules fired.

All figures are the share of right first choices at new places, from the frozen Stage 1b network 11 on 256 practice regions per condition. A meal behaves as the region's rule says 75% of the time, and only the first three meals of a visit are stored. The "half-life" is the number of visits after which the counting rule gives an old meal half its weight.

## Stage 3e: is one fixed speed enough?

Changes came on a regular timetable: never, every 16 visits, or every 6. The stage was to stop if one half-life came within 8 points of each condition's own best.

| Changes | Best fixed half-life | Half-life 4 |
|---|---|---|
| never | 96.2% (32 visits) | 93.4% |
| every 16 visits | 71.6% (1 visit) | 65.0% |
| every 6 visits | 54.9% (0.5 visits) | 48.1% |

**Stopped.** Half-life 4 was at most 6.8 points behind. Resampling regions, 95% of draws fell between 6.2 and 7.7, and 1% were over the line.

Looked at after the stop, so exploratory: the best single half-life on average was 2 (87.7%, 69.8%, 49.6%). A reference told when each change happened scored 96.2%, 82.1% and 65.6%, a gain of 12.2 points on average.

The stop rule compared only fixed speeds with each other. It could not say what a rule that changed speed within a life might gain, and a regular timetable can be learned instead of noticed. Stage 3f asked again with both points mended.

[Check](../../results/mind_stage3e/feasibility.txt) · [after the stop](../../results/mind_stage3e/headroom.txt) · [load test of the second graphics card](../../results/mind_stage3e/load_test/load_test.txt), which passed.

## Stage 3f: could spotting changes win?

Changes came at unpredictable times: before each visit, a region changed with chance 0, 1 in 16 or 1 in 6. The check set the best single half-life against an exact observer that is given the chance of a change, but not the times, and can only forget: after a change it takes any of the six possible rules to be as likely as any other. The stage was to stop unless that observer was at least 8 points ahead.

| Changes | Single half-life 4 | Observer that only forgets | Observer that knows a change swaps the berries | Told the change times |
|---|---|---|---|---|
| never | 93.6% | 97.6% | 97.6% | 96.3% |
| 1 in 16 | 73.6% | 79.2% | 83.9% | 84.4% |
| 1 in 6 | 61.0% | 65.6% | 70.8% | 72.6% |

The plan did not say whether "never" counts in the average, so both were judged. The second reading was added after a rehearsal with an untrained network on 8 regions and before the run on the trained one.

| Average over | Best single half-life | Gain of the observer that only forgets | 95% of resamples |
|---|---|---|---|
| all three conditions | 4 | 4.8 points | 4.4 to 5.2 |
| the two changing ones | 2 | 4.1 points | 3.6 to 4.6 |

**Stopped, on either reading.** The learned rule would have had to beat the best single half-life by 5 points to pass. An exact observer that only forgets did not manage that on the changing conditions, so the rule would very likely have failed.

Limits of the check:

- The observer has the six possible rules and the 75% built in, so part of its lead is better reading of the meals, not better forgetting. Where nothing changed it was still 1.3 points ahead of the counting rule that never forgets.
- It is not a strict ceiling for every forgetting rule, because its picture of a change is wrong: a change swaps the berries. Letting its assumed rate of change suit each condition gained 4.9 points.
- The observer that knows about the swap gained 8.0 points and the reference told the change times 8.4. Both were set down to be reported only. Neither changes the verdict.

[Check](../../results/mind_stage3f/check.txt) · [figures](../../results/mind_stage3f/check.json).

## To run again

Both need the Stage 1b network 11, which is not in the repository.

```
python tools/stage3e_feasibility.py
python tools/stage3e_headroom.py
python tools/stage3f_check.py
```

Digests of the run: `forget.py` 87c12d620882 and `mind_stage3e.json` 9cc9adf10ca0; `spot.py` add54cec5a4e, `mind_stage3f.json` 8b68751dd792 and `stage3f_check.py` 7c06066e1493.

The closest prior work is in the [research review](RESEARCH.md#forgetting-when-changes-are-unannounced-added-for-stages-3e-and-3f).
