# Both memories together · Does an individual that builds its own memory choose better?

**Protocol, published before formal scoring · 31 December 2026.** No scored results are reported here. Every figure below comes from practice lives, which are never scored.

## Question

[Stage 3a](RESULTS_3.md) showed that stored meals help an agent that returns to a place. [Stage 3b](RESULTS_3B.md) showed that meals counted by trait help at places never visited. Each was measured in its own set-up, with memory filled from visits that started blank. Here one individual keeps both, goes from place to place for many visits, and fills its memory with what it eats while already using it. Do its first choices still reach the marks?

## What is used

Nothing is trained or changed for this experiment.

- **Networks.** The five version-B networks from Stage 1b, seeds 11 to 15.
- **Place reader** (from Stage 3a): turns a place's latest 8 meals into the agent's starting state.
- **Fact reader** (from Stage 3b): turns the counts for a place's traits, within its region, into the starting state. A meal counts half as much for every 2 visits made to its region since. This half-life was chosen by hand; it is engineered forgetting, not learned.
- **The chooser** (`aware_mind/together.py`): this place's meals if there are any; otherwise its region's facts if there are any; otherwise a blank start. This is a programmed rule. Nothing learns which memory to trust.

## The world each individual lives in

- Four regions. In each, one of three yes-or-no traits, drawn at random, decides which berry is good. The other two mean nothing. The agent cannot see traits or regions; the chooser is given them.
- Every visit is one life of 200 steps at one place. The good berry does not change during a visit, and no place breaks its region's rule. The layout is drawn afresh at each visit.

**Visit order**, fixed by the seed before anything is lived:

1. 16 new places in each region, mixed together. These fill the memory and are not scored.
2. Then, mixed together: 16 further new places and 16 returns to places already seen, in each region. **The pass marks are measured here.**
3. Then every region's rule is reversed: 8 new places and 8 returns in each region. Reported without a pass mark.

That is 256 visits for each individual. There are 64 individuals for each network, from seed 7100000 + 1000 × network seed. No earlier stage used these seeds.

## Comparisons

All are lived at the same place visits, from the same starting layout and good berry. What happens next depends on each one's own actions.

| Name | Memory |
|---|---|
| Both | the chooser, as above |
| None | every visit starts blank |
| Wrong | where this place has meals, another seen place's meals are read instead; facts are filed under the traits of another place of the region |
| Place only | this place's meals, otherwise blank |
| Facts only | the region's facts, otherwise blank |
| Plain rule | no agent: what a counting rule reading the same memory as "Both" would choose |

## Measures

- **First meal right:** of the visits with a meal, the share whose first meal was the good berry.
- **Early energy:** energy gained in the first 50 steps. **Visit energy:** all 200 steps.
- **Share of visits with any meal.**

## Pass marks

All five must hold. They were fixed in the plan approved before practice. Means are over the five networks.

| Mark | Pass condition |
|---|---|
| P1 | First meal right on return visits, both memories: at least 80% |
| P2 | First meal right at new places, both memories: at least 80% |
| P3 | First meal right with no memory: 45% to 55% |
| P4 | First meal right with the wrong memory: 45% to 55% |
| P5 | Early energy, both memories minus none, paired by network: lower 95% limit above zero |

**Restart check, reported without a pass mark:** what was remembered at the reversal is saved, read back in a new process, and the later visits are lived again. A difference above 0.000001 is reported as a fault.

**What a pass changes:** the validated network becomes the app's default whatever the result. The two memories are added to the living agent only if all five marks hold.

## One scored round

Once scoring begins nothing is changed: no code, setting, network, reader or mark. Every network, comparison and mark is reported, failures included. If the run is interrupted for a technical reason it is repeated unchanged, and that is reported.

## Practice

One run at full size, on practice lives from seed 7900000 + 1000 × network seed, on an RTX 3060. All five networks. No setting was changed before or after it. Its files are in [`results/mind_together/practice`](../../results/mind_together/practice).

First meal right, per cent:

| Network | Both, returns | Both, new | None | Wrong | Place only, returns / new | Facts only, returns / new |
|---|---|---|---|---|---|---|
| 11 | 82.7 | 82.7 | 49.6 | 49.8 | 82.4 / 49.9 | 83.7 / 83.1 |
| 12 | 85.1 | 83.8 | 51.2 | 50.1 | 84.3 / 51.6 | 84.1 / 84.2 |
| 13 | 83.7 | 81.0 | 50.1 | 49.9 | 83.0 / 50.5 | 82.2 / 81.2 |
| 14 | 80.8 | 82.8 | 51.2 | 49.8 | 79.5 / 50.8 | 82.5 / 82.9 |
| 15 | 89.9 | 92.0 | 49.7 | 49.9 | 89.9 / 49.4 | 92.0 / 91.7 |

| Mark | Practice figure (95% interval) |
|---|---|
| P1 returns | 84.4% [80.2, 88.7] |
| P2 new places | 84.5% [79.1, 89.9] |
| P3 none | 50.4% [49.4, 51.3] |
| P4 wrong | 49.9% [49.8, 50.0] |
| P5 early energy, both minus none | +0.30 [+0.21, +0.39] |

The later visits, lived again from saved memory in a new process, gave every figure exactly.

**What practice already shows against the design:**

- **Place memory added nothing here.** "Facts only" did as well as "Both": 84.9% against 84.4% on returns, 84.6% against 84.5% at new places, and slightly more energy in a visit (44.32 against 44.11). One network fell just under 80% with place memory alone (79.5%).
- **Place memory did harm after the reversal.** In visits 13 to 16 after it, returns were right 37% of the time with both memories and 84% with facts only, because the chooser prefers a place's old meals to the region's newer facts.
- **The energy gain is small:** 0.54 more than no memory in a visit of 44.

The chooser is kept as it was fixed in the approved plan.

## Known limits, stated before scoring

- Place facts may make place memory add little: a region's facts already cover a place seen before.
- After a reversal the chooser still prefers a place's old meals over newer facts from the region, so return visits should be worse than "Facts only" for a while.
- The chooser, the half-life, the regions and the traits are all engineered. A pass shows that these parts work together in this world. It does not show learned memory management, understanding, or consciousness.
- The energy gain is expected to be small. Most of a visit's energy comes after the agent has found out for itself.

## Code

Digests (first 12 characters of SHA-256, line endings as LF) of the files that decide the result:

| File | Digest |
|---|---|
| `configs/mind_together.json` | `aa644e8daa07` |
| `aware_mind/world.py` | `e4035e2e343e` |
| `aware_mind/core.py` | `8281ce8f59e7` |
| `aware_mind/learn.py` | `40aa241c5326` |
| `aware_mind/memory.py` | `7002388b0509` |
| `aware_mind/semantic.py` | `4f200e84d2af` |
| `aware_mind/together.py` | `01253f3650bd` |
| `aware_mind/together_run.py` | `557a9389526b` |
| `aware_mind/stage1.py` (the intervals) | `f1c1477f5d08` |

Run with `python -m aware_mind.together_run` (practice: `--practice`; a tiny pass to find crashes: `--rehearse`). The saved networks and readers are not in the repository.
