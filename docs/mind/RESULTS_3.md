# Stage 3a results

**All six pass rules were met on the one scored round.** With a place's past meals stored outside its weights, a frozen agent's first meal on a return visit was right 85.2% of the time [80.5, 89.8], against the 80% mark. With an empty store it was 49.4%, and with another place's meals 49.3%.

**Read the pass together with this.**

- **A fixed rule does far better than the agent.** The latest stored meal alone names the good berry in 99.98% of places. The result shows that a frozen network can be steered by an outside memory through its starting state. It does not show that the agent reads memory well.
- **The energy gain is small.** It was +0.37 in the first 50 steps and +0.38 over a life, on about 10.5 and 42.7 with an empty store. The whole-life interval includes zero. S5 asked only for a mean of zero or more, and one seed of five lost energy over a life.
- **An out-of-date memory hurts.** When the good berry was swapped between visits, only 15.5% of first meals were right, far worse than with no memory. The next visit, with the new meals stored, was back to 84.9%.

Rules: [STAGE3.md](STAGE3.md), published before any reader was trained for scoring (commit `b20d4da`). The five version-B networks of [Stage 1b](RESULTS_1B.md), seeds 11 to 15, weights frozen. 1,024 places for each seed, one RTX 3060. Intervals are 95% t intervals over seeds.

## Pass rules

| Rule | Needed | Found | Result |
|---|---|---|---|
| S1. First meal right, true store | mean at least 80%, lower limit above 50% | 85.2% [80.5%, 89.8%] | pass |
| S2. First meal right, empty store | 45% to 55% | 49.4% [47.8%, 50.9%] | pass |
| S3. First meal right, shuffled store | 45% to 55% | 49.3% [47.4%, 51.2%] | pass |
| S4. Early energy, true minus empty | lower limit above 0 | +0.37 [+0.19, +0.54] | pass |
| S5. Whole-life energy, true minus empty | mean 0 or more | +0.38 [-0.02, +0.77] | pass |
| S6. Identical after restart | difference at most 0.000001 | difference 0 | pass |

## Every seed and control

First meal right on the return visit, %:

| Seed | True store | Empty store | Shuffled store |
|---|---|---|---|
| 11 | 83.0 | 49.5 | 49.7 |
| 12 | 85.4 | 51.1 | 50.5 |
| 13 | 85.2 | 49.0 | 51.0 |
| 14 | 81.2 | 49.5 | 47.6 |
| 15 | 91.1 | 47.7 | 47.9 |
| **Mean** | **85.2** | **49.4** | **49.3** |

Energy gained in the first 50 steps:

| Seed | True | Empty | Shuffled | True minus empty |
|---|---|---|---|---|
| 11 | 10.82 | 10.25 | 10.09 | +0.57 |
| 12 | 10.81 | 10.63 | 10.32 | +0.18 |
| 13 | 10.73 | 10.31 | 10.21 | +0.42 |
| 14 | 10.60 | 10.25 | 9.89 | +0.35 |
| 15 | 11.49 | 11.18 | 10.83 | +0.32 |
| **Mean** | **10.89** | **10.52** | **10.27** | **+0.37** |

Energy gained over the whole life:

| Seed | True | Empty | Shuffled | True minus empty |
|---|---|---|---|---|
| 11 | 42.34 | 41.67 | 41.76 | +0.67 |
| 12 | 42.72 | 42.83 | 42.34 | -0.11 |
| 13 | 42.40 | 41.78 | 41.65 | +0.62 |
| 14 | 42.08 | 41.83 | 41.54 | +0.25 |
| 15 | 45.94 | 45.48 | 44.89 | +0.46 |
| **Mean** | **43.10** | **42.72** | **42.44** | **+0.38** |

99.96% of lives ate. Every first meal came before step 60, the earliest the good berry can change within a life.

**Restart.** The saved readers and stores were loaded in a new process. All 43 figures of each seed came out identical.

## Reported without a pass mark

First meal right, %:

| Case | Mean [95%] | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|
| First visit, nothing stored yet | 49.3 [47.6, 50.9] | 48.2 | 47.8 | 50.8 | 50.3 | 49.3 |
| Berry swapped between visits: that visit | 15.5 [11.1, 19.9] | 19.2 | 14.6 | 16.4 | 17.4 | 9.9 |
| Berry swapped: the visit after | 84.9 [80.5, 89.2] | 81.4 | 85.9 | 84.5 | 82.2 | 90.2 |
| After 100 other places were stored | 85.2 [80.5, 89.8] | 83.0 | 85.4 | 85.2 | 81.2 | 91.1 |

The last row equals the true-store figures by construction, because the store keeps places apart and has no size limit. It checks the code and is not evidence of retention.

## The check made beforehand

On development lives with the seed 11 network, one trained starting state for each good berry reached 77.3%, under the mark, and the network's own state after its last fed meal reached 84.2%. The reader reached 83.0% for that network on the scored places. Why it did better than the trained states was not tested.

## What this does not show

- **Stage 3 is not finished.** There is no semantic memory, and nothing protects the weights: H8 stands as it was. The [roadmap](ROADMAP.md) asks for less forgetting than H8, and that has not been attempted.
- The store is told which place it is. Recognising a place by sight was not tested.
- The agent living in the laboratory does not use the store.
- One valley, one kind of thing to remember (which of two berries), one network design, one graphics card.
- Nothing here bears on awareness.

## The memory screen

![The memory screen: stored meals of one place, the reader's starting state, and the pass rules](../screenshots/15-memory.png)

Seed 11, place 0. The good berry was swapped partway through the stored visit. The list is newest first, and the eight meals marked "yes" are the ones the reader was given. The shares on the right come from 200 layouts made for the screen, not from the scored places.

## Checks and limits

- `tools/verify_stage3.py` computed 215 figures again on the same card, with its own life loop, store reading, shuffle and pass rules S1 to S5. The largest difference was 1.8e-08 and none disagreed. S6 is the restart run above. The script has the same author as the experiment, so this is a re-measure and not an independent replication.
- The file digests printed by the scored run match those published with the rules.
- The scored run took 53 minutes. Its log and records are in `results/mind_stage3/`.

## Related work

The closest prior work found, [Ritter et al. 2018](https://doi.org/10.48550/arXiv.1805.09692), gives an agent a memory of its own earlier states and trains the gates that bring them back as part of the agent. Here the store holds meals, the agent is frozen and only a separate reader is trained.

## To reproduce

```
python -m aware_mind.stage1b       # makes the networks
python -m aware_mind.stage3        # five readers, scoring, restart check
python tools/verify_stage3.py
python -m aware_mind.gui --core results/mind_stage1b/core.pt   # Memory screen
```

The trained networks, readers and stores are not in the repository. Networks trained again, above all on another card, need not give the same figures.
