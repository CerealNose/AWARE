# Stage 3b results

**All six pass rules were met on the one scored round.** At places it had never visited, a frozen agent's first meal was right 85.4% of the time [80.7, 90.1], using facts counted from meals at other places. The mark was 80%. With no facts it was 50.1%, and with facts filed under the wrong traits 49.1%.

**Read the pass together with this.**

- **A plain counting rule does much better than the agent.** Reading the same facts, it was right 100% of the time. The result shows that a frozen network can be steered at new places by facts from old ones. It does not show that it reads them well.
- **The forgetting is engineered, not learned.** Old meals count half after every 2 visits, a setting chosen by hand on practice data. With old meals never halved, the score 16 visits after the rule was reversed was 49.6%, not 84.8%. Counting old evidence for less is a known way to follow changing rewards ([Garivier and Moulines 2008](https://doi.org/10.48550/arXiv.0805.3415)).
- **Two earlier practice runs failed the rule-change mark.** The half-life was changed after them. Both are [recorded below](#practice-runs).
- **Recovery is slow, and out-of-date facts do harm.** Straight after the reversal 14.6% of first meals were right, 51.2% after 4 visits and 66.0% after 8.
- **One network alone would have missed T5.** Network 12 fell 5.6 points, more than the 5 allowed. The rule is on the mean of five, which fell 0.6.
- **The energy gain is small:** +0.29 in the first 50 steps, on 10.58 with no facts.

Rules: [STAGE3B.md](STAGE3B.md), published before formal scoring (commit `dbb18d3`). The five version-B networks of [Stage 1b](RESULTS_1B.md), seeds 11 to 15, weights frozen. They are small recurrent agents trained with proximal policy optimisation ([Schulman 2017](https://doi.org/10.48550/arXiv.1707.06347)). For each seed, 64 regions with 16 visited and 16 new places, drawn for this run only. One RTX 3060. Intervals are 95% t intervals over seeds.

## Pass rules

| Rule | Needed | Found | Counting rule, same case | Result |
|---|---|---|---|---|
| T1. First meal right, true facts | mean at least 80% | 85.4% [80.7%, 90.1%] | 100% | pass |
| T2. First meal right, no facts | 45% to 55% | 50.1% [48.4%, 51.8%] | 50.0% | pass |
| T3. First meal right, facts under the wrong traits | 45% to 55% | 49.1% [46.7%, 51.5%] | 48.8% | pass |
| T4. Early energy, true minus none | lower limit above 0 | +0.29 [+0.19, +0.39] | does not apply | pass |
| T5. First meal right 16 visits after the reversal | no more than 5 points below T1 | 84.8% [79.0%, 90.6%], 0.6 below | 100% | pass |
| T6. Identical after restart | difference at most 0.000001 | difference 0 | does not apply | pass |

## Every seed and control

First meal right at new places, %. The last column is T1 minus the previous one.

| Seed | True facts | No facts | Wrong traits | 16 visits after reversal | Fall |
|---|---|---|---|---|---|
| 11 | 86.0 | 51.9 | 50.6 | 85.0 | 1.1 |
| 12 | 87.1 | 50.1 | 51.7 | 81.5 | **5.6** |
| 13 | 81.4 | 49.7 | 47.7 | 81.3 | 0.1 |
| 14 | 81.8 | 50.7 | 47.1 | 83.5 | -1.7 |
| 15 | 90.5 | 48.1 | 48.6 | 92.7 | -2.2 |
| **Mean** | **85.4** | **50.1** | **49.1** | **84.8** | **0.6** |
| Counting rule | 100 | 50.0 | 48.8 | 100 | 0 |

Energy gained in the first 50 steps:

| Seed | True | None | Wrong traits | True minus none |
|---|---|---|---|---|
| 11 | 10.80 | 10.43 | 9.90 | +0.37 |
| 12 | 10.65 | 10.45 | 10.03 | +0.20 |
| 13 | 10.69 | 10.48 | 10.31 | +0.22 |
| 14 | 10.58 | 10.21 | 10.05 | +0.37 |
| 15 | 11.61 | 11.32 | 10.38 | +0.29 |
| **Mean** | **10.86** | **10.58** | **10.13** | **+0.29** |

Energy gained over the whole life (no pass mark):

| Seed | True | None | Wrong traits | True minus none |
|---|---|---|---|---|
| 11 | 43.67 | 43.12 | 42.53 | +0.55 |
| 12 | 43.82 | 42.98 | 42.78 | +0.84 |
| 13 | 43.86 | 43.19 | 42.81 | +0.67 |
| 14 | 43.62 | 42.09 | 42.86 | +1.54 |
| 15 | 47.28 | 46.37 | 46.00 | +0.90 |
| **Mean** | **44.45** | **43.55** | **43.40** | **+0.90** |

Network 15 gathers more than the others in every case, with or without facts. At least 99.8% of lives ate in every case. The reader trusted the deciding trait most in 99.9% of regions.

**Restart.** The saved readers and facts were loaded in a new process. All 61 figures of each seed came out identical.

## The rule reversed

In the same regions the rule was reversed, further places were visited, and the same new places were scored again. First meal right, %:

| Case | Mean [95%] | 11 | 12 | 13 | 14 | 15 | Counting rule |
|---|---|---|---|---|---|---|---|
| Straight after, nothing seen since | 14.6 [9.9, 19.3] | 14.0 | 12.9 | 18.6 | 18.2 | 9.5 | 0 |
| 4 visits, old meals halved | 51.2 [48.1, 54.3] | 50.1 | 47.9 | 52.8 | 54.3 | 50.9 | 64.7 |
| 8 visits, old meals halved | 66.0 [53.6, 78.4] | 63.5 | 61.2 | 75.6 | 76.6 | 53.1 | 97.2 |
| 16 visits, old meals halved | 84.8 [79.0, 90.6] | 85.0 | 81.5 | 81.3 | 83.5 | 92.7 | 100 |
| 4 visits, never halved | 45.8 [40.6, 51.0] | 48.1 | 47.3 | 43.3 | 39.9 | 50.5 | 2.2 |
| 8 visits, never halved | 48.8 [47.2, 50.3] | 48.8 | 47.3 | 48.4 | 48.5 | 50.7 | 16.2 |
| 16 visits, never halved | 49.6 [47.6, 51.6] | 49.2 | 47.0 | 49.9 | 51.1 | 50.8 | 50.2 |

The visits that fill the store start from the blank state. Their first meal was right 48.6% of the time [46.1, 51.0], as expected of a guess.

**Engineered forgetting is not learned forgetting.** Recovery here comes from the program discounting old meals at a fixed rate. Neither the network nor the reader noticed a change or decided to forget. H8, which is about the network's weights, was not tested. A system that learns for itself how fast to discount old evidence is a separate future experiment with its own pass rules.

## Practice runs

All with network 11 on practice regions, which are never scored.

| | Run 1 | Run 2 | Run 3 |
|---|---|---|---|
| Old meals count half after | 8 visits | 8 visits | 2 visits |
| Rule reversals during training | no | yes | no |
| New places, true facts | 81.3% | 80.5% | 82.1% |
| 16 visits after reversal | 52.5%, fail | 50.2%, fail | 84.5%, met |

Run 2 tested whether the reader needed to see rules change while training. It did not help. The facts then showed why: a visit holds about seven good meals for each harmful one, so with slow halving both berries went on looking good long after a reversal. Run 3 changed only the half-life. No pass mark changed at any point. Details are in [STAGE3B.md](STAGE3B.md). The code and settings of runs 1 and 2 are in `results/mind_stage3b/practice_code/`.

## The check made afterwards

`tools/verify_stage3b.py` computed 330 figures again on the same card, with its own life loop, counting, shuffle, counting rule and pass rules T1 to T5. **329 agreed and one did not.** Network 12's whole-life energy 8 visits after the reversal was 43.63 against 43.77 in the run. The five pass rules it checks came out the same, and no pass rule uses that figure. The run's figure is the one in the tables.

The cause was traced with `tools/stage3b_mismatch.py`. The two programs round the counting differently, so the starting states differ by up to 0.000003. With the run's state, both life loops give the run's figure exactly. With the other state, one place takes a different action at step 86 of 200. All places draw berry regrowth from one random stream, so later lives differ in 994 of 1,024 places. Single lives therefore depend on the last decimal places of the starting state, and a mean can move by about this much for that reason alone.

## What this does not show

- **No concept was formed by the agent.** The program does the counting and is told each place's region and traits. The reader treats every trait alike, which builds in that one may matter more than the rest.
- **Stage 3 is not finished.** Forgetting is set by hand, and nothing protects the network's weights: H8 stands as it was.
- The agent living in the laboratory does not use these facts.
- One valley, three yes-or-no traits, one deciding trait per region, two berries, one network design, one graphics card.
- Nothing here bears on awareness.

## Related work

No new method is claimed. These are the closest pieces of work and how this differs.

- **Facts with counts.** [Kim et al. 2023](https://doi.org/10.1609/aaai.v37i1.25075) give an agent a store of general facts, each with a count, apart from a store of dated episodes, and train it to choose what goes where. Here the program decides what is stored and counts it by trait, and only the reading is learned. Their task is answering questions about a room, so the numbers do not compare.
- **Inferring a hidden rule.** In the Alchemy benchmark, the agents that [Wang et al. 2021](https://doi.org/10.48550/arXiv.2102.02926) tested scored close to a random strategy and far below an ideal observer. The result here does not answer that, since much of the inference is done by the program.
- **Which feature matters.** When one feature of several decided the reward, people's choices were fitted better by models that narrow attention to a few features than by full Bayesian inference ([Niv et al. 2015](https://doi.org/10.1523/JNEUROSCI.2978-14.2015); [Wilson and Niv 2012](https://doi.org/10.3389/fnhum.2011.00189)). The reader here is not a model of this.
- **Forgetting by discount.** Discounted UCB shrinks each past reward by a fixed factor for every step since it arrived, to follow reward odds that change suddenly ([Garivier and Moulines 2008](https://doi.org/10.48550/arXiv.0805.3415)). The half-life here is the same kind of discount, counted in visits and applied to a table of counts.
- **Learning how fast to forget.** In a number-guessing task, people's learning rate jumped when the hidden average moved and fell again as evidence built up ([Nassar et al. 2010](https://doi.org/10.1523/JNEUROSCI.0822-10.2010); see also [Behrens et al. 2007](https://doi.org/10.1038/nn1954) (not read in full)). A learned forgetting rule would aim for that behaviour. Stage 3b does not test it.

## The memory screen

![The memory screen: facts about one region's traits, the meals behind one of them, the reader's starting state and the pass rules](../screenshots/16-claims.png)

Network 11, region 0, new place 0, before any reversal: the first of each, not picked for its result. The two first-meal shares come from 200 layouts made for the screen, not from the scored places.

## Limits of the check

- The verify script has the same author as the experiment, so it is a re-measure and not an independent replication.
- The file digests printed by the scored run match those published with the rules.
- The scored run took 54 minutes. Its records, and those of the practice runs, are in `results/mind_stage3b/`.

## To reproduce

```
python -m aware_mind.stage1b       # makes the networks
python -m aware_mind.stage3b       # five readers, scoring, restart check
python tools/verify_stage3b.py
python tools/stage3b_mismatch.py
python -m aware_mind.gui --core results/mind_stage1b/core.pt   # Memory screen, second tab
```

The trained networks, readers and stored facts are not in the repository. Networks trained again, above all on another card, need not give the same figures.
