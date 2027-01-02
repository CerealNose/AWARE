# Stage 3h results

**Stage 3h passed all three pass rules on its one scored round.** In the walled valley they were trained in, agents that kept a map of what they had seen earned 10.4% more energy than twins whose map held only the current view (95% interval 9.0% to 11.8%). All five pairs were ahead. The map is written by code, so this shows that the agent can use such a map. It does not show that it learned to remember.

The rules, settings and code digests were [published before scoring](STAGE3H.md).

## Pass rules

On the setting as trained, over five pairs. Gains are energy relative to the twin.

| Rule | Needed | Measured | Result |
|---|---|---|---|
| P1: map agent, mean gain | at least 5% | +10.4% | met |
| P2: map agent, lower limit of the 95% interval | above zero | +9.0% | met |
| P3: map agent with another world's map, lower limit | not above zero | -69.5% (mean -67.5%) | met |

## All five settings

Energy per life, mean of five networks, 1,024 lives of 200 steps each. Only the setting as trained had pass rules.

| Setting | Map agent | Twin | Another world's map | Hand-written rule | Good berry chosen, map / twin |
|---|---|---|---|---|---|
| As trained | 25.9 | 23.4 | 7.6 | 12.8 | 93% / 90% |
| Other walls | 27.3 | 25.0 | 7.5 | 13.4 | 93% / 90% |
| More walls | 20.9 | 18.7 | 6.8 | 11.4 | 90% / 85% |
| Larger | 20.1 | 18.6 | 7.3 | 22.2 | 91% / 88% |
| Two changes | 21.9 | 19.4 | 6.5 | 13.8 | 82% / 80% |

Each against the twin, with its 95% interval:

| Setting | Map agent | Another world's map | Hand-written rule |
|---|---|---|---|
| As trained | +10.4% [+9.0, +11.8] | -67.5% [-69.5, -65.5] | -45.5% [-46.4, -44.5] |
| Other walls | +9.0% [+7.1, +10.9] | -70.2% [-72.6, -67.8] | -46.3% [-47.3, -45.2] |
| More walls | +11.7% [+10.6, +12.8] | -63.6% [-66.1, -61.2] | -39.4% [-40.0, -38.8] |
| Larger | +7.8% [+4.3, +11.2] | -60.5% [-64.5, -56.6] | +19.2% [+16.6, +21.8] |
| Two changes | +13.2% [-1.9, +28.3] | -66.4% [-70.2, -62.6] | -28.5% [-32.9, -24.1] |

## Where it fell short

- **In the larger valley a hand-written rule did better than the trained agents.** Reading the same kind of map, it earned 22.2 against 20.1, 10.6% more. In the other four settings it earned 37% to 51% less than the map agents. Why was not tested.
- **With two rule changes one network did worse than its twin.** Seed 15 earned 8.5% less; the other four earned 17% to 20% more. The mean is +13.2%, but its interval runs from -1.9% to +28.3%, so a gain in this setting is not established. Why seed 15 differs was not tested.
- **A wrong map is much worse than none.** Given the map from another world's life, the map agents earned 61% to 70% less than their twins. Their choices depend on what the map says, and a wrong one does harm.

## Reading it

- **The twin is the comparison that matters.** It has the same network, starting weights and training. Only what the map keeps differs.
- **The gain carried to changed walls and a larger valley**, with each interval above zero: +9.0% with the other wall shape, +11.7% with more walls and +7.8% in the larger one.
- **Seed 11 also decided that the stage would go on**, using practice lives. Without it the other four average +10.0% [+8.9, +11.1] on the scored lives (worked out after scoring).
- **Limits.** The map is written by code. Berries stay put until eaten, which favours memory. One training valley, five pairs, small worlds. The living agent does not use any of this, and nothing here bears on awareness.

## Training

On practice lives, after 2,400 updates, the five map agents earned 10.6% more than their twins (95% interval 9.0% to 12.1%). Training took about 25 hours on one RTX 3060, where the approved plan had guessed 5 to 8. Scoring took 9 minutes. The checks that let the stage go on are in the [protocol](STAGE3H.md#two-checks-that-could-stop-the-stage).

## Every network

Energy per life.

| Setting | Seed | Map agent | Twin | Another world's map | Hand-written rule | Map agent against twin |
|---|---|---|---|---|---|---|
| As trained | 11 | 26.0 | 23.2 | 7.9 | 13.0 | +12.1% |
| As trained | 12 | 25.8 | 23.5 | 7.3 | 12.9 | +9.8% |
| As trained | 13 | 25.7 | 23.2 | 8.0 | 12.5 | +10.9% |
| As trained | 14 | 25.9 | 23.6 | 7.3 | 12.7 | +10.0% |
| As trained | 15 | 25.9 | 23.7 | 7.6 | 12.8 | +9.3% |
| Other walls | 11 | 27.4 | 24.6 | 8.1 | 13.5 | +11.4% |
| Other walls | 12 | 27.2 | 25.1 | 7.2 | 13.4 | +8.4% |
| Other walls | 13 | 27.3 | 25.0 | 7.5 | 13.6 | +9.2% |
| Other walls | 14 | 27.3 | 25.1 | 7.1 | 13.3 | +8.9% |
| Other walls | 15 | 27.1 | 25.3 | 7.3 | 13.4 | +7.3% |
| More walls | 11 | 21.0 | 18.6 | 7.2 | 11.4 | +13.0% |
| More walls | 12 | 20.9 | 18.8 | 6.4 | 11.3 | +11.4% |
| More walls | 13 | 21.1 | 18.9 | 7.2 | 11.4 | +11.8% |
| More walls | 14 | 20.9 | 18.7 | 6.5 | 11.3 | +11.8% |
| More walls | 15 | 20.8 | 18.8 | 6.8 | 11.5 | +10.6% |
| Larger | 11 | 20.0 | 18.3 | 7.7 | 22.2 | +9.1% |
| Larger | 12 | 20.0 | 18.9 | 6.9 | 22.1 | +5.8% |
| Larger | 13 | 20.5 | 18.4 | 8.1 | 22.2 | +11.3% |
| Larger | 14 | 20.1 | 18.6 | 6.9 | 22.2 | +8.4% |
| Larger | 15 | 19.8 | 19.0 | 7.2 | 22.3 | +4.2% |
| Two changes | 11 | 22.9 | 19.5 | 7.0 | 14.0 | +17.4% |
| Two changes | 12 | 21.9 | 18.7 | 6.6 | 13.6 | +17.4% |
| Two changes | 13 | 21.7 | 18.1 | 6.6 | 13.9 | +19.4% |
| Two changes | 14 | 24.0 | 19.9 | 6.3 | 13.8 | +20.2% |
| Two changes | 15 | 18.9 | 20.6 | 6.0 | 13.8 | -8.5% |

## Data

[`score.json`](../../results/mind_stage3h/score.json) holds every agent in every setting, the marks and the code digests. Also: [`pairs.json`](../../results/mind_stage3h/pairs.json) and [`pair.json`](../../results/mind_stage3h/pair.json) (practice lives), [`helper.json`](../../results/mind_stage3h/helper.json) and the [log](../../results/mind_stage3h/log.txt). The trained networks are not in the repository. To repeat it: `python -m aware_mind.stage4b run` for Stage 4b's two networks, then `python -m aware_mind.stage3h run`, then `python -m aware_mind.stage3h score` after moving the saved `score.json` aside, which the program will not overwrite.
