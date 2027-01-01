# Stage 3h · Does a map of seen cells help the agent?

**Protocol, published before formal scoring · 1 January 2027.** No scored Stage 3h results are reported here. The practice figures below come from lives that are not used for scoring.

## Question

In [Stage 4b](RESULTS_4B.md) a helper that headed for a remembered good berry added 17% and 19% to an agent's energy. That helper was told where every wall was and which berry was good. **Can an agent that keeps a map of only what it has seen earn more than the same agent without one?**

## Design

- **Worlds.** Stage 4b's two walled valleys, 11 by 11 with three berries of each kind: one with six straight walls, one with four corners.
- **The map.** 25 by 25 cells around the agent, written by code from the agent's own view and its own moves: unknown, empty, wall, berry A, berry B. It is not learned. A berry stays until eaten and the agent is the only one eating, so a remembered berry or wall is still there. A cell remembered as empty may have received a new berry since.
- **Network.** The same core as the earlier agents (width 192, memory 192), with three convolution layers that read the map and add to what the core perceives.
- **Two kinds of agent.** The *map agent* keeps what it has seen. Its *twin* has the same network and the same starting weights, but its map holds only the current view.
- **Training.** From scratch, with the settings of [Stage 1b](STAGE1B.md)'s version B: 256 lives per update for 1,200 updates. If either of the first pair is still improving (its last 50 updates earn at least 3% more than the 50 ending 200 updates earlier), both are trained again for 2,400, and later pairs are trained as long as the first.

## Two checks that could stop the stage

**A fair helper, on Stage 4b's two agents.** Using only what the agent has seen and eaten, the helper leaves open the moves along a shortest way to the nearest remembered berry of the kind believed good. Stage 4b's own check lives, 1,024 in each valley:

| Valley | Unaided | Fair helper | Stage 4b's helper, which knew more |
|---|---|---|---|
| Straight walls | 23.4 | 26.1 (+11.6%) | 27.5 |
| Corners | 20.7 | 23.6 (+14.1%) | 24.7 |

The mark was 10% in at least one valley. Both passed. The corner valley gained more, so the agents are trained there.

**The first pair.** On practice lives, the map agent must earn at least 5% more than its twin, or the stage stops.

| Training | Map agent | Twin | Ahead | Added by the last updates (map, twin) |
|---|---|---|---|---|
| 1,200 updates | 23.6 | 21.0 | +12.6% | +4.3%, +3.2% |
| 2,400 updates | 26.1 | 23.2 | +12.5% | +1.1%, +0.3% |

Both were still improving at 1,200, so both were trained again from scratch for 2,400, where they had levelled off. The mark was met. All five pairs are therefore trained for 2,400.

## Scoring

Five pairs (seeds 11 to 15), all trained alike. Each agent lives 1,024 lives of 200 steps in five settings, on seeds not used before (7,200,000 + 1,000 × setting number + network seed).

| Setting | What differs from training |
|---|---|
| **As trained** | Nothing. The only setting with pass rules |
| Other walls | The other valley's wall shape |
| More walls | 9 straight or 6 corner pieces |
| Larger | 13 by 13, four berries of each kind, more walls |
| Two changes | The good berry changes twice, not once |

In each setting, four things are measured: the map agent; its twin; the map agent given the map from another world's life; and a hand-written rule that uses the map (to the nearest remembered good berry, otherwise to the nearest unseen cell). The rule is reported, not a pass mark.

## Pass rules

All three must hold, on the setting as trained. Gains are energy relative to the twin, over the five pairs.

| Rule | Pass condition |
|---|---|
| P1 | Map agent: mean gain at least 5% |
| P2 | Map agent: lower limit of the 95% t interval above zero |
| P3 | Map agent given another world's map: lower limit of the 95% t interval not above zero |

## One scored round

Once scoring begins, nothing is changed. Every seed and setting is reported, failures included. Any miss is a recorded fail. The scoring program refuses to run a second time once it has saved its result.

## What changed before this was published

- **The graphics card check.** The approved plan said to read the card's free memory through PyTorch. Under Windows that reading does not include other programs: with a second process holding 6 GB, it still showed 1.0 GB. The check now uses Windows' own counter, which showed 1.5 GB before, 7.6 GB during and 1.5 GB after, and stopped the run as it should. `nvidia-smi` on this computer lists only the other card.
- **The scoring seed.** A rehearsal before training ran every step at a tiny size, scored round included (six updates, 16 lives), on seeds starting at 7,100,000. Nothing was chosen from it. The real round was moved to 7,200,000 so that it uses lives no run has played, and the rehearsal now has seeds of its own.

## What limits any result

- The map is written by code. A pass would show that the agent can use such a map, not that it learned to remember.
- Berries stay put until eaten, which favours memory.
- One training valley, five pairs, small worlds. Nothing here bears on awareness.

## Related work

Giving an agent a memory laid out as a 2D map is not new. [Parisotto and Salakhutdinov (2017)](https://doi.org/10.48550/arXiv.1702.08360) let the agent learn what to write into such a map and found it solved more held-out mazes than an LSTM or a memory-network agent. Here the writing is fixed code, which is the simpler question to answer first.

## Runs so far

All training is on one RTX 3060. The first pair took from 01:15 to 08:10 on 1 January, both lengths included; one agent trained for 2,400 updates takes about 135 minutes. The other four pairs started at 08:10. When this was written, pairs 12 and 13 had finished, each with the map agent 9.6% ahead of its twin on practice lives (26.0 against 23.8, and 25.7 against 23.4), and pairs 14 and 15 were still to finish.

## Code used

The first twelve characters of each file's SHA-256, with line endings read as LF. The scored run prints the same values. The code is published with this protocol.

| File | Digest |
|---|---|
| `configs/mind_stage3h.json` | `17b358aa515f` |
| `aware_mind/world.py` | `e4035e2e343e` |
| `aware_mind/maze.py` | `7ef3df19df23` |
| `aware_mind/core.py` | `8281ce8f59e7` |
| `aware_mind/learn.py` | `40aa241c5326` |
| `aware_mind/stage3.py` | `90a8443823df` |
| `aware_mind/stage4.py` | `3ec0d56ab722` |
| `aware_mind/stage4b.py` | `737be2796ea7` |
| `aware_mind/mapmemory.py` | `66bbd1b4960d` |
| `aware_mind/stage3h.py` | `f707e3d36144` |

Training ran before the scoring seed and the rehearsal line were changed, with `configs/mind_stage3h.json` at `d5d1879dec62` and `aware_mind/stage3h.py` at `56c642b26706`. Neither change touches training.
