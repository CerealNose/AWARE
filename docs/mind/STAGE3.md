# Stage 3a · Do stored meals help in places visited before?

**Pass rules, published before any reader was trained for scoring · 29 December 2026.** No Stage 3 scores are reported here.

## Question

A frozen Stage 1b agent gets its first meal on a visit right only half the time, because which berry is good is hidden and random. If its past meals are stored outside its weights, filed by place, can it choose right at its first meal when it returns?

## Design

- **Networks.** The five version-B networks from Stage 1b, seeds 11 to 15. Their weights are frozen and checked to be unchanged after training.
- **Places.** A place keeps which berry is good from one visit to the next, including a change made during a visit. Its layout is drawn afresh each visit. The store is told which place it is; recognising a place by sight is not tested.
- **Store.** Every meal is saved: place, visit, step, berry, outcome (`aware_mind/memory.py`).
- **Reader.** A small separate network turns a place's latest eight meals, in order, into the agent's starting state (two hidden layers of 64, then 192 values). With no meals it returns the blank state exactly.
- **Training, one reader per network.** Each update: 256 places are visited from the blank state, then visited again from the reader's state. Losses are those of Stage 1b version B. Only the reader's weights change. 300 updates, learning rate 0.0007 falling to a tenth. Seeds: first visit 30000 + s, second 40000 + s, sampling 50000 + s.
- **Scoring.** 1,024 places for each seed, on lives not used in training (from 950000 + 10 s). The first visit fills the store. The second visit is run three times on the same layouts and sampling seeds: with the true store, an empty store, and a shuffled store (each place gets another place's meals).

## Measures

- **First meal right:** of the lives that ate, the share whose first meal was the good kind. The share that ate, and that ate before step 60 (the earliest a rule can change), are reported too.
- **Early energy:** energy gained in the first 50 steps. **Whole-life energy:** all 200 steps.

## Pass rules

All six must hold. Intervals are 95% t intervals over the five seeds.

| Rule | Pass condition |
|---|---|
| S1 | First meal right with the true store: mean at least 80%, lower limit above 50% |
| S2 | First meal right with an empty store: mean from 45% to 55% |
| S3 | First meal right with a shuffled store: mean from 45% to 55% |
| S4 | Early energy, true minus empty store, paired by seed: lower limit above zero |
| S5 | Whole-life energy, true minus empty store: mean zero or more |
| S6 | Identical after restart: saved stores and readers reloaded in a new process give every figure again, within 0.000001 |

Any miss is a recorded fail. There is one scored round: nothing is tuned further on these places.

## Reported without a pass mark

- **A changed place.** The good berry is swapped between visits. Scored on that visit, when the store is out of date, and on the next one.
- **Crowding.** Scored again after 100 other places have been stored. The store keeps places apart and has no size limit, so this should be identical by construction. It checks the code and is not evidence of retention.
- **The store alone.** The share of places where the latest stored meal names the good berry. No agent uses this.

## Check that a pass is possible

Run before these rules were written, on development lives (from 960000) that are never scored, with the seed 11 network and 1,024 places.

| Starting state on the return visit | First meal right | Early energy | Whole-life energy |
|---|---|---|---|
| Blank | 50.4% | 10.28 | 41.7 |
| The network's own state after its first fed meal (place set to that berry) | 78.9% | 10.27 | 42.1 |
| The network's own state after its last fed meal | 84.2% | 10.03 | 40.3 |
| One trained state for each good berry (told the answer) | 77.3% | 10.65 | 42.2 |

A frozen network can therefore act on a starting state it did not reach in this life, and one such state passed 80%. The pass is not assured. The trained states, the closest to what the reader will do, stayed under 80% (300 updates, as for the reader). Borrowing the network's own earlier state did not raise early energy, so passing S1 would not by itself pass S4. These results are from one network. The design and the rules were not changed after seeing them.

## Code used

The first twelve characters of each file's SHA-256, with line endings read as LF. The scored run prints the same values. The code is published with the results.

| File | Digest |
|---|---|
| `configs/mind_stage3.json` | `dfd8d9ede51c` |
| `aware_mind/world.py` | `e4035e2e343e` |
| `aware_mind/core.py` | `8281ce8f59e7` |
| `aware_mind/learn.py` | `71eeea3078da` |
| `aware_mind/memory.py` | `7002388b0509` |
| `aware_mind/stage3.py` | `90a8443823df` |

## What this cannot show

It tests recall of past meals for a named place. It is not semantic memory, place recognition, protection of the weights from forgetting (H8 stays unsolved), or anything about awareness.

The closest prior work found, [Ritter et al. 2018](https://doi.org/10.48550/arXiv.1805.09692), recalls an agent's own stored state with a memory trained together with the agent. Here the agent is frozen and only a separate reader is trained.
