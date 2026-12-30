# Stage 3d · Does rehearsing a wider set of stored lives keep the first world?

**Protocol, published before formal scoring · 30 December 2026.** No scored Stage 3d results are reported here. The practice figures below come from one network that is never scored.

## Question

[Stage 3c](RESULTS_3C.md) did not pass: with rehearsal, networks kept 69% of their first-world energy and earned 64% of it in the mirrored world, against marks of 80% for both. An [exploratory diagnosis](DIAGNOSIS_3C.md), made after scoring, found that in some lives the network took the first world for the mirrored one, pushed into walls and ate almost nothing. The stored lives used for rehearsal came from networks that hit walls on 0.2% of moves, so they may have said little about what to do in that situation.

Stage 3d tests this. **If the stored lives include random moves, does rehearsal keep the first world while the network learns the mirrored one?** The explanation has not been tested by training before.

## Design

- **Networks.** Six new first-world networks, trained as version B was in [Stage 1b](STAGE1B.md): 600 updates, 256 lives per update. Seeds 16 to 20 are scored; seed 21 is for practice only. Each is used whatever it scores. First-world energy after training was 43.0, 41.6, 42.9, 42.1 and 42.2 for the scored five, and 43.5 for the practice network.
- **Training in the new world.** 1,200 updates (Stage 3c used 600, and the mirrored world was still being learned at the end), 256 new lives per update, the losses of Stage 1b version B, learning rate 3e-4 falling in a straight line to a tenth of that. Training seed: network seed + 800.
- **Stored lives.** 1,024 first-world lives per network, made before any further training (seed 70000 + seed). The original network's action chances, values and predictions are recorded at every step.

Each scored network is copied and trained three ways:

| Way | Stored lives and training | Role |
|---|---|---|
| Own moves | Rehearsal of lives the network lived by its own choices, as in Stage 3c | Comparison |
| Random moves | Rehearsal of lives in which each move was, with a chance of 40%, replaced by one drawn evenly from the five. The targets are what the original network gives while reading those lives | **Judged** |
| Both worlds | No stored lives. Half of the 256 valleys in each update are mirrored and half are not | Ceiling, reported only: it needs the first world during training |

Rehearsal is as in Stage 3c: 256 stored lives per update (drawn with seed 80000 + seed), strength 0.3, the value carried over without further tuning.

## Measures

On 1,024 lives of 200 steps, not used before (seed 2,000,000 + 10 × network seed), in both worlds, before further training and after 600 and 1,200 updates:

- **Energy** gained over a whole life.
- **Good choices after a rule change** and **outcomes foreseen**, as in Stage 3c.
- **Which world the network expects.** After step 40 of a life, each move on which the plain and the mirrored shift would show different things, and the network's next-view prediction matches one of them better, counts as telling. A life expects the wrong world if the other world is predicted on more than 80% of its telling moves. Lives with fewer than five telling moves are counted apart.

**Kept** is first-world energy after 1,200 updates divided by first-world energy before. **Mirrored share** is mirrored-world energy after 1,200 updates divided by the same figure. Curves of both energies are recorded every 50 updates on 256 other lives (seed 1,950,000 + seed).

## Pass rules

All three must hold. They judge the random-moves store only. Means are over the five seeds.

| Rule | Pass condition |
|---|---|
| N1 | Kept: mean at least 80% |
| N2 | Mirrored share: mean at least 80% |
| N3 | Kept, random moves minus own moves, paired by seed: lower limit of the 95% t interval above zero |

The 80% marks are those of Stage 3c, unchanged.

**Prediction, reported but not a pass rule.** Fewer first-world lives will expect the mirrored world with random moves stored than with own moves stored (upper limit of the paired 95% interval of the difference below zero). If energy recovers and this does not happen, the explanation above is wrong.

## One scored round

Once scoring begins, nothing is changed: no code, setting, share or pass rule. Every seed and way of training is reported, failures included. Any miss is a recorded fail. If the run is interrupted for a technical reason, finished trainings are kept, an unfinished one starts again from the original network with the same seeds, and this is reported.

## Practice

Network 21, which is never scored, on its own test lives (seed 1,900,000). Its first-world energy before further training was 43.5.

| Way | First world after | Mirrored world after | Kept | Mirrored share | Kept and mirrored share at 600 updates | Wrong-world lives |
|---|---|---|---|---|---|---|
| Own moves | 32.7 | 45.1 | 75% | 104% | 71% and 96% | 24% |
| Random moves, 20% | 35.2 | 45.6 | 81% | 105% | 87% and 99% | 19% |
| Random moves, **40%** | 37.9 | 45.1 | 87% | 104% | 91% and 96% | 12% |
| Both worlds | 46.4 | 43.5 | 107% | 100% | 98% and 85% | 0% |

The share in bold is the one scored.

**How the share was chosen.** The rule, written into the code before practice began: of the two stores with random moves, take the one whose weaker share (kept or mirrored) is larger; score nothing unless one of them reaches 80% on both. The shares tried, 20% and 40%, were chosen by judgement. It picked 40%, whose weaker share was 87% against 81% for 20%. Both reached the two marks. 40% is the largest share tried. Its kept share was lower after 1,200 updates than after 600.

## Runs so far

All networks and practice runs were made on one RTX 3060. A second card stopped responding before the first run: one start meant for it ran on the processor instead, and was stopped before it saved any network. The code now refuses to start in that case. Network 21's first start was stopped after 100 updates and begun again from the start, and reached the same energy at update 100.

## What limits any result

- The method needs stored lives from the first world, recorded before the change. So it is told, in effect, when the world is about to change.
- The random moves are put there by the experimenter. The network does not choose to explore, and nothing here is learned forgetting.
- Rehearsal strength 0.3 was picked in Stage 3c on a version-A network. Practice here used one network.
- A pass would concern these two small worlds only. It would say nothing about awareness.

## Related work

Rehearsal here is the behaviour-copying part of [CLEAR (Rolnick et al., 2019)](https://doi.org/10.48550/arXiv.1811.11682), with copying of predictions added. Adding random moves while keeping the old network's responses as targets is close to [DART (Laskey et al., 2017)](https://doi.org/10.48550/arXiv.1703.09327), which adds noise to a demonstrator so that a learner sees where errors lead. Neither is new here. [Caccia et al. (2023)](https://doi.org/10.48550/arXiv.2205.14495) combine replay with a memory network that works out the task for itself.

## Code used

The first twelve characters of each file's SHA-256, with line endings read as LF. The scored run prints the same values. The code is to be published with the results.

| File | Digest |
|---|---|
| `configs/mind_stage3d.json` | `441efc39d2c5` |
| `aware_mind/world.py` | `e4035e2e343e` |
| `aware_mind/core.py` | `8281ce8f59e7` |
| `aware_mind/learn.py` | `40aa241c5326` |
| `aware_mind/evaluate.py` | `128195b2c77d` |
| `aware_mind/baselines.py` | `84f6cf276701` |
| `aware_mind/stage3.py` | `90a8443823df` |
| `aware_mind/stage3c.py` | `1490abac9eb8` |
| `aware_mind/stage3d.py` | `74953f06d980` |
| `tools/verify_stage3d.py` | `f600272f1fab` |

`learn.py` differs from the file used for Stage 3c (`06a3fcfff681`): one option was added for building the both-worlds valleys, and its default does what the old code did. The networks and practice runs used these files with a configuration that had no share fixed (`1d479002d573`).
