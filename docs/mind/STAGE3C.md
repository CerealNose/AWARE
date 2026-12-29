# Stage 3c · Can a network learn mirrored moves without losing the first world?

**Protocol, published before formal scoring · 29 December 2026.** No scored Stage 3c results are reported here. Every figure below comes from one network that is never scored.

## Question

[Stage 1b](RESULTS_1B.md) tested forgetting (H8): after 60 updates in a world with mirrored moves (up and down, left and right swapped), how much first-world energy is kept? Version B kept 26%. In those runs the mirrored world was never learned (energy about 0.1, against about 42 in the first world), so H8 measured damage only. A frozen network would pass it. Stage 3c asks for both: **keep the first skill and learn the second**, in one small network.

## Design

- **Networks.** Copies of the five version-B networks from Stage 1b, seeds 11 to 15. The saved originals are not written to.
- **Training.** 600 updates in the mirrored world, 256 new lives per update, the losses of Stage 1b version B, learning rate 3e-4 falling in a straight line to a tenth of that. Training seed: network seed + 600.
- **Stored lives.** Before any mirrored training, each original network lives 1,024 lives in the first world (seed 70000 + seed). Its action chances, values and predictions are recorded at every step.

Each network is trained four ways:

| Way | What is added to training | Role |
|---|---|---|
| No protection | Nothing | Baseline |
| Rehearsal, strength 0.3 | 256 stored lives per update (drawn with seed 80000 + seed). The network is held to its old action chances (KL), values (squared error, weighted 0.5) and predictions of the next view and outcome (KL) | **Judged** |
| Weight penalty, strength 400 | Strength / 2 × Σ F (weight − old weight)², where F is the diagonal Fisher information of the policy from 2,048 draws of stored steps (seed 90000 + seed) | Comparison, picked by the written rule |
| Weight penalty, strength 40 | The same | **Additional comparison, added after seeing the practice results** |

## Measures

On 1,024 lives of 200 steps per test, not used before (seed 1700000 + 10 × network seed), in both worlds, before training and after 60 and 600 updates:

- **Energy** gained over a whole life.
- **Good choices after a rule change:** share of meals 3 to 10 after a change that were the good kind.
- **Outcomes foreseen:** mean of the shares of fed and harmed meals predicted correctly.

**Kept** is first-world energy after 600 updates divided by first-world energy before. **Mirrored share** is mirrored-world energy after 600 updates divided by the same figure. Curves of both energies are also recorded every 20 updates, on 256 other lives (seed 1650000 + seed).

## Pass rules

All three must hold. They judge rehearsal only. Means are over the five seeds.

| Rule | Pass condition |
|---|---|
| M1 | Kept: mean at least 80% |
| M2 | Mirrored share: mean at least 80% |
| M3 | Kept, rehearsal minus no protection, paired by seed: lower limit of the 95% t interval above zero |

The 80% marks and the need to beat no protection are those of the plan approved before the first practice run. None has been changed.

**H8 is also reported, unchanged:** 60 updates with its own step-size schedule and no protection, on the new lives and on Stage 1b's lives. It is not the same as the 60-update reading of the longer runs, whose step size has barely fallen by then.

**Both weight-penalty strengths are reported, whatever they show.** Neither has a pass mark.

## One scored round

Once scoring begins, nothing is changed: no code, setting, strength or pass rule. Every seed and way of training is reported, failures included. Any miss is a recorded fail. If the run is interrupted for a technical reason, finished trainings are kept, an unfinished one starts again from the original network with the same seeds, and this is reported.

## Practice

Version-A network 11, which is never scored, on its own test lives (seed 1600000). First-world energy before training was 43.7.

| Way | Strength | First world after | Mirrored world after | Kept | Mirrored share |
|---|---|---|---|---|---|
| No protection | – | 0.0 | 42.0 | 0% | 96% |
| Rehearsal | **0.3** | 36.8 | 41.7 | 84% | 95% |
| Rehearsal | 1 | 37.0 | 0.8 | 85% | 2% |
| Rehearsal | 3 | 41.7 | 0.3 | 95% | 1% |
| Weight penalty | **40** | 41.5 | 0.1 | 95% | 0% |
| Weight penalty | **400** | 3.5 | 0.1 | 8% | 0% |
| Weight penalty | 4000 | 43.8 | 0.0 | 100% | 0% |

Strengths in bold are the ones scored.

**How the strengths were chosen.** The rule, written into the code that ran the practice: for each method, take the strength whose smaller share (kept or mirrored) is largest. For rehearsal it picked 0.3, the only strength that met both marks.

**The rule worked poorly for the weight penalty.** No penalty strength learned the mirrored world, so the smaller share was close to zero for all three, and the rule chose between them on differences of about 0.1 energy. It picked 400, which also lost the first world: it held it for about 200 updates, then lost it without gaining the mirrored one. Why was not established. 400 is kept as the rule's pick. 40 was added afterwards, because it kept 95% of the first world in practice and is the weakest penalty tried. It was chosen with knowledge of the practice results and should be read that way.

## What limits any result

- Rehearsal needs stored lives from the first world, and they are recorded before the change. So the method is told, in effect, when the world is about to change.
- 0.3 is the lowest rehearsal strength tried and the only one that met both marks. No lower one was tried.
- Practice used one network, of version A. The scored networks are version B.
- A pass would concern these two small worlds only. It would say nothing about awareness.

## Related work

Rehearsal here is the behaviour-copying part of [CLEAR (Rolnick et al., 2019)](https://doi.org/10.48550/arXiv.1811.11682), with copying of predictions added. It does not reproduce CLEAR, which also learns from replayed experience and needs no marked change of task. The weight penalty follows [elastic weight consolidation (Kirkpatrick et al., 2017)](https://doi.org/10.1073/pnas.1611835114). [Caccia et al. (2023)](https://doi.org/10.48550/arXiv.2205.14495) combine replay with a memory network that works out the task for itself. [Ehret et al. (2021)](https://doi.org/10.48550/arXiv.2006.12109) report that weight penalties are harder to balance in memory networks.

## Code used

The first twelve characters of each file's SHA-256, with line endings read as LF. The scored run prints the same values. The code is to be published with the results.

| File | Digest |
|---|---|
| `configs/mind_stage3c.json` | `22e145b03598` |
| `aware_mind/world.py` | `e4035e2e343e` |
| `aware_mind/core.py` | `8281ce8f59e7` |
| `aware_mind/learn.py` | `06a3fcfff681` |
| `aware_mind/evaluate.py` | `128195b2c77d` |
| `aware_mind/stage3.py` | `90a8443823df` |
| `aware_mind/stage3c.py` | `1490abac9eb8` |
| `tools/verify_stage3c.py` | `3ee575f369c4` |

The practice run used `stage3c.py` `2265742f8340` and a configuration with no strengths fixed (`7dcae73de49d`). Since then the two strengths were written in and the second penalty comparison was added. The other files listed are unchanged.
