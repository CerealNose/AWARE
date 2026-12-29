# Stage 1 results

A follow-up with longer training and balanced meals is reported in [Stage 1b](RESULTS_1B.md).

**No configuration was validated under the rule fixed in advance.** All four learned to forage and to adapt within a life, in familiar and unfamiliar worlds. All four missed the 80% criterion for foreseeing meal outcomes. The criterion is not changed. An earlier version of this page said it was set too high. That was wrong ([correction](FAILURE_LOG.md)).

52 runs, five seeds per configuration (three for long runs), 1,024 new lives per test. Raw runs are in `results/mind_stage1/runs.tgz`. `tools/verify_stage1.py` recomputes the 15 planned comparisons without the original analysis code; all agree.

## Outcome of each criterion

| | Standard | W0.1 | W0.03 | NoP |
|---|---|---|---|---|
| H1 Learns to forage | pass | pass | pass | pass |
| **H2a Predicts what its actions do** | **fail** | **fail** | **fail** | **fail** |
| H3 Adapts by remembering | pass | pass | pass | pass |
| H5a Other sizes, amounts and timing | pass | pass | pass | pass |
| H5b Worlds that work differently | pass | pass | pass | pass |
| H7 Remembers through 50 empty steps (80%) | fail, 30% | fail, 44% | fail, 70% | pass, 83% [54, 112] |
| H8 Keeps its skill after interfering training (80%) | fail, 30% | fail, 68% | fail, 76% | fail, 51% |
| Leakage check | clean | clean | clean | clean |

H2a failed only on meal outcomes. The next view was foreseen better than the simple guesses in every case.

## What was measured

Mean and 95% interval over five seeds. A hand-written agent earns 25.9 units, a random one 1.7.

| Same rules as training | Standard | W0.1 | W0.03 | NoP | No memory |
|---|---|---|---|---|---|
| Energy | 32.5 [28.8, 36.3] | 39.5 [38.2, 40.9] | 40.7 [39.2, 42.2] | 42.5 [42.3, 42.7] | 23.7 [22.8, 24.7] |
| Good berry chosen, meals 3 to 10 after a change | 74% | 88% | 90% | 94% | 57% |
| Next view foreseen, shared lives | 89.7% | 88.1% | 86.4% | 84.3% | 88.8% |
| Meal outcome foreseen, shared lives | 74.6% | 75.3% | 73.1% | 73.7% | 54.9% |
| Outcome calibration (Brier, lower is better) | 0.092 | 0.096 | 0.085 | 0.062 | 0.184 |

References added after scoring, on other lives of the same kind rather than the identical ones: remembering the last meal and guessing at the first scores 76.2%; the same rule expecting harm at the first meal scores 80.7%; an observer who knows every rule of the valley scores 87.3%, or 92.3% if it leans towards expecting harm (`tools/prediction_ceiling.py`). So 80% can be reached.

## What W and NoP mean

The network learns to act, to foresee the next view and to foresee what a meal will do. **W is how strongly the two prediction lessons shape the shared layers**, relative to the action lesson. **NoP is W = 0.** Its predictors still learn, but from a copy of the state, so nothing they learn reaches the shared layers. NoP is an ordinary reinforcement learner with predictors looking on. It does not remove prediction from the finished agent.

## Verified

Fixed in advance, five seeds, and surviving the correction for 15 comparisons.

- **Prediction pressure slowed learning to act at this budget.** NoP earned 10.0 units more than standard [6.2, 13.8] (corrected p 0.018) and adapted better by 20 points [11, 29] (p 0.031).
- **Prediction pressure improved prediction of the next view.** W0.1 beat NoP by 3.7 points [3.5, 4.0] and W0.03 by 2.1 [1.5, 2.6].
- **It did not measurably improve prediction of meal outcomes.** Neither difference from NoP was distinguishable from zero.
- **A larger batch did not rescue standard.** With the same number of steps it fell to 19.8 units and chose at chance, while NoP reached 39.6.
- **Memory is what allows adaptation.** Clearing the state before every step drops good choices after a change to 57%.
- **The hidden rule does not leak.** Without the feeling of meals, all four choose at 50%.
- **The language interface does not affect behaviour.** Actions were identical over 5,000 steps with it off, on keywords, broken and lying, using the core now in the laboratory. So were they with qwen3-vl connected.

## Provisional

- **Mostly a delay, not a limit.** Standard began choosing the good berry after 131 to 185 updates, NoP after 72 to 88. With twice the training (three seeds) standard rose to 42.8 units and NoP to 46.1. The gap shrank from 10.0 to 3.3 [2.1, 4.5]. Standard then foresaw 93.1% of the next view, against 86.5%. Whether the rest of the gap would close is unknown.
- **W0.1 and W0.03 look better than standard** by 7.0 and 8.2 units, but these did not survive the correction (p 0.10 and 0.06). NoP also earned a little more than either (3.0 and 1.8 units). That comparison was not planned.
- **Why it slows learning is not settled.** The lessons did not pull in opposite directions: their gradients were nearly at right angles (cosines from -0.02 to 0.12). Early in training the prediction lessons pulled three to five times harder than the action lesson. That fits crowding out rather than conflict. View prediction alone is not to blame, since "outcome only" did no better than standard (+1.4 [-3.0, 5.8]).
- **Memory across empty stretches varies by seed.** NoP kept the right expectation through 50 empty steps between 51% and 100% of the time. By 100 steps every configuration is unreliable. No training life had such a gap. [Stage 1b](RESULTS_1B.md#what-h7-actually-measured) later showed that this test also penalises a core for expecting the rule to have swapped. These stage 1 cores were not rechecked.
- **A weak W may protect the skill.** W0.1 and W0.03 kept 68% and 76% of their energy after interfering training, NoP 51% and standard 30%. No planned test compared them.

## Transferable or specialised

| Good berry chosen after a change | Same rules | Larger | Rocky | Two changes | Four changes | Scarce | Drifting | Unreliable |
|---|---|---|---|---|---|---|---|---|
| Standard | 74% | 75% | 72% | 74% | 73% | 78% | 72% | 65% |
| NoP | 94% | 95% | 92% | 94% | 93% | 95% | 92% | 79% |

**Transfers:** working out which berry is good and changing its mind, across all seven unseen worlds. The advantage of NoP over standard appears in each of them.

**Does not transfer:** how to move. With mirrored moves every configuration earned about nothing, and 60 updates of training did not fix that. The unseen worlds are all variants of one valley. They say nothing about other kinds of task.

## Failed or uninformative

- **H2a**, as above.
- **Using predictions to avoid harm made every configuration worse.** Forbidding moves that a core predicts will harm it cost standard 13.8 units and NoP 1.6. The outcome predictor is not reliable for moves the agent would not have made. The planned question of unused useful knowledge gets the answer no, at least for this simple use.
- **H8 is an interference test.** Nothing learned the second world, so it does not show a trade between two learned skills.
- **The local language models did not beat keywords.** See [the benchmark](LANGUAGE_INTERFACE.md).

## Two measures explained

**The sudden fall in outcome loss** is learning, not an error in measuring. A loss near 0.50 is what results from knowing *when* it will eat but not *what* will happen. All five standard cores sat there and then fell to between 0.05 and 0.08. The fall comes as choices leave 50%.

**"Balanced" outcome accuracy** averages the score on good meals and on bad ones, so always answering "good" earns 50%. **"expects_right"** is how often the core expects the truly good berry to feed it. Three or more meals after a change it is 100% for the four principal configurations. Between a change and the next meal it is 1 to 4%, which is correct behaviour: it has had no evidence yet.

## What this does not show

It does not show that prediction is useless. It shows that adding it at full strength slowed one small network on one task that rewards acting. Nothing here bears on consciousness, and none of the later capabilities (lasting memory, self-model, metacognition, curiosity) exists yet.

The laboratory runs the standard core, seed 1. This is the fallback fixed in advance for when nothing is validated. It is not a winner.

## Remaining

1. A store that the core can read across lives, tested against an empty and a shuffled store. This is stage 3. Its criteria must be checked against the best attainable score before they are fixed.
2. A schedule for W: low until the agent can choose, then higher. This is a hypothesis from these results and needs new seeds.
3. Predictions trained on moves the agent did not choose, which is needed before planning.
4. Independent replication, and a task that is not this valley.
