# Stage 1 hypotheses and criteria

Committed before any run with the seeds used here. The criteria do not change afterwards. Commit dates are self-reported.

**Question.** Can a small network with random starting weights, and no language model, learn by experience to perceive, act, predict and adapt within a life?

## The valley

A walled 9 by 9 grid with rocks and two kinds of berry. One kind gives 1 unit of energy, the other costs half a unit. Which is which is random at birth, cannot be seen, and changes once per life at an unannounced moment. The agent sees a 5 by 5 patch, its last move and the energy it just got from each kind. A life is 200 steps.

## Agents

| Agent | Purpose |
|---|---|
| **core** | perception, recurrent state, action, and prediction that helps shape the state |
| no prediction | the same network; prediction is trained on a copy and cannot shape the state. This is a standard recurrent reinforcement learner |
| no memory | the same network; its state is cleared before every step |
| random | floor |
| hand-written | goes to the nearest berry believed good and switches belief after harm. Written with full knowledge of the valley, so it is a demanding reference and not a learner |

All three learners get the same number of steps, settings and seeds: 5 seeds, 30.7 million steps each. Tests use 2,048 new lives for each seed. Intervals are 95% t intervals over seeds.

## Criteria

- **H1 Learning.** Energy per life is above random with its interval above 0, and the core covers at least 80% of the distance from random to hand-written.
- **H2a Prediction.** The next view is predicted better than "nothing changes"; newly seen cells better than "always empty"; and the outcome of meals is called right at least 80% of the time, balanced over good and bad (chance is 50%).
- **H2b Prediction against geometry.** The next view is predicted better than by sliding the old view by the move.
- **H3 Adaptation.** At meals 3 to 10 after a change, the core chooses the good berry at least 0.15 more often than the same network without memory, interval above 0.
- **H4 Prediction helps learning.** Mean energy over the whole of training is higher than for "no prediction", interval above 0.
- **H5 Carrying over.** In each of three kinds of world never trained in (13 by 13; more than twice as many rocks; two changes in a life), the core covers at least 60% of the distance from random to hand-written, and adapts better than "no memory" with an interval above 0.
- **H6 Independence.** With the language interface off, on, broken or lying, the trained core takes exactly the same actions for 5,000 steps.

The stage passes if H1, H2a, H3, H5 and H6 pass. H2b and H4 inform the design and may fail.

## What was seen before these were fixed

Development used one seed (900) that is not used here. It led to four changes: harm costs less than food gives, the agent senses which berry gave the energy, a larger batch, and longer training. In the last development run the core was at about 90% of the way to hand-written, called 96% of meal outcomes right, and predicted views **worse** than sliding geometry (87.0% against 91.3%), so H2b is expected to fail. It chose the good berry 62% of the time after a change. "No memory" was never run in development. "No prediction" was run only in versions that did not work for any variant, so H4 is open.

## What a pass would not show

Weights are trained before a life and then frozen. Within a life, adaptation happens in the recurrent state only. There is no lasting memory, self-model, curiosity or goal formation at this stage, and nothing here bears on consciousness.
