# Stage 1 hypotheses and criteria, third version

Committed before any run with the seeds used here. The criteria do not change afterwards. Commit dates are self-reported. Two earlier versions were replaced before any of their runs started, as the development sweep and the questions asked of it grew. The configurations are now frozen, and there will be no further tuning on this valley.

**Questions.** Can a small network with random starting weights, and no language model, learn by experience to perceive, act, predict and adapt within a life? Does learning to predict help or hinder learning to act? Is what it learns general, or tied to this valley?

## The valley

A walled 9 by 9 grid with rocks and two kinds of berry. One kind gives 1 unit of energy, the other costs half a unit. Which is which is random at birth, cannot be seen, and changes once per life at an unannounced moment. The agent sees a 5 by 5 patch, its last move and the energy it just got from each kind. A life is 200 steps.

Eating every berry in reach already earns about 18 units. **Energy alone therefore does not show adaptation.** Choosing the good berry is measured directly.

## Frozen configurations

One network, 446 thousand weights. It learns three things together: which actions pay, what the next view will be, and what a meal will do. **W is the strength of the two prediction lessons relative to the action lesson.** It changes only what shapes the shared layers during training. It does not change the network, the inputs or how the finished agent acts.

| Configuration | W | Lives per update | Updates | Steps | Seeds |
|---|---|---|---|---|---|
| **standard** | 1 | 256 | 300 | 15.4 million | 5 |
| **W0.1** | 0.1 | 256 | 300 | 15.4 million | 5 |
| **W0.03** | 0.03 | 256 | 300 | 15.4 million | 5 |
| **NoP** | 0. The predictors still learn, from a copy of the state, so prediction can be measured but cannot shape anything | 256 | 300 | 15.4 million | 5 |
| outcome only | 1 for outcomes, 0 for views | 256 | 300 | 15.4 million | 5 |
| no memory | 1, and the state is cleared before every step | 256 | 300 | 15.4 million | 5 |
| standard, large batch | 1, more random exploration | 512 | 150 | 15.4 million | 5 |
| NoP, large batch | 0, more random exploration | 512 | 150 | 15.4 million | 5 |
| the four principal ones, long | as above | 256 | 600 | 30.7 million | 3 |

The number of steps is matched in every comparison. Small-batch runs are also matched in updates and nearly in time. References are a random agent and a hand-written one that knows how the valley works, though it searches simply and can be beaten. Tests use 1,024 new lives per seed. Intervals are 95% t intervals over seeds, paired by seed for differences.

## Unseen worlds

*Other sizes, amounts and timing:* 13 by 13; more than twice as many rocks; two changes in a life; four changes.
*Worlds that work differently:* one berry of each kind instead of four; pushes that move the agent at random 15% of the time; berries that do the opposite of their kind 20% of the time.

## Criteria for each principal configuration

- **H1 Learning.** At least 80% of the distance in energy from random to hand-written.
- **H2a Prediction.** The next view is predicted better than "nothing changes", newly seen cells better than "always empty", and meal outcomes are called right at least 80% of the time on shared recorded lives, balanced over good and bad (chance is 50%).
- **H3 Adaptation.** At meals 3 to 10 after a change, the good berry is chosen at least 0.15 more often than by "no memory", interval above 0.
- **H5a Carrying over.** In each of the first four unseen worlds, at least 60% of the distance from random to hand-written, and better adaptation than "no memory" with an interval above 0.
- **H5b Carrying over to different workings.** The same, in each of the other three.
- **H6 Independence.** With the language interface off, on, broken or lying, the chosen core takes exactly the same actions for 5,000 steps.
- **H7 Retention.** After 50 steps with no berries anywhere, it still expects the right berry at least 80% of the time. Waits of 0, 10, 25 and 100 steps are reported too. No training life contained such a gap.
- **H8 Forgetting.** After 60 more updates in a world with mirrored moves, it keeps at least 80% of its energy in the first world. Nothing protects the old skill, so failure is expected; it would justify a consolidation mechanism at stage 3.

A configuration is validated for stage 1 if it passes H1, H2a, H3 and H5a and the leakage check. H5b, H7 and H8 say how general and how durable the result is.

## Planned comparisons (15, Holm-corrected together)

W0.1, W0.03 and NoP against standard, for energy and for adaptation. W0.1 and W0.03 against NoP, for view and outcome foreseen on shared lives. W0.03 against W0.1, for energy and view. Outcome only against standard, energy. Large batch against standard, and NoP against standard at large batch, energy.

With five seeds, only large and consistent differences can survive this correction.

## Explanations to be separated

| Explanation | It predicts |
|---|---|
| Competing objectives: predicting the view crowds out what the policy needs | "outcome only" does better than "standard"; the view pulls harder on the shared layers than the policy does |
| Delay, not a limit | "standard" starts choosing later, and closes the gap in the long runs |
| A representational limit | "standard" stays behind even in the long runs |
| Batch size, not prediction | the gap closes at large batch |

## Checks against false success

- **Leakage.** With the sense of what it ate switched off, a core must choose the good berry 45 to 55% of the time. Anything else means the hidden rule leaks.
- **Reward exploitation.** Energy is reported with meals eaten and the share that were good.
- **Is prediction useful?** Each core is also run with a veto: it may not take a move that it predicts will harm it. Extra energy shows useful knowledge that its own choices leave unused.

## Which individual lives on

Highest energy does not decide. Among validated configurations, those within 10% of the best energy are kept, and the one that predicts best on shared lives is chosen. The individual is seed 1, not the best seed. If none is validated, the standard core is used and labelled as not validated.

## What was seen before this was fixed

One development seed (900), not used here, with 150 updates:

| Development run | Energy | Good after a change | Outcome called right | View foreseen, own lives |
|---|---|---|---|---|
| standard | 18.5 | 51% | 52% | 88.0% |
| standard, large batch | 24.0 | 62% | 96% | 87.0% |
| W0.3 | 22.1 | 55% | 97% | 87.2% |
| W0.1 | 29.3 | 72% | 94% | 86.5% |
| W0.03 | 32.8 | 75% | 91% | 84.4% |
| NoP | 28.4 | 69% | 90% | 82.5% |

W was chosen on this valley, so the test in the same valley favours the chosen values. The unseen worlds are the fairer test. The weights of these development runs were not saved; their settings and logs are.

## What a pass would not show

Weights are trained before a life and then frozen. Within a life, adaptation happens in the recurrent state only. There is no lasting memory, self-model, curiosity or goal formation at this stage, and nothing here bears on consciousness.
