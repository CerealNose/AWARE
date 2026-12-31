# Stage 4 results

**Stage 4 stopped at its first check. No planner was built or trained, and nothing was scored.** The stage asks whether looking ahead before moving beats acting on habit. Before building anything, the stage 1b agent was handed true knowledge that no planner could have, to see the most that looking ahead might gain. Going on needed a gain of at least 10% in energy. The best of the two planned forms gained 2.0% [0.6, 3.4].

## The check

The agent is version B, seeds 11 to 15; the program uses seed 11. Each helper narrows the moves it may choose among; its own habit chooses between those left. Each network lived 1,024 lives of 200 steps in the training world for each helper, on new seeds. The helpers know which berry is good at that moment, even just after it has changed.

| Helper | What it is told |
|---|---|
| One step | Take a move that feeds, if there is one. Never take a move that harms |
| Way | As above, and with a good berry in view, take a shortest way to it, round walls and bad berries |
| One step, no ban | Take a move that feeds, if there is one. Otherwise do as usual |
| Way, no ban | With a good berry in view, take a shortest way to it. Otherwise do as usual |

The rule, fixed in the approved plan and in the code before the first run, was: unless one step or way gains 10% on average over the five networks, stop. It was not published before the run. **The two helpers with no ban were added after seeing the first result**, to test whether the ban explained it. They do not enter the rule.

## Energy per life

| Network | Unaided | One step | Way | One step, no ban | Way, no ban |
|---|---|---|---|---|---|
| 11 | 42.1 | 38.2 | 43.3 | 43.2 | 46.0 |
| 12 | 42.2 | 36.6 | 42.7 | 43.3 | 46.2 |
| 13 | 41.9 | 36.1 | 42.8 | 42.9 | 45.8 |
| 14 | 41.9 | 35.9 | 42.1 | 43.1 | 45.6 |
| 15 | 45.7 | 43.8 | 47.2 | 46.3 | 48.0 |
| **Gain over unaided [95%]** | | −10.9% [−16.2, −5.7] | +2.0% [+0.6, +3.4] | +2.4% [+1.5, +3.2] | +8.4% [+6.0, +10.7] |

## Reading it

- **There is little for planning to add in this world.** The habit learned in stage 1b already gets most of what these helpers can get. The stage's pass mark would have been 5%, for a planner that must rely on its own predictions and so knows less than any helper here.
- **The most generous helper also stayed under 10%.** Its mean was 8.4%. The top of its interval, 10.7%, is above 10%.
- **Forbidding harmful moves costs energy even when the forbidding is never wrong.** With the ban the one-step helper lost 10.9%; without it, it gained 2.4%. Meals fell from 52.5 a life to 38.1. A likely reason, not measured, is that the agent learns which berry is good by eating, so one that may not taste a bad berry goes on believing in it. [Stage 1](FAILURE_LOG.md) saw that vetoing harmful moves did harm and put it down to unreliable predictions; unreliable predictions are not needed to explain it.
- **This is not the largest gain that could exist.** The helpers are hand-made. None weighs what a taste would teach, and none knows about berries out of view. A different use of the same knowledge could do better.
- **It says nothing about other worlds.** Where food is further apart, moves have lasting costs or the way matters more, looking ahead could be worth much more. That would be a new experiment with its own rules.

Data: [`ceiling.json`](../../results/mind_stage4/ceiling.json), with digests of the code used. To repeat it, with the stage 1b networks in place: `python -m aware_mind.stage4 ceiling`.
