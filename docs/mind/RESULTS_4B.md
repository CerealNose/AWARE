# Stage 4b results

**Stage 4b stopped at its first check, like [stage 4](RESULTS_4.md). No planner was built or trained, and nothing was scored.** Stage 4 found little for looking ahead to add in an open valley. Stage 4b put walls in, so that the way to a berry would matter, and asked again. Going on needed a helper with true knowledge to gain at least 10% in energy. It gained 5.8% with straight walls and 7.6% with corners.

## The two valleys

Both are 11 by 11 (the open valley is 9 by 9) with three berries of each kind (it had four) and walls in place of its five rocks. One has six straight walls of three cells, the other four L-shaped corners of five. A layout that cuts any empty cell off is drawn again. The other rules are the same.

## The check

One agent was trained from scratch in each valley with version B's settings (seed 11, 256 worlds), for 1,200 updates instead of 600. It counted only if it had stopped improving (the last 50 updates earned under 3% more than the 50 ending 200 updates earlier) and earned more than the hand-written rule. Both did. Then each lived 1,024 lives of 200 steps, alone and with each of two helpers:

- **In view**, which decides: with a good berry in view, take a shortest way to it, round walls and bad berries; otherwise do as usual. This is stage 4's "way, no ban".
- **Remembering**, for information only: head for the nearest good berry it has seen, in view or not.

Both helpers know where every wall is and which berry is good at that moment, even just after it has changed. A planner relying on the agent's own predictions would know less.

## Energy per life

| | Straight walls | Corners |
|---|---|---|
| Unaided | 23.4 | 20.7 |
| With the helper, in view | 24.8 (+5.8%) | 22.2 (+7.6%) |
| With the helper, remembering | 27.5 (+17.3%) | 24.7 (+19.4%) |
| Hand-written rule | 8.8 | 7.6 |
| Added by the last updates of training | +1.8% | +1.9% |

The rule, fixed in the approved plan and in [the settings](../../configs/mind_stage4b.json) before the run: under 10% with the helper in view, drop the valley. Both were dropped, so the four further agents, the planner and the scored round did not happen. The marks were not published before the run.

## Reading it

- **Walls did not make more room for looking ahead, by this measure.** The same helper gained 8.4% in the open valley. That is a loose comparison: five networks there against one here, in a smaller valley with more berries, trained half as long.
- **Why the gain is small was not tested.** The helper says something only while a good berry is in view; how often that was, was not counted.
- **Remembering where berries were gained more.** This was not the question and no mark applied to it. The helper is hand-made and is told where the walls are, so the figures show what there might be to gain, not what a learned memory would gain. Testing that would be a new experiment with its own rules.
- **One network in each valley.** The spread between networks is unknown here. In stage 4 the same helper's gain ran from 5.1% to 9.4% across five networks.
- **It says nothing about other worlds or about planning in general.**

Data: [`screen.json`](../../results/mind_stage4b/screen.json), with each agent's training history and digests of the code used, and the [log](../../results/mind_stage4b/log.txt). The two networks are not in the repository. To repeat it on an RTX 3060, about an hour: `python -m aware_mind.stage4b run`.
