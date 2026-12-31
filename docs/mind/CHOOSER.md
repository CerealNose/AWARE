# Odd places · Can place memory earn its keep?

**The design and pass marks were fixed in a plan and in `configs/mind_chooser.json` before practice. This page was written after practice. Nothing was scored: practice failed, so the experiment stopped.** [Results](RESULTS_CHOOSER.md).

## Question

With [both memories together](RESULTS_TOGETHER.md), place memory added nothing: facts about the region already covered a place seen before. And after a rule reversal, preferring a place's old meals did harm. If some places break their region's rule, only the memory of the place itself can get them right. Can a programmed chooser then use both memories well?

## What is used

Nothing is trained. The five version-B networks from stage 1b (seeds 11 to 15), the place reader from stage 3a and the fact reader from stage 3b are used as saved.

**The new chooser.** A place that showed what its region led one to expect, at the last visit at which something was eaten there, starts from the region's current facts. A place that did not starts from its own latest meals. "Expected" is what a plain count of the region's meals said before that visit. It is a programmed rule.

**Forgetting.** A meal in the region's facts counts half as much for every 8 visits made to its region since. It was 2 before. Set by hand.

## The world

As in [TOGETHER.md](TOGETHER.md), with one change. One place in every 8 is odd: it keeps the berry that its region's rule did not give it, and keeps it when the rule is reversed. Each individual makes 16 new places in each region to fill the memory, then 16 new places and 16 returns, which the pass marks are measured on, then a reversal of every region's rule, with 8 new places and 8 returns. There are 64 individuals for each network.

## Comparisons

| Name | Memory |
|---|---|
| Both | the new chooser |
| Today's | the chooser the program uses now, half-life 2 |
| Facts only | region facts, half-life 8 |
| Place only | this place's meals |
| None | blank start |
| Wrong | another place's meals, and facts filed under another place's traits |
| Plain rule | no agent: a simple rule reading the same memory through the same chooser |

## Pass marks

Means over the five networks. All must hold.

| Mark | Pass condition |
|---|---|
| P1 | First meal right on return visits: at least 80% |
| P2 | First meal right at new places that follow the rule: at least 80% |
| P3 | No memory: 45% to 55% |
| P4 | Wrong memory: 45% to 55% |
| P5 | Returns, both minus facts only: lower 95% limit above zero |
| P6 | Returns in visits 13 to 16 after the reversal, new chooser minus today's: at least +20 points |

New odd places cannot be predicted, so P2 leaves them out. Odd places seen before count inside P1.

**Stop rule:** practice on separate lives first. If any mark is missed, stop and report, with no retuning. A scored round would have used seeds from 8700000, which have not been used.

## Code

Digests (first 12 characters of SHA-256, line endings as LF) as logged by the practice run:

| File | Digest |
|---|---|
| `configs/mind_chooser.json` | `50d3e061147c` |
| `aware_mind/world.py` | `e4035e2e343e` |
| `aware_mind/core.py` | `8281ce8f59e7` |
| `aware_mind/learn.py` | `40aa241c5326` |
| `aware_mind/memory.py` | `7002388b0509` |
| `aware_mind/semantic.py` | `4f200e84d2af` |
| `aware_mind/together.py` | `8155174b9db8` |
| `aware_mind/chooser_run.py` | `16e8fe41f869` |

Run with `python -m aware_mind.chooser_run --practice`. The saved networks and readers are not in the repository.
