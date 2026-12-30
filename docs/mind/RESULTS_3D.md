# Stage 3d results

**Stage 3d passed all three pass rules on its one scored round.** After 1,200 updates in the mirrored world, the networks rehearsing stored lives that included random moves kept 92% [91%, 94%] of their first-world energy and earned 106% [103%, 109%] of that amount in the mirrored one. Both needed a mean of 80%. They kept 8 points [2, 15] more than the same networks rehearsing lives with their own moves.

**Read it with this.**

- **The comparison also met the two 80% marks on average:** 84% kept and 101% in the mirrored world, with a store made as in [Stage 3c](RESULTS_3C.md). So passing N1 and N2 does not show that the random moves were needed. What speaks for them is N3 and the prediction.
- **That comparison did much better than in Stage 3c,** which found 69% and 64%. The networks are new and training is twice as long, with the step size falling over the longer run. Which of these matters was not tested.
- **The gain is modest and uneven:** 17, 8, 7, 3 and 8 points for seeds 16 to 20. All are positive.
- **The both-worlds arm failed in two of five networks.** Seeds 16 and 20 never learned the mirrored world (about 1%), so it is not a reliable ceiling. It is reported as it came and was not rerun.
- **The first world still loses something** under the judged way: 6% to 8% of its energy.
- **The method is told when the change comes.** It needs lives stored beforehand, and the experimenter puts the random moves there. Nothing here is learned forgetting.

Rules: [STAGE3D.md](STAGE3D.md), published before formal scoring (commit `ed02a88`). Five new first-world networks, seeds 16 to 20, small recurrent agents trained as version B was in [Stage 1b](RESULTS_1B.md) with proximal policy optimisation ([Schulman 2017](https://doi.org/10.48550/arXiv.1707.06347)). Each test is 1,024 lives of 200 steps. One RTX 3060. Intervals are 95% t intervals over the five seeds.

## Pass rules

| Rule | Needed | Found | Result |
|---|---|---|---|
| N1. First world kept, random moves stored | mean at least 80% | 92% [91%, 94%] | **pass** |
| N2. Mirrored share, random moves stored | mean at least 80% | 106% [103%, 109%] | **pass** |
| N3. Kept, random moves minus own moves | lower limit above 0 | 8 points [2, 15] | **pass** |
| Prediction, not a rule: wrong-world lives, random minus own | upper limit below 0 | −9 points [−15, −3] | held |

## Every seed and way of training

After 1,200 updates. **Kept** is first-world energy divided by first-world energy before training. **Mirrored share** is mirrored-world energy divided by that same figure. **Wrong-world lives** are first-world lives in which the network's predictions fit the mirrored world. The marks apply to random moves stored only.

| Way | | 16 | 17 | 18 | 19 | 20 | Mean [95%] | Seeds meeting both |
|---|---|---|---|---|---|---|---|---|
| **Random moves stored (judged)** | Kept | 94% | 92% | 92% | 92% | 92% | 92% [91%, 94%] | 5 of 5 |
| | Mirrored share | 103% | 106% | 105% | 109% | 107% | 106% [103%, 109%] | |
| | Wrong-world lives | 4% | 7% | 7% | 7% | 6% | 6% [4%, 8%] | |
| Own moves stored | Kept | 77% | 84% | 85% | 89% | 85% | 84% [79%, 89%] | 4 of 5 |
| | Mirrored share | 91% | 108% | 107% | 109% | 93% | 101% [90%, 112%] | |
| | Wrong-world lives | 20% | 15% | 15% | 11% | 14% | 15% [11%, 19%] | |
| Both worlds | Kept | 106% | 104% | 111% | 112% | 104% | 108% [103%, 112%] | 3 of 5 |
| | Mirrored share | 1% | 104% | 107% | 109% | 1% | 64% [−7%, 136%] | |
| | Wrong-world lives | 0% | 0% | 0% | 0% | 0% | 0% [0%, 0%] | |

## At 600 updates

Stage 3c stopped at 600. These are not directly comparable with it: here the step size is still higher at that point, because it falls over 1,200 updates.

| Way | | 16 | 17 | 18 | 19 | 20 | Mean [95%] |
|---|---|---|---|---|---|---|---|
| **Random moves stored (judged)** | Kept | 92% | 95% | 95% | 94% | 95% | 94% [93%, 96%] |
| | Mirrored share | 84% | 101% | 100% | 101% | 97% | 96% [87%, 105%] |
| Own moves stored | Kept | 78% | 84% | 91% | 89% | 88% | 86% [79%, 92%] |
| | Mirrored share | 80% | 102% | 100% | 100% | 84% | 93% [81%, 106%] |
| Both worlds | Kept | 103% | 98% | 107% | 106% | 102% | 103% [98%, 108%] |
| | Mirrored share | 0% | 98% | 101% | 99% | 1% | 60% [−7%, 127%] |

## Energy by update

![Energy in both worlds by training update](stage3d_curves.png)

Energy in each world every 50 updates, as a share of that network's first-world energy before training. Thin lines are the five networks, thick lines their mean, the dotted line 80%. These are 256 separate lives per point, not the scored lives, so the end of a curve can differ from the scored figure by up to 6 points.

Seen after scoring, not tested by any rule:

- With random moves stored, no network's first world fell below 86% at any recorded point. With own moves stored, the lowest points were 68% to 80%, early on, followed by partial recovery.
- In the both-worlds arm, seeds 16 and 20 never began to learn the mirrored world. Why was not examined.

## Energy

Energy gained over a whole life.

| Case | 16 | 17 | 18 | 19 | 20 | Mean |
|---|---|---|---|---|---|---|
| Before training, first | 43.4 | 41.6 | 42.7 | 41.8 | 42.1 | 42.3 |
| Random moves stored (judged), first | 40.9 | 38.3 | 39.1 | 38.4 | 38.9 | 39.1 |
| Own moves stored, first | 33.6 | 34.9 | 36.3 | 37.2 | 35.7 | 35.5 |
| Both worlds, first | 46.1 | 43.4 | 47.4 | 46.8 | 43.9 | 45.5 |
| Before training, mirrored | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Random moves stored (judged), mirrored | 44.8 | 44.1 | 45.1 | 45.5 | 45.2 | 44.9 |
| Own moves stored, mirrored | 39.3 | 44.7 | 45.7 | 45.7 | 39.3 | 42.9 |
| Both worlds, mirrored | 0.4 | 43.4 | 45.6 | 45.5 | 0.6 | 27.1 |

## Good choices after a rule change

Share of meals 3 to 10 after a change that were the good kind. A dash means there were no such meals to count.

| Case | 16 | 17 | 18 | 19 | 20 | Mean |
|---|---|---|---|---|---|---|
| Before training, first | 94% | 89% | 91% | 90% | 91% | 91% |
| Random moves stored (judged), first | 94% | 89% | 90% | 90% | 90% | 90% |
| Own moves stored, first | 93% | 89% | 90% | 90% | 90% | 91% |
| Both worlds, first | 96% | 93% | 97% | 97% | 91% | 95% |
| Before training, mirrored | – | – | – | – | – | – |
| Random moves stored (judged), mirrored | 97% | 96% | 98% | 97% | 97% | 97% |
| Own moves stored, mirrored | 95% | 97% | 97% | 97% | 95% | 96% |
| Both worlds, mirrored | – | 96% | 97% | 97% | – | 97% (3 of 5) |

## Outcomes foreseen

Mean of the shares of fed and harmed meals predicted correctly; 50% is what guessing one answer for everything gets.

| Case | 16 | 17 | 18 | 19 | 20 | Mean |
|---|---|---|---|---|---|---|
| Before training, first | 93% | 94% | 94% | 94% | 94% | 94% |
| Random moves stored (judged), first | 93% | 95% | 94% | 94% | 93% | 94% |
| Own moves stored, first | 93% | 95% | 94% | 94% | 94% | 94% |
| Both worlds, first | 92% | 93% | 91% | 91% | 94% | 92% |
| Before training, mirrored | 50% | 48% | 51% | 50% | 56% | 51% |
| Random moves stored (judged), mirrored | 91% | 92% | 92% | 91% | 91% | 92% |
| Own moves stored, mirrored | 92% | 92% | 92% | 92% | 93% | 92% |
| Both worlds, mirrored | 74% | 92% | 91% | 91% | 78% | 85% |

## Which world the network expects

The shares of wrong-world lives are in the table above. In the first world, at most 1.1% of lives were unsure and 0.2% had too few telling moves.

## Practice

The share of random moves, 40%, was chosen on one other network (seed 21), where it kept 87% and reached 104%, against 75% and 104% for own moves. 40% was the largest share tried.

## Checks

- The rules were committed at 13:56 UTC on 30 December 2026 and pushed before scoring. Scored training started at 13:58 and finished at 23:11, in one run with no interruption.
- The code digests printed at the start of the scored run are those in the protocol.
- All first-world training, practice and scored runs were on the RTX 3060. A second card, an RTX 4060, had dropped out of the PC: the process meant for it started on the processor and was closed with nothing finished, and the training of network 21 (practice only) was restarted once.
- A separate script, `tools/verify_stage3d.py`, recomputed the scored figures from the saved networks: 768 of 768 agree, the pass rules come out the same, and the scored share is the one the practice rule picks.

## What this does not show

- Another share of random moves, rehearsal strength or length of training might do better or worse. None was tried on the scored networks, and this stage allows no further tuning.
- One kind of change (mirrored moves) in one small world. Nothing here concerns awareness.
- Rehearsal here copies the old network's behaviour and predictions, after [CLEAR (Rolnick et al., 2019)](https://doi.org/10.48550/arXiv.1811.11682). Adding random moves while keeping the old network's responses as targets is close to [DART (Laskey et al., 2017)](https://doi.org/10.48550/arXiv.1703.09327). Neither is new here.

Code: `aware_mind/stage3d.py`, `configs/mind_stage3d.json`, `tools/verify_stage3d.py`. Records: `results/mind_stage3d/`.
