# Stage 3c diagnosis: why rehearsal's networks gathered less in the first world

**Exploratory, done after scoring. Nothing was trained and the stage 3c result (not passed) is unchanged.** Five original networks and their rehearsal copies; 1,024 new lives per network and world (seed 1,800,000 + 10 × network seed), run on a processor. These lives must not be used for later scoring.

## Answer

The first-world skill is still there. In some lives the network takes the first world for the mirrored one, pushes into walls and eats almost nothing. Its predictions after a move show which world it expects.

## Fewer meals, not worse choices

Energy = meals × (1.5 × share good − 0.5), so the loss splits exactly.

| Seed | Energy before → after | Lost to fewer meals | Lost to worse choices |
|---|---|---|---|
| 11 | 42.0 → 29.8 | 11.7 | 0.4 |
| 12 | 42.4 → 22.0 | 20.0 | 0.4 |
| 13 | 41.9 → 32.5 | 9.0 | 0.4 |
| 14 | 41.9 → 31.6 | 9.8 | 0.5 |
| 15 | 45.6 → 34.9 | 10.5 | 0.1 |

Means: meals 52.4 → 37.4; share good 0.877 → 0.870; moves into a wall 0.2% → 24.8%.
Stage 3c's other two measures, good choices after a rule change and outcomes foreseen, are counted over meals, so a life with no meals does not show in them.

## It depends on the life (first world, rehearsal, 600 updates)

| Seed | Lives expecting the first world: share, energy | Lives expecting mirrored: share, energy |
|---|---|---|
| 11 | 72%, 41.1 | 24%, 0.1 |
| 12 | 54%, 40.3 | 42%, 0.1 |
| 13 | 78%, 41.4 | 20%, 0.0 |
| 14 | 77%, 40.3 | 16%, 0.5 |
| 15 | 77%, 45.2 | 22%, 0.0 |

Lives are grouped by what the predictions expect after step 40; the rest are mixed.

## Given a correct start, it keeps working

The original network acts for the first 40 steps while the rehearsal copy reads along, then the copy takes over. Energy per 20 steps, mean of five:

| Steps | Original | Copy on its own | Copy after hand-over |
|---|---|---|---|
| 41–60 | 4.42 | 3.16 | 4.31 |
| 61–80 | 4.12 | 2.97 | 3.97 |
| 81–100 | 4.09 | 2.88 | 3.95 |
| 181–200 | 4.52 | 3.20 | 4.36 |

## Smaller effects

- Flatter action chances: taking the likeliest move raises the copies from 30.2 to 33.9 (originals 43.3).
- Reading the originals' own lives, the copies' likeliest move differs on 4%–8% of steps.

## The mirrored world is a separate shortfall

In the scored run's curves (256 lives), mirrored-world energy was still near zero at update 300 in all five and had not levelled off by 600 in at least seeds 11 and 12; seed 14 had barely started.

| Seed | Update 400 | 500 | 600 |
|---|---|---|---|
| 11 | 0.4 | 6.0 | 25.2 |
| 12 | 0.4 | 18.8 | 31.8 |
| 13 | 25.7 | 36.7 | 39.3 |
| 14 | 0.2 | 0.3 | 1.9 |
| 15 | 27.3 | 38.1 | 40.6 |

## Checks

- Energy on these new lives matches the scored run: originals 42.7 (scored 42.8), copies 30.2 (scored 29.8).
- Control for the world probe: originals in the mirrored world, which they never learned, expect mirrored moves after step 50 only 3% of the time.

## Limits

- Found by looking after scoring; a training experiment has to test it.
- Why a wrong start persists (a wall gives the same view again, so nothing new arrives) is a reading, not tested.
- One small world and five networks. It says nothing about awareness.

Code: `tools/diagnose_stage3c.py` (run it, then run it with `--follow-up`). Records: `results/mind_stage3c_diagnosis/`. Both are to be published with the Stage 3d results.
