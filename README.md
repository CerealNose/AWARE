![AWARE — Open research into introspection, memory and adaptation](docs/assets/aware.svg)

<!--dashboard-->

[![Research dashboard. Combined memory passed. The first odd-places design stopped in practice; the retrained reader passed all six criteria when scored.](docs/mind-progress/figures/research-dashboard.svg?v=41e273af24)](https://cerealnose.github.io/AWARE/#dashboard)

<!--/dashboard-->
<!--badges-->

<details>
<summary>Project details and research links</summary>

| Category | Details |
| --- | --- |
| Software | [![Python ](docs/badges/python.svg?v=ba881c0626)](https://www.python.org) [![PyTorch ](docs/badges/torch.svg?v=c550cff00d)](https://pytorch.org) [![CUDA ](docs/badges/cuda.svg?v=e9c0cf0676)](https://developer.nvidia.com/cuda-zone) [![NumPy ](docs/badges/numpy.svg?v=dc7316fbfb)](https://numpy.org) [![Ollama ](docs/badges/ollama.svg?v=24e2d509df)](https://ollama.com) [![Hugging Face ](docs/badges/hf.svg?v=eb733adcd4)](https://huggingface.co/docs/transformers) |
| Hardware | [![NVIDIA RTX 3060](docs/badges/gpu.svg?v=741fcfc271)](https://cerealnose.github.io/AWARE/#stage1b) [![VRAM 12 GB](docs/badges/vram.svg?v=bb63b161c1)](https://cerealnose.github.io/AWARE/#stage1b) [![Platform Windows 11](docs/badges/os.svg?v=02a9b6b9a6)](https://cerealnose.github.io/AWARE/#stage1b) |
| Repository | [![Stars 0](docs/badges/stars.svg?v=a49c35d891)](https://github.com/CerealNose/AWARE/stargazers) [![Forks 0](docs/badges/forks.svg?v=84f6fdc478)](https://github.com/CerealNose/AWARE/forks) [![Open issues 0](docs/badges/issues.svg?v=1c6639f5e0)](https://github.com/CerealNose/AWARE/issues) [![License MIT](docs/badges/license.svg?v=c53fb2a70c)](https://github.com/CerealNose/AWARE/blob/main/LICENSE) [![Website Live](docs/badges/website.svg?v=0a5149eccf)](https://cerealnose.github.io/AWARE/) [![Last commit 2026-12-31](docs/badges/last.svg?v=91145cb394)](https://github.com/CerealNose/AWARE/commits/main) |
| Experiment | [![Stage 1 52/52 complete](docs/badges/stage1.svg?v=8a3fdf971c)](https://cerealnose.github.io/AWARE/#progress) [![Stage 1b 10/10 candidates + 5/5 controls](docs/badges/stage1b.svg?v=46d55ad3f0)](https://cerealnose.github.io/AWARE/#stage1b) [![Architecture B · Balanced · seed 11](docs/badges/model.svg?v=e8402014be)](https://cerealnose.github.io/AWARE/#stage1b) [![Parameters 445,741](docs/badges/parameters.svg?v=f5e5c9114f)](https://cerealnose.github.io/AWARE/#gallery) |
| Training | [![Stage 1b Complete](docs/badges/training.svg?v=563324c586)](https://cerealnose.github.io/AWARE/#stage1b) [![Control ETA Complete](docs/badges/eta.svg?v=f9205cf373)](https://cerealnose.github.io/AWARE/#stage1b) [![1b checkpoints 180](docs/badges/checkpoints.svg?v=1606176b0e)](https://cerealnose.github.io/AWARE/#stage1b) [![1b validation B validated](docs/badges/validation.svg?v=3454bdf7e4)](https://cerealnose.github.io/AWARE/#stage1b) |
| Scores | [![Prediction A 78.8% · B 85.3%](docs/badges/prediction.svg?v=00e82ad426)](https://cerealnose.github.io/AWARE/#stage1b) [![Adaptation A 92.0% · B 90.8%](docs/badges/adaptation.svg?v=73255c6fdb)](https://cerealnose.github.io/AWARE/#stage1b) [![Stage 1 NoP adaptation 93.9%](docs/badges/nop.svg?v=34b789ceef)](https://cerealnose.github.io/AWARE/#progress) |
| Resources | [![Research report ](docs/badges/report.svg?v=987a805683)](https://github.com/CerealNose/AWARE/blob/main/docs/mind-progress/stage1b-final.md) [![Download dataset ](docs/badges/dataset.svg?v=c711176ea8)](https://cerealnose.github.io/AWARE/mind-progress/data/stage1b-final.csv) [![Research website ](docs/badges/live.svg?v=aad84776a8)](https://cerealnose.github.io/AWARE/) [![Open source · MIT ](docs/badges/source.svg?v=5e0337f096)](https://github.com/CerealNose/AWARE/blob/main/LICENSE) [![Stage 1b protocol ](docs/badges/protocol.svg?v=c48f58eda9)](https://github.com/CerealNose/AWARE/blob/ecc383656229a782cbe7781ad64516ae2c2dc0a3/docs/mind/STAGE1B.md) |

</details>

<!--/badges-->

# Can a model tell when its own processing changes?

[![tests](https://github.com/CerealNose/AWARE/actions/workflows/tests.yml/badge.svg)](https://github.com/CerealNose/AWARE/actions/workflows/tests.yml)

[Screenshots](#inside-aware-mind) · [Language benchmark](#language-interface-benchmark) · [Interactive charts](https://cerealnose.github.io/AWARE/) · [Reproduce the experiments](docs/REPRODUCE.md) · [Roadmap](docs/ROADMAP.md) · [Contribute](CONTRIBUTING.md)

In a five-sentence task, a language model located a signal removal **68.5%** of the time. An outside observer reading its output scored **71.2%**. What information, if any, was available only to the model?

AWARE tests that question with controlled interventions in language models. A separate project, AWARE-Mind, studies how an agent learns when its environment changes. Neither track establishes consciousness or subjective experience.

**Help test the findings.** [Report a replication or propose a stronger control](https://github.com/CerealNose/AWARE/issues/new). Include the experiment, commit, seed and observed result. Failed replications are especially useful.

## When should AWARE trust a place over a regional rule?

31 December 2026 · Combined memory passed all five formal criteria. The first odd-places design stopped in practice. With one component retrained, the second design narrowly passed all six criteria on its one scored round.

Before tasting a berry, the agent can recall meals from this particular place or use facts gathered across the region. Each of five frozen networks ran 64 individuals for 256 visits each. Every individual built its own memory from what it ate.

### Combined memory · Scored results

[![Combined memory passed all five criteria](docs/memory/combined.svg)](https://cerealnose.github.io/AWARE/#combined-memory)

| Memory available | Returns | New places | Energy, first 50 steps |
| --- | --- | --- | --- |
| Both | 84.6% | 84.7% | 10.87 |
| Regional facts | 84.9% | 84.7% | 10.85 |
| Place history | 84.0% | 50.2% | 10.73 |

The 80% target applied to the mean first-meal accuracy. With both memories, the 95% intervals across networks were 80.1–89.1% on returns and 79.2–90.1% at new places. The pooled controls scored 50.0% with no memory and 49.8% with the wrong records. Early energy rose by 0.30 over no memory (95% interval +0.24 to +0.35).

Old meals could mislead the agent. On returns during visits 13–16 after a rule reversal, both memories scored just 37.0% against 84.0% for regional facts alone. A simple counting rule reached 100% on the original task using the same records.

[Combined study](https://github.com/CerealNose/AWARE/blob/0a7b243c46a00b5eccfe6f8eaf328cef2b115721/docs/mind/RESULTS_TOGETHER.md) · [Published rules](https://github.com/CerealNose/AWARE/blob/0a7b243c46a00b5eccfe6f8eaf328cef2b115721/docs/mind/TOGETHER.md)

### Odd places · Scored results

One in eight places breaks the regional rule and keeps its berry when the rule flips. An unseen exception is unpredictable, so the new-place target covers only places that follow the rule. Return visits include exceptions.

| First-meal measure | Target | First design (practice) | Retrained reader (scored) |
| --- | --- | --- | --- |
| Returns | ≥80% | 66.3% | 82.1% |
| New, rule-following | ≥80% | 59.2% | 80.7% |
| No memory | 45–55% | 50.0% | 50.4% |
| Wrong memory | 45–55% | 49.7% | 51.2% |
| Gain over facts on returns | Lower 95% bound > 0 | +8.2 pts (lower +6.8) | +7.9 pts (lower +6.3) |
| Gain over app after reversal¹ | ≥20 pts | +14.9 pts | +26.0 pts |
| Criteria met | 6 of 6 | 3 of 6 | 6 of 6 |

¹ Return visits in the final four visits of the 16-visit reversal test. The first design was never scored. The retrained reader’s practice figures are in the protocol.

The first design changed how the agent chose between memories and slowed forgetting. It missed both accuracy targets and the reversal target. A counting rule still got 98.8% of returns right. That prompted Stage 3g, which retrained only the component that turns regional facts into the agent’s starting state.

[![Familiar exceptions, scored. Both 80.3%, facts alone 20.0%, previous app 83.4%.](docs/memory/exceptions.svg)](docs/memory/exceptions.svg)

### Why this matters

When every place followed its region, remembering individual places added no measurable benefit. Exceptions change that: at odd places seen before, both memories were right 80.3% of the time, against 20.0% for regional facts alone. The previous app did slightly better there, at 83.4%.

The pass is narrow. New rule-following places averaged 80.7% against a target of 80%, and three of five networks fell below it. The new system beat the previous app there (80.7% versus 66.9%) but trailed on returns (82.1% versus 84.4%).

### What happens next

All six criteria passed, so the app now uses the retrained reader and the new chooser. This was tested with one odd place in eight and no other rate. Choosing and forgetting are still programmed, and learned forgetting remains a separate future experiment.

[First practice report](https://github.com/CerealNose/AWARE/blob/0a7b243c46a00b5eccfe6f8eaf328cef2b115721/docs/mind/RESULTS_CHOOSER.md) · [Retraining, practice and formal protocol](https://github.com/CerealNose/AWARE/blob/0a7b243c46a00b5eccfe6f8eaf328cef2b115721/docs/mind/CHOOSER2.md) · [Scored results](https://github.com/CerealNose/AWARE/blob/b22d3268a8a755d88d6654d219f97c47c0bb66ed/docs/mind/RESULTS_CHOOSER2.md)

### Inside the app · Both memories enabled

Across 100 visits, 14 of them to odd places, the app matched the study code on starting states, actions, energy and all 5,204 stored meals. Restarting mid-visit reproduced the uninterrupted run. The screens show one individual’s journal in a world without reversals. Its counts are separate from the study scores.

[![How the agent started this visit and its first-meal history](docs/memory/17-own-memory.png)](docs/memory/17-own-memory.png)

<details><summary>View nine more laboratory screens</summary>


Dashboard

[![Dashboard](docs/memory/01-dashboard.png)](docs/memory/01-dashboard.png)

Communication

[![Communication](docs/memory/02-communication.png)](docs/memory/02-communication.png)

Neural activity

[![Neural activity](docs/memory/03-neural-activity.png)](docs/memory/03-neural-activity.png)

Virtual environment

[![Virtual environment](docs/memory/04-virtual-environment.png)](docs/memory/04-virtual-environment.png)

Experiment results

[![Experiment results](docs/memory/11-experiment-results.png)](docs/memory/11-experiment-results.png)

Language settings

[![Language settings](docs/memory/13-language-settings.png)](docs/memory/13-language-settings.png)

System controls

[![System controls](docs/memory/14-system-controls.png)](docs/memory/14-system-controls.png)

Place memory

[![Place memory](docs/memory/15-memory.png)](docs/memory/15-memory.png)

Regional claims

[![Regional claims](docs/memory/16-claims.png)](docs/memory/16-claims.png)

</details>

<details><summary>Stage 3d scoring record</summary>

[![Formal scoring · 100.0% · 18,000 / 18,000 updates · 15 / 15 runs evaluated · Passed · 30 Dec 23:11 UTC](docs/mind-progress/figures/stage3d-progress.svg?v=4871fa9e10)](https://cerealnose.github.io/AWARE/#stage3d)

</details>

<!--stage3ef-->
## Stages 3e and 3f · When should old evidence count less?

31 December 2026 · Both stages stopped at their feasibility checks. No learned forgetting rule was built, trained or scored. The stop criteria were set before each check and published afterwards. Stage 3d remains a pass.

A berry follows the local rule only 75% of the time. One bad meal can be noise. How much would it help to change the weight of older meals as the evidence changes? The checks used frozen Stage 1b network 11 and 256 practice regions per condition. Scores show correct first choices at new places.

### Stage 3e · Would one fixed rate work across different schedules?

A half-life of four visits means a meal counts half as much after four visits. Stage 3b had used a two-visit half-life. Here the team compared the four-visit setting with the best fixed rate for each schedule. The plan called for a stop if one setting came within eight percentage points of the best in every condition.

| Changes | Best fixed half-life | Half-life 4 |
| --- | --- | --- |
| never | 96.2% (32 visits) | 93.4% |
| every 16 visits | 71.6% (1 visit) | 65.0% |
| every 6 visits | 54.9% (0.5 visits) | 48.1% |

![Four-visit gaps of 2.8, 6.6 and 6.8 percentage points all fell within the eight-point limit.](docs/mind-progress/figures/stage3e-check.svg?v=0a63109a53)

Stage 3e stopped because the largest gap was 6.8 points. One fixed rate met the rule even though the best rate varied widely. That left a question open. Could an agent do better by noticing a change as it happened?

### Stage 3f · Would detecting an unexpected change help?

This time the rule could change before any visit. The table shows the chance per visit. The observer knew the probability of a change and had to infer when it happened. After a suspected change it treated all six rules as equally likely. Two extra comparisons supplied more information, either how the berries swapped or exactly when the rule changed.

| Changes | Single half-life 4 | Observer that only forgets | Observer that knows a change swaps the berries | Told the change times |
| --- | --- | --- | --- | --- |
| never | 93.6% | 97.6% | 97.6% | 96.3% |
| 1 in 16 | 73.6% | 79.2% | 83.9% | 84.4% |
| 1 in 6 | 61.0% | 65.6% | 70.8% | 72.6% |

### How much did the observer gain?

The plan required an average gain of at least eight points to proceed. It left open whether to include stable regions, so both readings are shown. Each uses the best single fixed rate for that group.

| Average over | Best single half-life | Gain of the observer that only forgets | 95% of resamples |
| --- | --- | --- | --- |
| all three conditions | 4 | 4.8 points | 4.4 to 5.2 |
| the two changing ones | 2 | 4.1 points | 3.6 to 4.6 |

![The observer gained 4.8 points overall and 4.1 in changing regions, both below eight.](docs/mind-progress/figures/stage3f-check.svg?v=5c10ee624c)

Stage 3f stopped because neither average reached eight points. The second reading was added after a small rehearsal and before the trained-network check. The ranges show the middle 95% of results when regions were resampled.

### Why this matters

Stage 3d showed that varied practice helped preserve an old skill. These checks asked a different question. When does old evidence become misleading? The observer that knew how the berries swapped gained 8.0 points overall. Giving it the change times instead yielded 8.4 points. Those comparisons were for context only.

The observer that could only forget also knew the possible rules and how noisy meals were. Its gain cannot be attributed entirely to forgetting, and it sets no hard ceiling on what a learned method could do.

### An alternative considered after Stage 3f

The 3f plan is closed. A possible next experiment would separate recognising that a change occurred from predicting what replaced the old rule. For example, compare two agents given the same meals, one that discounts old evidence and one that can infer a berry swap. This is an open research question. The odd-places study addresses a separate question about exceptions.

[Published stop record](https://github.com/CerealNose/AWARE/blob/70cdf0be8fcfc7102d3fda7afbdf159949298574/docs/mind/STOPS_3E_3F.md) · [3e data](https://github.com/CerealNose/AWARE/blob/70cdf0be8fcfc7102d3fda7afbdf159949298574/results/mind_stage3e/feasibility.json) · [3e exploratory check](https://github.com/CerealNose/AWARE/blob/70cdf0be8fcfc7102d3fda7afbdf159949298574/results/mind_stage3e/headroom.json) · [3f data](https://github.com/CerealNose/AWARE/blob/70cdf0be8fcfc7102d3fda7afbdf159949298574/results/mind_stage3f/check.json)
<!--/stage3ef-->

<!--stage3d-->

## Stage 3d · Can more varied memories help the agent keep both skills?

Stage 3d passed all three published tests. After learning mirrored controls, agents that rehearsed experiences with 40% random moves retained 92% of their original energy and earned 106% of that same baseline in the mirrored world. All five networks cleared both 80% targets.

### Final results · Seeds 16–20

![Formal scoring · 100.0% · 18,000 / 18,000 updates · 15 / 15 runs evaluated · Passed · 30 Dec 23:11 UTC](docs/mind-progress/figures/stage3d-progress.svg?v=4871fa9e10)

![First-world retention and mirrored share averaged 92% and 106% with random moves, 84% and 101% with own moves, and 108% and 64% with both worlds.](docs/mind-progress/figures/stage3d-final.svg?v=1aef40e6f0)

Each network trained three ways for 1,200 updates each. A separate script remeasured the saved networks and reproduced all 768 figures, the choice of 40% random moves and all three pass decisions.

Each pair shows first-world retention / mirrored share. Both divide energy by the same starting value, so scores can exceed 100%. Each test used 1,024 lives.

| Seed | Own moves | 40% random | Both worlds |
| --- | ---: | ---: | ---: |
| 16 | 77.4% / 90.5% | 94.1% / 103.0% | 106.2% / 0.8% |
| 17 | 83.9% / 107.6% | 92.2% / 106.1% | 104.3% / 104.3% |
| 18 | 84.9% / 106.9% | 91.6% / 105.4% | 111.0% / 106.7% |
| 19 | 88.8% / 109.2% | 91.8% / 108.8% | 112.0% / 108.8% |
| 20 | 84.7% / 93.2% | 92.4% / 107.2% | 104.2% / 1.3% |

### Training curves and published results

[![First-world and mirrored-world energy over 1,200 training updates](docs/mind-progress/figures/stage3d-curves.png)](https://github.com/CerealNose/AWARE/blob/4cc7ea3f4d36d9786d69780af5064a6c1690cf00/docs/mind/stage3d_curves.png)

[Full report](https://github.com/CerealNose/AWARE/blob/4cc7ea3f4d36d9786d69780af5064a6c1690cf00/docs/mind/RESULTS_3D.md) · [Scoring records](https://github.com/CerealNose/AWARE/tree/4cc7ea3f4d36d9786d69780af5064a6c1690cf00/results/mind_stage3d) · [Verification results](https://github.com/CerealNose/AWARE/blob/4cc7ea3f4d36d9786d69780af5064a6c1690cf00/results/mind_stage3d/verify.json) · [Re-measurement script](https://github.com/CerealNose/AWARE/blob/4cc7ea3f4d36d9786d69780af5064a6c1690cf00/tools/verify_stage3d.py) · [Code](https://github.com/CerealNose/AWARE/blob/4cc7ea3f4d36d9786d69780af5064a6c1690cf00/aware_mind/stage3d.py) · [Tests](https://github.com/CerealNose/AWARE/blob/4cc7ea3f4d36d9786d69780af5064a6c1690cf00/tests/test_stage3d.py) · [Run instructions](https://github.com/CerealNose/AWARE/blob/4cc7ea3f4d36d9786d69780af5064a6c1690cf00/README.md) · [Stage 3c diagnosis](https://github.com/CerealNose/AWARE/blob/4cc7ea3f4d36d9786d69780af5064a6c1690cf00/docs/mind/DIAGNOSIS_3C.md) · [Diagnosis records](https://github.com/CerealNose/AWARE/tree/4cc7ea3f4d36d9786d69780af5064a6c1690cf00/results/mind_stage3c_diagnosis) · [Diagnosis script](https://github.com/CerealNose/AWARE/blob/4cc7ea3f4d36d9786d69780af5064a6c1690cf00/tools/diagnose_stage3c.py)

### Published pass rules

[Stage 3d protocol · ed02a88](https://github.com/CerealNose/AWARE/blob/ed02a8805a0fd3e4c7880b330860b2468ccf1080/docs/mind/STAGE3D.md) · Committed on 30 December 2026 at 13:56 UTC, before scoring started at 13:58 UTC. Only the 40% random-move store is judged. It must meet all three conditions.

| Rule | Required across the five scored seeds |
| --- | ---: |
| N1 · Retention | Mean first-world retention of at least 80%. Passed with 92% (95% interval 91–94%). |
| N2 · Learning | Mean mirrored share of at least 80%. Passed with 106% (95% interval 103–109%). |
| N3 · Improvement | For each seed, subtract own-move retention from 40% random-move retention. The lower bound of the paired 95% t interval for the mean difference must exceed zero. Passed with +8 points (95% interval +2 to +15). |

### Practice results · Seed 21 only

The 40% store retained 87% of first-world energy, up from 75% with the Stage 3c method. Both reached 104% in the mirrored world. The 20% store also cleared both marks, but its weaker score was 81% versus 87% for the 40% store. That comparison selected the 40% store for scoring. Seed 21 is excluded from formal scoring.

| Practice method | First energy | Mirror energy | Kept | Mirrored share | Wrong world |
| --- | ---: | ---: | ---: | ---: | ---: |
| Own moves | 32.7 | 45.1 | 75% | 104% | 24% |
| 20% random | 35.2 | 45.6 | 81% | 105% | 19% |
| 40% random | 37.9 | 45.1 | 87% | 104% | 12% |
| Both worlds | 46.4 | 43.5 | 107% | 100% | 0% |

Both percentages use the starting first-world energy of 43.5 as their baseline, so a score can exceed 100%. “Wrong world” is the share of first-world test lives where the network expected mirrored controls. Training in both worlds requires continued access to the original world and serves only as a reference.

![Seed 21 retention and mirrored share. Own moves 75% and 104%, 20% random 81% and 105%, 40% random 87% and 104%, both worlds 107% and 100%.](docs/mind-progress/figures/stage3d-practice.svg?v=225563e98f)

### What changed during practice?

![Energy in the original and mirrored worlds for all four practice methods, sampled every 50 updates.](docs/mind-progress/figures/stage3d-practice-curves.svg?v=f07c46dbfe)

The curves use 256 separate lives per checkpoint. The table uses 1,024 test lives. On those tests, the 40% store fell from 91% retention halfway through training to 87% at the end, while its mirrored share rose from 96% to 104%.

### Why Stage 3d matters

The agent had to learn reversed movement controls without losing its original skill. What it practised made a difference. When 40% of the moves in its saved experiences were random, it retained 92% of its original energy, compared with 84% when it rehearsed only its own moves. All five networks improved. The average gain was 8 percentage points (95% confidence interval 2 to 15).

The agent also seemed less likely to confuse the two worlds. In the original world, its predictions fit the mirrored controls in 6% of test lives, down from 15%. That offers a possible explanation for the gain, though the experiment did not establish the cause.

Both rehearsal methods cleared the two 80% targets on average. Training directly in both worlds was less consistent. Two of five networks reached only about 1% in the mirrored world. The researchers chose the random moves and told the agent when the controls changed. The agent still had to learn the new skill, but it never had to decide when an old memory had become unreliable.

<!--/stage3d-->

<!--stage3c-->

## Stage 3c · Learning mirrored movement cost the agent its original skill

Stage 3c did not pass. After 600 updates with reversed movement controls, rehearsal retained 69% of original energy and earned 64% in the mirrored world. Both means needed to reach 80%. None of the 20 runs reached both marks.

[Final report](https://github.com/CerealNose/AWARE/blob/5cacadb7fb443656325e89144ad820fc4d494b61/docs/mind/RESULTS_3C.md) · [Published rules](https://github.com/CerealNose/AWARE/blob/5cacadb7fb443656325e89144ad820fc4d494b61/docs/mind/STAGE3C.md) · [Verification code](https://github.com/CerealNose/AWARE/blob/5cacadb7fb443656325e89144ad820fc4d494b61/tools/verify_stage3c.py) · [Verification record](https://github.com/CerealNose/AWARE/blob/5cacadb7fb443656325e89144ad820fc4d494b61/results/mind_stage3c/verify.json)

![Mean original and mirrored energy across five seeds. Only rehearsal earned substantial energy in both worlds.](docs/mind-progress/figures/stage3c-final.svg?v=9273199edc)

### Four ways to train

| Training method | Original kept (95% CI) | Mirrored (95% CI) | Both ≥80% |
| --- | ---: | ---: | ---: |
| No protection | 0% (0% to 0%) | 95% (89% to 101%) | 0/5 |
| Rehearsal 0.3 | 69% (55% to 84%) | 64% (20% to 109%) | 0/5 |
| Penalty 400 | 77% (35% to 119%) | 0% (0% to 0%) | 0/5 |
| Penalty 40 | 89% (79% to 99%) | 0% (0% to 0%) | 0/5 |

Both scores divide final energy by the same network’s starting energy in the original world. Intervals are 95% t intervals across five seeds and can extend above 100%. Each final evaluation used 1,024 lives. Only rehearsal counted toward the verdict. The team added penalty 40 after practice.

### Rehearsal by seed

| Rehearsal | Original kept | Mirrored |
| --- | ---: | ---: |
| Seed 11 | 71% | 60% |
| Seed 12 | 49% | 76% |
| Seed 13 | 76% | 93% |
| Seed 14 | 74% | 5% |
| Seed 15 | 78% | 89% |

Seed 15 came closest to both targets. Seed 14 earned just 5% in the mirrored world. The earlier practice run used a different network and reached 84% and 95%.

### When did the original skill slip?

![Original and mirrored energy by update across four methods and five seeds.](docs/mind-progress/figures/stage3c_forgetting_curves.png)

Rehearsal held original energy for roughly 200 updates before it began to fall. The curves sample 256 separate lives every 20 updates, so their endpoints can differ from the final scores by up to five percentage points.

### Independent verification

A separate evaluation script reran the saved networks. All 379 figures agreed and the three decisions matched. Recalculating the ratios and intervals from the published records also reproduced the results. This checks the scoring of the same networks. Independent retraining remains untested.

| Rule | Required | Observed | Result |
| --- | ---: | ---: | ---: |
| M1 · Original energy | ≥80% | 69% | Fail |
| M2 · Mirrored energy | ≥80% | 64% | Fail |
| M3 · Gain over no protection | Lower limit above zero | +69 points (95% CI +55 to +84) | Pass |

The separate 60-update forgetting test (H8) retained 26% on fresh lives against an 80% target.

### Why this matters

Without protection, the agent learned the new controls and lost nearly all its original energy. Both weight penalties preserved much of the original skill while earning almost nothing in the mirrored world. Rehearsal helped the agent use both sets of controls, but performance varied widely.

With rehearsal, correct choices after a change held at 91% and meal prediction slipped from 94% to 93%. Yet original energy fell from 42.8 to 29.8. Good choices at meals can coexist with fewer rewards over a whole life. These scores alone cannot explain why.

<details><summary>Earlier practice results and graphs</summary>

### Practice results · One Standard network, seed 11

Rehearsal at strength 0.3 was the only practice setting above 80% in both worlds. It retained 84.2% of the original energy and reached 95.5% on mirrored movement. Without protection, the agent reached 96.2% in the mirrored world but retained only 0.1% in the original.

Both columns use the same starting point, 43.71 energy in the original world. A value above 100% means the final score exceeded that starting point.

| Practice setting | Original retained | Mirrored performance | Both ≥80% |
| --- | ---: | ---: | ---: |
| Unprotected | 0.1% | 96.2% | No |
| Rehearsal 0.3 | 84.2% | 95.5% | Yes |
| Rehearsal 1 | 84.7% | 1.8% | No |
| Rehearsal 3 | 95.3% | 0.8% | No |
| Penalty 40 | 94.8% | 0.2% | No |
| Penalty 400 | 8.0% | 0.2% | No |
| Penalty 4000 | 100.1% | 0.1% | No |

![Seven practice settings compared against the 80% reference in both worlds.](docs/mind-progress/figures/stage3c-compare.svg?v=dfa72c516e)

### How rehearsal changed learning

Rehearsal uses stored examples of earlier behaviour while learning the new controls. The weight penalty discourages changes to important weights. Stronger protection often preserved the original skill while leaving little progress on the mirrored task.

![Original energy dipped then recovered as mirrored energy increased during rehearsal at strength 0.3.](docs/mind-progress/figures/stage3c-curve.svg?v=02cb877512)

The graph samples 256 evaluation lives every 20 updates. The table uses a separate final evaluation over 1,024 lives, so the endpoints can differ.

</details>

<!--/stage3c-->

## Stage 3b · Can experience guide a first visit?

**Final results · 29 December 2026 · 6/6 checks passed**

All six checks passed on the single scored round. At unfamiliar places, the agent chose the rewarding berry on 85.4% of first meals (95% interval 80.7–90.1%). With no facts it scored 50.1%. Shuffling facts between traits brought it to 49.1%.

[Published protocol](https://github.com/CerealNose/AWARE/blob/dbb18d3257d24a526c456fe3f03c193221b8c327/docs/mind/STAGE3B.md) · [Download scored data (CSV)](docs/mind-progress/data/stage3b-final.csv) · [Website](https://cerealnose.github.io/AWARE/#stage3b) · [Verification](#why-one-energy-measurement-differed)

Stage 3a recalled meals from the same place. Stage 3b tested transfer to a place the agent had never visited. The program counted meal outcomes by region and trait. A trained reader used those counts to set the starting state of a frozen Stage 1b Balanced network. Each of five seeds covered 64 regions with 16 visited and 16 new places per region.

### First meal accuracy across five seeds

| Seed | Correct facts | No facts | Shuffled traits | After 16 visits |
| --- | ---: | ---: | ---: | ---: |
| 11 | 86.0% | 51.9% | 50.6% | 85.0% |
| 12 | 87.1% | 50.1% | 51.7% | 81.5% |
| 13 | 81.4% | 49.7% | 47.7% | 81.3% |
| 14 | 81.8% | 50.7% | 47.1% | 83.5% |
| 15 | 90.5% | 48.1% | 48.6% | 92.7% |
| Mean | 85.4% | 50.1% | 49.1% | 84.8% |

[![Correct facts 85.4%, empty 50.1%, shuffled 49.1%, counting rule 100%.](docs/mind-progress/figures/stage3b-transfer.png)](docs/mind-progress/figures/stage3b-transfer.png)

### Recovery after a rule reversal

After the regional rule reversed, the old evidence initially hurt performance. With the weight of older meals halved every two visits, accuracy rose from 14.6% to 84.8% by visit 16. Giving all meals equal weight yielded 49.6% at that point, a gap of 35.2 percentage points.

| Visits after reversal | Two-visit half-life | No decay | Counting rule with decay |
| --- | ---: | ---: | ---: |
| 0 | 14.6% | Unmeasured | 0.0% |
| 4 | 51.2% | 45.8% | 64.7% |
| 8 | 66.0% | 48.8% | 97.2% |
| 16 | 84.8% | 49.6% | 100.0% |

[![Accuracy with fixed decay rose to 84.8% at visit 16, compared with 49.6% without decay.](docs/mind-progress/figures/stage3b-recovery.png)](docs/mind-progress/figures/stage3b-recovery.png)

Two practice attempts missed the recovery target. The team then set the two-visit half-life by hand and published the rules before formal scoring. The no-decay comparison starts at visit four. The counting rule uses the same weighted evidence as the reader.

### Inside the Stage 3b memory screen

[![Stage 3b memory screen showing trait counts, their evidence, the reader state and test results.](docs/screenshots/16-claims.png)](docs/screenshots/16-claims.png)

Seed 11, region 0, new place 0, before reversal. The left panels show the trait counts and meals behind them. The centre shows the starting state. The choice percentages on the right come from 200 demonstration layouts excluded from scoring. This study screen is separate from the live laboratory agent.

### Checks and verification

T1–T3 passed the 80% target for correct facts and the 45–55% range for each control. T4 passed with a modest energy gain of 0.29 over the first 50 steps (95% interval +0.19 to +0.39). T5 allowed a five-point drop after 16 visits. The five-seed mean fell just 0.6 points, although seed 12 fell 5.6. T6 reproduced the saved results exactly after restart. Intervals use the five seed scores.

### Why one energy measurement differed

A separate script by the same author rechecked 330 figures on the same RTX 3060. It agreed on 329. For seed 12, eight visits after reversal, mean lifetime energy was 43.77 in the scored run and 43.63 in the recheck. The absolute difference was 0.137 before rounding to two decimals. The published data retain the original measurement.

The programs rounded the counts differently, shifting the starting state by up to 0.0000031. One action diverged at step 86. Because the 1,024 places shared a random stream for berry regrowth, trajectories eventually differed in 994 places. With identical starting states, both simulation loops agreed exactly.

No pass rule used that energy value. The recheck reproduced all five decisions it tested (T1–T5). The separate restart test covered T6. Independent replication remains open.

### Why this matters for Stage 3b

The difference between correct and shuffled facts shows that matching evidence to the right traits helped the agent choose before tasting a berry at a new place. A simple counting rule scored 100% on the same task. The program supplied the region and traits and did the counting, so the experiment leaves open whether an agent could discover those concepts itself.

### What comes after Stage 3b?

Stages 3e and 3f later checked whether this task could distinguish learned forgetting from a fixed rate. Both stopped before training.

Stage 3b kept the network weights frozen. Stages 3c and 3d tested a different question by changing the weights during training and measuring how much of the original movement skill survived.

<!--stage3a-->

## Stage 3a · Can the agent remember a place?

![5/5 seeds evaluated · 1500/1500 updates · Final results · 6/6 checks passed](docs/mind-progress/figures/stage3a-progress.svg?v=3c439fc0bc)

Final results · All six checks passed · 29 December 2026 · 1,024 places per seed. Early energy covers the first 50 steps.

On a return visit, can the agent choose a good berry before tasting anything new? A small reader uses up to eight past meals from that place to initialise the frozen Stage 1b Balanced model. The store records experience without a label for the correct berry.

Across 5 completed seeds, the first meal was correct 85.2% of the time with the right record, 49.4% with no record and 49.3% with records shuffled between places.

[Stage 3a results](https://github.com/CerealNose/AWARE/blob/9163a52b4a7e581a5f37007ca8bfede3fe4fe656/docs/mind/RESULTS_3.md) · [Scored runs](https://github.com/CerealNose/AWARE/tree/9163a52b4a7e581a5f37007ca8bfede3fe4fe656/results/mind_stage3) · [Verification record](https://github.com/CerealNose/AWARE/blob/9163a52b4a7e581a5f37007ca8bfede3fe4fe656/results/mind_stage3/verify.json) · [Research roadmap](https://github.com/CerealNose/AWARE/blob/artificial-mind/docs/mind/ROADMAP.md)

### Inside the Stage 3a memory screen

[![Memory screen for seed 11, place 0, showing stored meals, the starting state and all six Stage 3a checks](docs/screenshots/15-memory.png)](docs/screenshots/15-memory.png)

The rewarding berry changed during this visit. The list on the left shows meals newest first. The reader used the eight marked “yes” to build the starting state shown in the centre. The percentages on the right come from 200 separate demonstration layouts, excluded from scoring. [Open full size](docs/screenshots/15-memory.png)

### Does the right record matter?

| Seed | Correct place | Empty | Shuffled |
| --- | ---: | ---: | ---: |
| 11 | 83.0% | 49.5% | 49.7% |
| 12 | 85.4% | 51.1% | 50.5% |
| 13 | 85.2% | 49.0% | 51.0% |
| 14 | 81.2% | 49.5% | 47.6% |
| 15 | 91.1% | 47.7% | 47.9% |
| Mean | 85.2% | 49.4% | 49.3% |

![First-meal accuracy by seed and store condition, with the 80% target](docs/mind-progress/figures/stage3a-seeds.svg?v=b3a23c151d)

### What happens when the rule changes?

| Memory condition | First meal correct | Early energy | Total energy |
| --- | ---: | ---: | ---: |
| Correct place | 85.2% | 10.89 | 43.10 |
| Empty store | 49.4% | 10.52 | 42.72 |
| Shuffled places | 49.3% | 10.27 | 42.44 |
| Outdated memory | 15.5% | 9.61 | 41.85 |
| Updated memory | 84.9% | 10.94 | 43.11 |
| 100 other places | 85.2% | 10.89 | 43.10 |

![Mean first-meal accuracy for all six memory conditions](docs/mind-progress/figures/stage3a-conditions.svg?v=1a2a0190ac)

When the rule reversed between visits, outdated records led to 15.5% correct first meals. After one more visit updated the records, accuracy reached 84.9%. After 100 other places, accuracy was 85.2%. The store has no capacity limit, so this tests retrieval by place.

A simple rule identified the good berry from the latest stored meal alone in 99.98% of places with a usable record. The agent used the records, but the reader left room for improvement.

### Final checks and verification

| Check | Required | Observed | Result |
| --- | --- | --- | --- |
| S1 · Correct place | Mean ≥80%, lower bound above 50% | 85.2% [80.5%, 89.8%] | Pass |
| S2 · Empty store | 45–55% | 49.4% [47.8%, 50.9%] | Pass |
| S3 · Shuffled store | 45–55% | 49.3% [47.4%, 51.2%] | Pass |
| S4 · Early energy gain | Lower bound above 0 | +0.37 [+0.19, +0.54] | Pass |
| S5 · Total energy gain | Mean ≥0 | +0.38 [-0.02, +0.77] | Pass |
| S6 · Restart difference | ≤0.000001 | 0 | Pass |

Brackets show 95% t intervals across five seeds. Energy gains compare the correct and empty stores. The early gain was consistent, but the whole-life interval includes zero and one seed lost energy. S5 passed because it required a nonnegative mean.

A separate scoring script rechecked 215 figures across all five seeds on the original RTX 3060. It reproduced S1–S5 with no discrepancies beyond tolerance. The largest absolute difference was 1.8 × 10⁻⁸. For S6, a fresh process reloaded the models and stores and reproduced every measured result exactly.

The experiment author wrote both implementations. This cross-check verifies scoring on the saved models. Independent replication by another team remains open.

[Published protocol](https://github.com/CerealNose/AWARE/blob/b20d4da5c7227fc7dd831307facb1034d2631399/docs/mind/STAGE3.md) · [Download all 35 seed and condition results (CSV)](docs/mind-progress/data/stage3a-final.csv) · [Website](https://cerealnose.github.io/AWARE/#stage3a)

<!--/stage3a-->

### Why this matters

On returning to a familiar place, AWARE could use a past experience to choose its first meal before receiving fresh feedback. Three findings show how that memory worked across five seeds.

- **Persistence.** A fresh process reloaded the saved model, reader and memory store from disk. Every measured result matched the original run exactly.
- **Retrieval.** The agent chose correctly on 85.2% of first meals with the right place record, compared with 49.4% with an empty store and 49.3% with shuffled records. Accuracy remained at 85.2% after visits to 100 other places.
- **Revision.** When the rewarding berry changed between visits, outdated memories pulled accuracy down to 15.5%. After the agent recorded one visit under the new rule, accuracy recovered to 84.9% on its next visit.

**These results provide strong evidence of functional, persistent episodic memory in this environment.** The external store had no capacity limit, and the task supplied a place identifier. Whether the agent can generalise to other memory tasks remains open.

### From recall to transfer

[Stage 3b](#stage-3b--can-experience-guide-a-first-visit) tested first choices at unfamiliar places using evidence from other locations.

## AWARE-Mind: experimental cognitive agent

### Stage 1b · Balanced passed all required checks

[![Stage 1b · 15/15 complete · B · Balanced · seed 11 · Complete · Prediction A 78.8% · B 85.3% · Adaptation A 92.0% · B 90.8%](docs/badges/overview.svg?v=3175f5eaa8)](https://cerealnose.github.io/AWARE/#stage1b)

29 Dec 2026 · Balanced (B) validated · Five matched seeds · All 15 models independently checked.

**Final results · 29 December 2026 · 15 of 15 runs complete**

The fixed selection rule chose Balanced (B), seed 11. B reached 85.3% balanced meal prediction accuracy (95% interval 83.5–87.1%). Standard (A) reached 78.8% (77.4–80.2%) and missed the 80% threshold. The last-meal rule scored 80.5% on the same lives.

Each version trained for 600 updates on each seed from 11 to 15. Each test used 1,024 fresh lives per seed. B gave harmful and beneficial meals equal total weight in the prediction lesson. Both versions used the same 0.5 cutoff.

#### Standard and Balanced · Five seeds each

| Metric | A · Standard | B · Balanced |
| --- | ---: | ---: |
| Balanced prediction accuracy | 78.8% | 85.3% |
| Harmful meals identified | 62.1% | 85.6% |
| Beneficial meals identified | 95.5% | 85.0% |
| Adaptation | 92.0% | 90.8% |
| Energy | 43.26 | 42.78 |
| Ranking (AUC) | 0.932 | 0.927 |
| Brier score (lower is better) | 0.059 | 0.115 |
| Prediction requirement | Failed | Passed |

B caught more harmful meals but misclassified more beneficial ones. The gain fits a more cautious decision rule. Ranking showed no clear improvement (B minus A, Holm-adjusted AUC interval −0.030 to +0.022). Probability estimates were less accurate for B (Brier difference +0.056, adjusted interval +0.037 to +0.074).

#### Memory comparison · Five matched seeds

| Metric | A · Standard | B · Balanced | No memory |
| --- | ---: | ---: | ---: |
| Balanced prediction accuracy | 78.8% | 85.3% | 55.3% |
| Adaptation | 92.0% | 90.8% | 64.2% |
| Energy | 43.26 | 42.78 | 28.10 |
| Ranking (AUC) | 0.932 | 0.927 | 0.612 |
| Harmful meals identified | 62.1% | 85.6% | 20.7% |

Across all five seeds, B exceeded the no-memory control by 30.0 percentage points on prediction and 26.6 points on adaptation. The control identified only 20.7% of harmful meals. These results support a role for memory when conditions change within a life.

#### Stage 1b in graphs

Each bar shows the five-seed mean. White dots show seeds 11–15 from top to bottom within each row. The dashed line marks the 80% prediction threshold. Select any graph to enlarge it.

[![Standard, Balanced, No memory in order. Balanced prediction accuracy 78.8%, 85.3%, 55.3%. Adaptation after a rule change 92.0%, 90.8%, 64.2%.](docs/mind-progress/figures/stage1b-performance.png)](docs/mind-progress/figures/stage1b-performance.png)

Balanced cleared 80% on every seed. Standard had the highest mean adaptation.

[![Standard, Balanced, No memory in order. Harmful meals identified 62.1%, 85.6%, 20.7%. Beneficial meals identified 95.5%, 85.0%, 89.9%.](docs/mind-progress/figures/stage1b-meals.png)](docs/mind-progress/figures/stage1b-meals.png)

Balanced recognised more harmful meals, but it also missed more beneficial meals.

[![Standard, Balanced, No memory in order. Energy collected 43.26, 42.78, 28.10. Ranking ability (ROC AUC) 0.932, 0.927, 0.612. Probability error (Brier score) 0.059, 0.115, 0.157.](docs/mind-progress/figures/stage1b-quality.png)](docs/mind-progress/figures/stage1b-quality.png)

Standard and Balanced collected similar energy. Standard had the lowest probability error.

#### Validation and independent verification

B passed learning, prediction including both view checks, adaptation, transfer to unseen worlds and the leakage check. With taste muted, good choices fell to 50.0%. The separate retention (H7) and forgetting (H8) tests failed. Neither was a required validation criterion.

A separate scoring script re-evaluated all 15 saved models. No figures differed beyond tolerance. The largest absolute rate difference was 0.00000007 and energy scores matched exactly. All 27 automated tests passed. This checks the saved models without retraining them.

#### Why this matters

Stage 1b showed how the agent used recent experience to predict the consequences of a meal and adjust when the rewarding berry changed.

- **Recognising harm.** Giving harmful and beneficial meals equal weight during training raised detection of harmful meals from 62.1% to 85.6%. The trade-off was more false alarms. Recognition of beneficial meals fell from 95.5% to 85.0%.
- **Using memory.** Across five matched seeds, Balanced predicted meal outcomes with 85.3% balanced accuracy, compared with 55.3% for the no-memory control. After a rule change, Balanced made good choices 90.8% of the time, compared with 64.2% for the control.
- **Interpreting the gain.** Balanced was more cautious at the fixed decision threshold. Its probability estimates were less accurate, and the tests found no clear improvement in how well it ranked meals by risk.

**The evidence supports memory within a single life.** Balanced passed the required checks but failed the separate retention and forgetting tests. That left a question for Stage 3a. Could the agent use a record of an earlier visit to choose its first meal when it returned?

#### Background · Stage 3 and lasting memory

Stage 3 will need to distinguish forgetting from anticipating a rule change. A follow-up probe varied when berries disappeared. Among B agents that had eaten, 99.6% identified the rewarding berry after a 50-step gap starting at step 9, compared with 3.2% after the same gap starting at step 60. A repeat on fresh lives gave 99.6% and 2.8%.

A separate proposed experiment varies the timing of rule changes independently of the gap length and tests whether earlier knowledge survives new learning. Long-term retention under a storage limit remains an open question. The follow-up probe did not change the Stage 1b verdict.

[Per-seed report](docs/mind-progress/stage1b-final.md) · [Download all 15 evaluations](docs/mind-progress/data/stage1b-final.csv) · [Read the fixed protocol](https://github.com/CerealNose/AWARE/blob/ecc383656229a782cbe7781ad64516ae2c2dc0a3/docs/mind/STAGE1B.md) · [View the configuration](https://github.com/CerealNose/AWARE/blob/ecc383656229a782cbe7781ad64516ae2c2dc0a3/configs/mind_stage1b.json) · [Stage 1b on the website](https://cerealnose.github.io/AWARE/#stage1b)

AWARE-Mind studies learning and memory in a small agent. The language interface runs separately from the core that chooses actions.

**Stage 1 is complete. No configuration qualified under the fixed rule.** All four principal configurations learned to collect energy and adapted when the rewarding berry changed. None met the fixed requirement of **80% meal-outcome prediction**. W0.1 came closest at **75.3%**. NoP made the most good choices after a change (**93.9%**) and predicted **73.7%** of meal outcomes correctly.

[Final research report](docs/mind-progress/stage1-final.md) · [All 52 runs](docs/mind-progress/current.md) · [Next steps](docs/ROADMAP.md)

<!--stage1-->

![52/52 experiments complete (100.0%). Complete. All planned evaluations recorded.](docs/mind-progress/figures/current-progress.svg)

| Configuration | Main adaptation | Main prediction | Long adaptation | Long prediction |
|---|---:|---:|---:|---:|
| Standard | 73.8% | 74.6% | 90.9% | 78.7% |
| W0.1 | 87.6% | 75.3% | 93.3% | 77.1% |
| W0.03 | 90.4% | 73.1% | 95.5% | 75.6% |
| NoP | 93.9% | 73.7% | 97.7% | 77.2% |

Main runs use five seeds. Longer runs use three. Means use unrounded scores. The per-seed table below shows whole percentages.

40/40 main evaluations · 12/12 longer evaluations · 210 main and 144 longer-run training checkpoints

![Mean adaptation and outcome prediction percentages by configuration, with completed seed counts](docs/mind-progress/figures/current-main.svg)

Each bar averages five main runs. [Explore individual seeds](https://cerealnose.github.io/AWARE/#data).

![Adaptation and outcome prediction for completed 600-update runs](docs/mind-progress/figures/current-long.svg)



### Good choices after an environmental change

| Configuration | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Seed 5 |
|---|---:|---:|---:|---:|---:|
| Standard | 78% | 64% | 83% | 71% | 74% |
| W0.1 | 88% | 91% | 85% | 88% | 87% |
| W0.03 | 89% | 90% | 89% | 94% | 89% |
| NoP | 94% | 94% | 94% | 93% | 94% |
| Outcome only | 82% | 80% | 80% | 84% | 77% |
| No memory | 57% | 57% | 58% | 56% | 56% |
| Standard large batch | 51% | 52% | 51% | 50% | 54% |
| NoP large batch | 92% | 90% | 89% | 89% | 88% |

Each column shows one seed for the main runs. A dash marks an unavailable result. The scores alone cannot isolate the effect of memory. [Longer runs and full metrics](docs/mind-progress/current.md) · [Original interim report](docs/mind-progress/2026-12-28.md)

### Training curves

![Good choices by update across all eight configurations, with individual seeds and their mean](docs/mind-progress/figures/current-learning.svg)

Large-batch runs end at update 150. Other main runs continue to 300. [Download training data](docs/mind-progress/data/current-training.csv).

<!--/stage1-->

![Seed 2 training checkpoints from updates 50 to 300](docs/assets/learning.gif)

At update 300, NoP made 91% good choices and the no-memory variant made 57%. This animation uses [recorded training percentages](docs/mind-progress/data/training-seed-2.csv) from one seed. The table above measures adaptation after a change in a separate evaluation. The public code covers the language-model experiments. The agent implementation is not included.

### Inside AWARE-Mind

These seven captures show the running application on 29 December 2026 with Standard seed 1, the unvalidated fallback core. Select any image to see the original resolution.

| Dashboard | Communication |
|---|---|
| [![Dashboard. Energy, recent meals and the state of the running agent.](docs/screenshots/01-dashboard.png)](docs/screenshots/01-dashboard.png) | [![Communication. The chat panel distinguishes recorded facts from wording supplied by the language model.](docs/screenshots/02-communication.png)](docs/screenshots/02-communication.png) |
| **Neural activity** | **Virtual environment** |
| [![Neural activity. Perception and recurrent activations alongside the training curves.](docs/screenshots/03-neural-activity.png)](docs/screenshots/03-neural-activity.png) | [![Virtual environment. The valley, the agent’s field of view and its predictions for each berry.](docs/screenshots/04-virtual-environment.png)](docs/screenshots/04-virtual-environment.png) |
| **Language settings** | **System controls** |
| [![Language settings. The local language model connection and the controls for external replies.](docs/screenshots/13-language-settings.png)](docs/screenshots/13-language-settings.png) | [![System controls. Playback, checkpoints, reset options and simulation limits.](docs/screenshots/14-system-controls.png)](docs/screenshots/14-system-controls.png) |

**Experiment results**

[![Experiment results. Stage 1 criteria, pass and fail decisions, and learning curves.](docs/screenshots/11-experiment-results.png)](docs/screenshots/11-experiment-results.png)

### Conversation with AWARE-Mind

Four exchanges from the Stage 1 demonstration with Standard seed 1. LLaVA 7B classified the questions and worded the first three replies using AWARE’s facts. The final exchange separates the agent’s answer from an unchecked answer supplied by LLaVA.

[Read the original chat.txt](docs/screenshots/chat.txt) · [Explore the annotated conversation](https://cerealnose.github.io/AWARE/#transcript)

### Language interface benchmark

Each interface received the same 36 questions. Accuracy measures whether the interface identified the intended topic. It does not measure the factual accuracy of the reply.

| Interface | Correct | Accuracy | Rejected | Failed | Median time |
|---|---:|---:|---:|---:|---:|
| Keywords | 21/36 | 58.3% | 0 | 0 | 0.00 s |
| Qwen3-VL 2B Thinking | 21/36 | 58.3% | 20 | 16 | 33.11 s |
| LLaVA 7B | 13/36 | 36.1% | 2 | 0 | 20.33 s |

Qwen3-VL used keyword fallback for topic selection on all 36 questions. Its 21 correct matches therefore reflect the keyword baseline. LLaVA selected 13 topics correctly, eight fewer than keywords. Rejected wording and recorded failures are separate diagnostics. Median time covers the full interface response.

[Download benchmark data](docs/mind-progress/data/language-benchmark.csv) · [View the gallery on the website](https://cerealnose.github.io/AWARE/#gallery)

### Other research directions

The earlier interface checks used Standard seed 1 as an unvalidated fallback. Later studies could examine how well agents retain earlier skills. [Interface checks and proposed studies](docs/mind-progress/stage1-final.md#proposed-next-steps)

## Language-model experiments

Two experiments have run. Results are preliminary: one data set and no independent replication. The preregistered result of 002 rests on one training seed; a second was scored after the time limit.

**Experiment 001.** We changed the internal signal of one sentence in a list of five while a model read it, then asked the model which sentence was affected. Earlier work did this by *adding* signal. We also *removed* it. Accuracy is at the early layer and high strength; chance is 20%.

| | Qwen2.5-0.5B | Qwen2.5-1.5B |
|---|---|---|
| Signal added: names the right sentence | 13.0% | 70.0% |
| Signal removed: names the right sentence | 18.2% | 68.5% |
| Signal removed: asked to pick *any* sentence | 13.0% | 55.0% |
| Signal removed: outside observer of the output | 36.0% | 71.2% |
| Signal removed: linear classifier on the model's state | 95.5% | 99.2% |

- The larger model finds the sentence. The smaller one does not.
- Much of the effect appears even when the question has nothing to do with a disturbance.
- For removed signal, the model's report does no better than an outside observer.
- Shuffling the words in the *text* produces the same behaviour, and at a middle layer the ability disappears.

The preregistered rule says continue. We recommend redesigning first, because the results fit a simpler account: the model notices an odd sentence, not a change in its own processing. See the [discussion](docs/DISCUSSION_001.md) and [full tables](results/experiment_001/RESULTS.md).

**Experiment 002.** A hidden change is made inside Qwen2.5-1.5B while it reads. A small adapter (frozen base model) is trained to report on it, then tested on kinds, layers and strengths it never trained on. It stopped at its two-hour limit. [Report](docs/REPORT_002.md), [preregistration](docs/PREREGISTRATION_002.md), [full tables](results/experiment_002/RESULTS.md).

![Experiment 002 architecture with frozen model, adapter, untouched twin and controls](docs/assets/architecture.svg)

| Preregistered test | Trained report (%, 95% interval) | Result |
|---|---|---|
| S1: was anything changed? (new kinds) | 69.0 [66.8, 71.2], needed lower limit above 70 | fail |
| S2: text or its own processing? | 92.1 [90.0, 93.9]; input-only control 97.3 | fail |
| S3: which part? (chance 33) | 54.7 [51.8, 57.3] | pass |
| S4: will its answer be right? (AUC) | 78.5; its own answer confidence 82.4 | fail |
| P1: which part, against an untouched twin and outside rivals | 54.8; best rival 37.3 | pass |
| P2: will the change spoil its answer? (AUC) | 76.9; its own answer confidence 79.6 | fail |

Outcome under the preregistered rule: **trained kinds only**. The table is the preregistered run. A second seed, scored after the time limit, gives the same pass or fail on all six ([comparison](results/experiment_002_post_budget/COMPARISON.md)).

S3 and P1 show that a trained readout of the changed model's memory carries some information about which part was changed, beyond what the rivals had. It is weaker than it sounds: the outside observer learned almost nothing about the part, a linear classifier reading the model's states does better (63.2 on new kinds), and on new layers accuracy falls to 41.5. It is not evidence of natural self-monitoring or consciousness.

## What is and is not new

Asking a model to locate a disturbed sentence, random-vector controls, probe comparisons and unrelated-question controls all come from [earlier work](docs/LITERATURE_REVIEW.md). In our search we found no localisation study that removes signal. That is the only part we describe as possibly new.

## Contents

| Path | What it holds |
|---|---|
| [docs/PREREGISTRATION_001.md](docs/PREREGISTRATION_001.md) | Hypotheses, tests and decision rule, committed before the test data |
| [docs/METHODOLOGY.md](docs/METHODOLOGY.md) | Evidence levels and rules |
| [docs/REPRODUCE.md](docs/REPRODUCE.md) | Commands |
| [docs/LIMITATIONS.md](docs/LIMITATIONS.md) | Known limitations |
| [docs/PREREGISTRATION_002.md](docs/PREREGISTRATION_002.md) | Experiment 002: can a model tell a change inside it from a change in its text? |
| [docs/DIAGNOSTICS_002.md](docs/DIAGNOSTICS_002.md) | Checks of the interventions and the computation before 002 |
| [docs/HARDWARE.md](docs/HARDWARE.md) | Hardware and computing requirements |
| [docs/LITERATURE_REVIEW.md](docs/LITERATURE_REVIEW.md) | Academic references, with what was and was not read in full |
| [docs/THIRD_PARTY.md](docs/THIRD_PARTY.md) | Model and software licences |
| `aware/`, `tests/`, `configs/` | Code, tests and settings |
| [docs/REPORT_002.md](docs/REPORT_002.md) | Experiment 002 report: successes and failures |
| `results/` | Tables and raw model answers |

## Quick start

```
git clone https://github.com/CerealNose/AWARE.git
cd AWARE
python -m pip install -e ".[dev]"
pytest -q
```

Python 3.12 or later. The tests need no download or GPU.

## Key references

- [Hahami et al. 2025](https://doi.org/10.48550/arXiv.2512.12411): localising disturbances in a model's processing, and the question wording reused in experiment 001.

The [literature review](docs/LITERATURE_REVIEW.md) gives the full list and says which papers were not read in full.

## Citing

Use [CITATION.cff](CITATION.cff) (GitHub's "Cite this repository" button), and give the release or commit. Please also report which results are preliminary.

## Licence

MIT for this code. The models are downloaded separately under their own licences.
