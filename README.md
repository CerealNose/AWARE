# AWARE

> **Development branch `artificial-mind`.** Two separate lines of work live here. The published research on self-monitoring in language models (release v0.1.0) is unchanged and starts at [Language model research](#language-model-research). This first part describes **AWARE-Mind**, a new experiment whose first stage, a follow-up to it, two memory studies and a test of both memories together have finished. The program now uses both memories. A follow-up on how it chooses between them failed in practice and was stopped. A second try, with one reader retrained, met all six of its marks, and the program now uses it. Looking ahead before moving was stopped at its first check, in the open valley and again with walls: there was too little to gain. In a separate study, agents given a map of what they had seen, written by code, earned about a tenth more in a walled valley; the program does not use it.

## AWARE-Mind

A small agent that learns by experience in a simulated valley. It has no language model inside. A replaceable language interface lets you ask it questions, and the AWARE Cognitive Laboratory shows what it does. It is a study of adaptive behaviour. It is not conscious, and nothing here claims that it is.

![The memory screen: what this visit started from, and first meals so far](docs/screenshots_chooser2/17-own-memory.png)

![The laboratory, showing the valley and the last decision](docs/screenshots_chooser2/04-virtual-environment.png)

![Asking it questions](docs/screenshots_chooser2/02-communication.png)

More screens: [dashboard](docs/screenshots_chooser2/01-dashboard.png), [neural activity](docs/screenshots_chooser2/03-neural-activity.png), [controls and the memory off switch](docs/screenshots_chooser2/14-system-controls.png). All are from the running Windows program as it now opens: version B, seed 11, with both memories. No language model was connected, so the replies are AWARE's own facts, unedited. The counts on the memory screen come from one individual's own journal and are not a test. [Earlier screens](docs/screenshots) show the program before memory, with the standard core, seed 1, which is **not validated**.

### Stage 3h in brief

Can an agent earn more with a map of what it has seen? **All three pass rules were met on the one scored round.** In a walled valley, agents with the map earned 10.4% more energy than twins whose map held only the current view [9.0, 11.8], and all five pairs were ahead. The map is written by code: this is not a memory the agent learned to write. With two rule changes one network did worse than its twin, and in a larger valley a hand-written rule reading the map beat the trained agents. [Full results](docs/mind/RESULTS_3H.md) and [rules](docs/mind/STAGE3H.md).

### Odd places, second try, in brief

The facts reader was retrained in a world where one place in 8 breaks its region's rule. Nothing else changed from the first try. **All six pass marks were met on the one scored round, narrowly.** The first meal was right 82.1% of the time [75.6, 88.7] on return visits and 80.7% [73.4, 87.9] at new places, where 80% was needed, and three of the five networks were below 80% at new places. At odd places seen before it was right 80.3% of the time, against 20.0% with facts alone, so place memory now has a job. The earlier arrangement was still better on return visits (84.4%), and a plain counting rule reading the same memory was right 98.5% of the time. [Full results](docs/mind/RESULTS_CHOOSER2.md) and [rules](docs/mind/CHOOSER2.md).

### Both memories together, in brief

Does one individual that fills its own memory still choose well? **All five pass marks were met on the one scored round.** The first meal was right 84.6% of the time [80.1, 89.1] on return visits and 84.7% [79.2, 90.1] at new places, and 50.0% with no memory. **Place memory added nothing**: facts about the region alone did as well, and after a rule reversal preferring a place's old meals did harm. A plain counting rule reading the same memory was right 100% of the time. What to remember and forget is programmed, not learned. [Full results](docs/mind/RESULTS_TOGETHER.md) and [rules](docs/mind/TOGETHER.md).

### Odd places and a new chooser, in brief

Can place memory earn its keep if some places break their region's rule? **Practice missed three of six pass marks, so the experiment stopped before scoring.** The new design, a new chooser with slower forgetting, was right 66.3% of the time on returns, against 84.1% for the one in use. A plain rule reading the same memory was right 98.8%, so what failed is turning region facts into a starting state. The program was not changed then. These are practice figures. [Results](docs/mind/RESULTS_CHOOSER.md) and [design](docs/mind/CHOOSER.md).

### Stage 4b in brief

Would looking ahead pay where walls make the way matter? **Stage 4b also stopped at its first check, so no planner was built or scored.** In two walled valleys, a helper with true knowledge of the way to a good berry in view gained 5.8% and 7.6% in energy, where 10% was needed to go on. A helper that also remembered berries gained 17.3% and 19.4%, which was for information only. One agent was tested in each valley. [Results](docs/mind/RESULTS_4B.md).

### Stage 4 in brief

Does looking ahead before moving beat acting on habit? **Stage 4 stopped at its first check, so no planner was built or scored.** Given true knowledge of each move's result and of the way to a good berry in view, the agent gained 2.0% in energy at best, where 10% was needed to go on. Helpers added afterwards, with no ban on harmful moves, reached 8.4%. This is about one small world, not about planning in general. [Results](docs/mind/RESULTS_4.md).

### Stages 3e and 3f in brief

Could a rule learn how fast to forget from noisy evidence? **Both stages stopped at their early check, so no forgetting rule was built or scored.** In stage 3e one fixed speed came within 6.8 points of each condition's best. In stage 3f, with changes at unpredictable times, an exact observer that could only forget beat the best single speed by 4.8 points, under the 8 required. [The record](docs/mind/STOPS_3E_3F.md).

### Stage 3d in brief

Does rehearsing stored lives that include random moves keep more of the first world? **Stage 3d passed all three pass rules on its one scored round.** Networks kept 92% [91, 94] of their first-world energy and reached 106% [103, 109] of it in the mirrored world, and kept 8 points [2, 15] more than the same networks rehearsing their own moves. Those comparison networks also cleared both 80% marks on average this time, so the marks alone do not show that the random moves were needed. The method needs lives stored before the change; nothing here is learned forgetting. [Full results](docs/mind/RESULTS_3D.md) and [rules](docs/mind/STAGE3D.md).

### Stage 3c in brief

Can a network learn mirrored moves without losing the first world? **Stage 3c did not pass.** With rehearsal of stored lives, networks kept 69% [55, 84] of their first-world energy and reached 64% [20, 109] of it in the mirrored world; both needed 80%. They did beat no protection, which kept nothing. A weight penalty never learned the mirrored world. [Full results](docs/mind/RESULTS_3C.md) and [rules](docs/mind/STAGE3C.md).

### Stage 3b in brief

Can facts counted at some places help at places never visited? The first meal at a new place was right 85.4% of the time [80.7, 90.1] with the facts and 50.1% without, and **all six pass rules fixed before scoring were met**. A plain counting rule reading the same facts was right 100% of the time. After a rule reversal the agent recovered only because old meals are discounted at a rate set by hand, after two practice runs with slower discounting had failed: this is engineered forgetting, not learned. [Full results](docs/mind/RESULTS_3B.md), [rules](docs/mind/STAGE3B.md) and [memory screen](docs/screenshots/16-claims.png).

### Stage 3a in brief

Can a frozen agent use meals stored outside its weights when it returns to a place? Its first meal was right 85.2% of the time [80.5, 89.8] with the store and 49.4% without, and **all six pass rules fixed in advance were met**. The energy gain was small, an out-of-date memory did harm, and a plain rule reading the latest meal does better than the agent. This is one part of stage 3, not all of it. [Full results](docs/mind/RESULTS_3.md) and [memory screen](docs/screenshots/15-memory.png).

### Stage 1b in brief

A follow-up gave harmful and good meals equal weight in training. **That version is validated under its fixed rule:** it foresaw meal outcomes 85.3% of the time [83.5, 87.1], needing 80%. The same length of training without the change reached 78.8%. It does not tell good berries from bad any better: it says "harm" more often, and its probabilities are less accurate. Both versions fail the two reported tests. The one for memory across empty steps turned out to be flawed: the cores remember which berry was good, but expect the rule to have swapped, as it does in training. [Full results](docs/mind/RESULTS_1B.md).

### Stage 1 in brief

**No configuration was validated under the rule fixed in advance.** Four strengths of prediction training were compared over five seeds.

| | Standard (W 1) | W 0.1 | W 0.03 | None (NoP) |
|---|---|---|---|---|
| Energy (hand-written agent 25.9) | 32.5 | 39.5 | 40.7 | 42.5 |
| Good berry chosen after a hidden change | 74% | 88% | 90% | 94% |
| Next view foreseen | 89.7% | 88.1% | 86.4% | 84.3% |
| Meal outcome foreseen (needed 80%) | 74.6% | 75.3% | 73.1% | 73.7% |

Training the network to predict slowed learning to act. With twice the training most of that gap closed. The criterion that failed can be reached: an observer who knows the valley's rules scores 87.3% on the same test. An earlier version of this page wrongly said the mark was out of reach. [Full results](docs/mind/RESULTS.md).

![Stage 1 results in the laboratory](docs/screenshots/11-experiment-results.png)

### Status of each capability

| Capability | Status |
|---|---|
| Perceiving, acting, foraging | Measured: criterion met |
| Predicting the next view and the outcome of a meal | Measured: criterion missed in stage 1 (73% to 75%, needed 80%); met in stage 1b by the balanced-meals version (85%), by calling harm more often |
| Adapting within a life to a hidden change | Measured: criterion met, also in seven unseen versions of the valley |
| Identity, journal, exact restart | Implemented, covered by automated tests |
| Language interface | Implemented, covered by automated tests; recognises 58% of test messages with keywords, no better with the two local models tried |
| Using a named place's past meals on a later visit | Measured: stage 3a criteria met; used by the living agent; with the facts below it added nothing until some places broke their region's rule |
| Using facts about traits at places never visited | Measured: stage 3b criteria met; used by the living agent, with a reader retrained for places that break the rule; forgetting is a fixed setting, not learned |
| Learning mirrored moves without losing the first world | Measured: stage 3c criteria not met; stage 3d criteria met, with lives stored before the change; a study, the living agent does not use it |
| Looking ahead before moving | Checked only: hand-made helpers with true knowledge added 8.4% in the open valley and under 8% with walls; stages 4 and 4b stopped, nothing built |
| Using a map of what it has seen | Measured: stage 3h criteria met in a walled valley, with a map written by code; a study, the living agent does not use it |
| Semantic concepts formed by the agent, learned forgetting, self-model, metacognition, curiosity, own goals, internet research, voice, images | Planned, not built |

Criteria were fixed before the runs: [hypotheses](docs/mind/HYPOTHESES.md). See also the [results](docs/mind/RESULTS.md), [research review](docs/mind/RESEARCH.md), [architecture](docs/mind/ARCHITECTURE.md), [language interface](docs/mind/LANGUAGE_INTERFACE.md), [roadmap](docs/mind/ROADMAP.md), [decisions](docs/mind/DECISIONS.md) and [failure log](docs/mind/FAILURE_LOG.md).

### Run it

```
pip install -e .[lab]
python -m aware_mind.stage1        # train and test every configuration, resumes if stopped
python -m aware_mind.stage1b       # the follow-up: ten runs, then the control
python -m aware_mind.stage3        # stored meals: needs the stage 1b networks
python -m aware_mind.stage3b       # facts about traits: needs the stage 1b networks
python -m aware_mind.stage3c       # rehearsal and weight penalty: needs the stage 1b networks
python -m aware_mind.stage3d --networks   # wider stored lives, new networks; then --practice, then no option
python -m aware_mind.together_run  # both memories together: needs stage 1b, 3 and 3b files
python -m aware_mind.stage3g       # the facts reader retrained on odd places; then --rest for the other four
python -m aware_mind.stage3h run   # a map of seen cells: needs the stage 4b networks; then score
python -m aware_mind.chooser_run --config configs/mind_chooser2.json   # odd places, second try: --practice, then no option
python -m aware_mind.gui           # open the laboratory: version B, seed 11, with both memories (needs stage 1b, 3 and 3g files)
python -m aware_mind.gui --mind mind_plain --no-memory   # a new individual with one valley and no memory
python -m aware_mind.check         # test that the language interface changes nothing
```

Python 3.12. The full experiment takes roughly 7 to 8 hours on an RTX 3060. The laboratory runs on the processor alone. To connect a language model, open the "Language model" screen. Ollama models on the same computer need no key.

## Language model research

[![tests](https://github.com/CerealNose/AWARE/actions/workflows/tests.yml/badge.svg)](https://github.com/CerealNose/AWARE/actions/workflows/tests.yml)

Open research into functional introspection, neural self-monitoring and privileged self-knowledge in language models.

**Can a language model tell what is happening inside it, or does it only look that way?**

AWARE runs small, preregistered tests of whether language models can report on their own computation. It studies function. It cannot show consciousness or experience, and makes no claim about either.

## Status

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
pip install -e .[dev]
pytest -q
```

Python 3.12 or later. The tests need no download or GPU.

## Key references

For the artificial mind (the [research review](docs/mind/RESEARCH.md) gives the full list):

- [Wang 2016](https://doi.org/10.48550/arXiv.1611.05763) (not read in full) and [Duan 2016](https://doi.org/10.48550/arXiv.1611.02779): a recurrent network can learn to adapt within one life without changing its weights.
- [Schulman 2017](https://doi.org/10.48550/arXiv.1707.06347): proximal policy optimisation, used to train the agents.
- [Ritter et al. 2018](https://doi.org/10.48550/arXiv.1805.09692): bringing back stored states in such an agent; the closest prior work found for stage 3a.
- [Kim et al. 2023](https://doi.org/10.1609/aaai.v37i1.25075): general facts stored with counts; the closest prior work found for stage 3b.
- [Garivier and Moulines 2008](https://doi.org/10.48550/arXiv.0805.3415): a fixed discount on old rewards, the same kind of rule as stage 3b's half-life.
- [Rolnick et al. 2019](https://doi.org/10.48550/arXiv.1811.11682): rehearsing stored behaviour (CLEAR); stages 3c and 3d use its behaviour-copying part.
- [Laskey et al. 2017](https://doi.org/10.48550/arXiv.1703.09327): noise added while the expert's answers stay the targets (DART); close to stage 3d's random moves.

For the language model research:

- [Hahami et al. 2025](https://doi.org/10.48550/arXiv.2512.12411): localising disturbances in a model's processing, and the question wording reused in experiment 001.

The [literature review](docs/LITERATURE_REVIEW.md) gives the full list and says which papers were not read in full.

## Citing

Use [CITATION.cff](CITATION.cff) (GitHub's "Cite this repository" button), and give the release or commit. Please also report which results are preliminary.

## Licence

MIT for this code. The models are downloaded separately under their own licences.
