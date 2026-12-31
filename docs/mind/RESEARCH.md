# Research review and choice of architecture

**Conclusion.** Begin with a small recurrent agent that learns to act and to predict at once, tested against the same agent without prediction and without memory. The evidence favours a plain recurrent learner as the opponent to beat, and warns that prediction can get in the way of acting.

"Not read in full" marks work known only from its abstract, record or reputation. The rest were read as excerpts of their methods and results. Every reference was checked against OpenAlex or its publisher record.

## What the evidence supports

**Memory in a recurrent state can hold a fast learner.** A recurrent network that receives its own rewards and actions can learn, through slow training, to learn quickly within a lifetime without changing its weights ([Duan 2016](https://doi.org/10.48550/arXiv.1611.02779); [Wang 2016](https://doi.org/10.48550/arXiv.1611.05763), not read in full). This is the smallest known mechanism for adapting to a hidden rule, so stage 1 uses it.

**A simple recurrent learner is a strong opponent.** Tuned carefully, it matched or beat more specialised methods in most of the partly observed tasks tested, including a method with a learned model of the world in 7 of 8 cases ([Ni 2021](https://doi.org/10.48550/arXiv.2110.05038)). Any added mechanism has to beat it on equal terms.

**Extra learning goals help or hurt depending on the goal.** In [Jaderberg 2016](https://doi.org/10.48550/arXiv.1611.05397), learning to control and to predict reward sped up learning. Learning to reconstruct the input sped up early learning but made the final scores worse, which the authors put down to effort spent on irrelevant detail. This is the closest published parallel to our W sweep.

**Learned world models work at scale.** Agents that plan or practise inside a learned model solve many tasks with one set of settings ([Hafner 2025](https://doi.org/10.1038/s41586-025-08744-2), not read in full; [Hafner 2020](https://doi.org/10.48550/arXiv.1912.01603), not read in full). They are larger and have more parts than stage 1 can justify. They are the natural candidate for stage 4.

**Self-models can be tested by behaviour.** A robot that kept a model of its own body recovered from damage by updating it ([Bongard 2006](https://doi.org/10.1126/science.1133687), not read in full). That is the form of evidence stage 5 needs: a changed body, and better recovery than an identical agent without the model.

**Forgetting is the default.** Networks trained on a second task lose the first unless something protects it ([Kirkpatrick 2017](https://doi.org/10.1073/pnas.1611835114), not read in full; [Parisi 2019](https://doi.org/10.1016/j.neunet.2019.01.012), not read in full). H8 measures this before any remedy is added.

**Few seeds mislead.** Reinforcement learning results vary widely between seeds ([Henderson 2018](https://doi.org/10.1609/aaai.v32i1.11694), not read in full), and comparisons on a handful of runs need intervals ([Agarwal 2021](https://doi.org/10.48550/arXiv.2108.13264), not read in full).

**Training method.** The agents are trained with proximal policy optimisation, using its clipped objective ([Schulman 2017](https://doi.org/10.48550/arXiv.1707.06347)), with advantages from generalised advantage estimation ([Schulman 2015](https://doi.org/10.48550/arXiv.1506.02438)).

## Theories of consciousness, used only as sources of mechanisms

A review by 19 authors turned the main theories into computational properties and found no strong candidate for consciousness among existing systems ([Butlin 2023](https://doi.org/10.48550/arXiv.2308.08708)). We take testable mechanisms from them, not claims.

| Theory | Mechanism worth testing | Stage |
|---|---|---|
| Global workspace ([Baars 2005](https://doi.org/10.1016/S0079-6123%2805%2950004-9), not read in full) | a limited shared channel between parts | when there are several parts to coordinate |
| Higher-order theory ([Lau 2011](https://doi.org/10.1016/j.tics.2011.05.009), not read in full); a network that bets on its own answers ([Cleeremans 2007](https://doi.org/10.1016/j.neunet.2007.09.011), not read in full) | a second network that judges the first | 6 |
| Attention schema ([Webb 2015](https://doi.org/10.3389/fpsyg.2015.00500), not read in full) | a model of the system's own attention | 5 or 6 |
| Predictive processing and active inference ([Friston 2010](https://doi.org/10.1038/nrn2787), not read in full; [Tschantz 2020](https://doi.org/10.48550/arXiv.2002.12636), not read in full) | learning from prediction error; acting to reduce uncertainty | 1, 4, 7 |
| Curiosity ([Oudeyer 2007](https://doi.org/10.1109/TEVC.2006.890271), not read in full; [Pathak 2017](https://doi.org/10.1109/CVPRW.2017.70), not read in full) | reward for learning progress, or for surprise | 7 |

## Candidate architectures

The ratings are our judgement for a first agent on one RTX 3060, not measurements.

| Candidate | For | Against | Use |
|---|---|---|---|
| **Recurrent agent (GRU) with prediction** ([Cho 2014](https://doi.org/10.3115/v1/D14-1179), not read in full) | small, fast, adapts within a life, prediction can be switched off cleanly | short memory, little structure to inspect | **chosen for stage 1** |
| LSTM ([Hochreiter 1997](https://doi.org/10.1162/neco.1997.9.8.1735), not read in full) | similar | more parts for no expected gain here | alternative |
| Transformer, state-space model ([Gu 2023](https://doi.org/10.52202/087200-0020), not read in full) | long contexts | their advantage needs longer histories than 200 steps | reconsider at stage 3 |
| Dreamer-style world model | plans in imagination, strong results | many interacting parts, hard to ablate first | stage 4 |
| Joint-embedding prediction ([Assran 2023](https://doi.org/10.1109/CVPR52729.2023.01499), not read in full; for agents, [Guo 2020](https://doi.org/10.48550/arXiv.2004.14646), not read in full) | predicts meaning, not every detail, which may avoid the interference seen here | can collapse; harder to read out | strong stage 4 candidate |
| External memory network ([Graves 2016](https://doi.org/10.1038/nature20101), not read in full) | explicit reads and writes | hard to train | stage 3 candidate |
| Spiking network ([Neftci 2019](https://doi.org/10.1109/MSP.2019.2931595), not read in full) | low energy on special hardware | no benefit on this GPU, slower training | not now |
| Soar, ACT-R, LIDA ([Laird 2012](https://doi.org/10.7551/mitpress/7688.001.0001); [Anderson 2004](https://doi.org/10.1037/0033-295X.111.4.1036); [Franklin 2013](https://doi.org/10.1109/TAMD.2013.2277589); none read in full) | clear roles for memory, goals and decisions | knowledge is mostly programmed, which conflicts with learning by experience | source of module boundaries |
| MicroPsi, Leabra, hierarchical temporal memory, OpenCog, NARS ([Bach 2009](https://doi.org/10.1093/acprof:oso/9780195370676.001.0001) and [Hawkins 2016](https://doi.org/10.3389/fncir.2016.00023), not read in full) | ideas on needs, biology and sequence memory | we did not find a direct comparison on tasks like ours | not reviewed in depth |
| Neuro-symbolic ([Garcez 2023](https://doi.org/10.1007/s10462-023-10448-w), not read in full) | readable knowledge | needs concepts to exist first | stage 9 |

A survey of 40 years of cognitive architectures ([Kotseruba 2018](https://doi.org/10.1007/s10462-018-9646-y), not read in full) would be the starting point for a deeper comparison. That comparison was not made before stage 3.

## Memory and forgetting, added for stage 3

Stage 3 used neither a learned external memory nor a longer-context model. The program writes meals or counts into a store, and a small reader turns them into the frozen agent's starting state.

| Question | Prior work | Bearing on this project |
|---|---|---|
| Bringing back an earlier state | [Ritter et al. 2018](https://doi.org/10.48550/arXiv.1805.09692): an agent stores its own states under a key for the situation and brings them back through learned gates | closest prior work found for stage 3a; ours stores meals, not states |
| Facts apart from episodes | [Kim et al. 2023](https://doi.org/10.1609/aaai.v37i1.25075): facts with counts, apart from dated episodes; a learned rule chooses what to store | closest prior work found for stage 3b; our storing is fixed and the reading is learned |
| A fast store and a slow one | [McClelland et al. 1995](https://doi.org/10.1037/0033-295X.102.3.419) (not read in full); [Kumaran et al. 2016](https://doi.org/10.1016/j.tics.2016.05.004) (not read in full): specifics are learned fast and shared structure slowly, in separate systems | background only; a table of counts is not slow learning in weights, so this is not a test of it |
| Inferring hidden rules | [Wang et al. 2021](https://doi.org/10.48550/arXiv.2102.02926): agents far below an ideal observer on the Alchemy benchmark | a harder test that has not been attempted here |
| Which feature matters | [Niv et al. 2015](https://doi.org/10.1523/JNEUROSCI.2978-14.2015); [Wilson and Niv 2012](https://doi.org/10.3389/fnhum.2011.00189): people narrow attention to a few features | background for the choice between traits |
| Forgetting by a fixed discount | [Garivier and Moulines 2008](https://doi.org/10.48550/arXiv.0805.3415): older rewards count for less, so changes can be followed | the same kind of discount as the two-visit half-life, which was set by hand |
| Learning how fast to forget | [Nassar et al. 2010](https://doi.org/10.1523/JNEUROSCI.0822-10.2010); [Behrens et al. 2007](https://doi.org/10.1038/nn1954) (not read in full): people raise their learning rate when the world changes | candidate for a separate experiment |

## Forgetting when changes are unannounced, added for stages 3e and 3f

| Question | Prior work | What this project takes from it |
|---|---|---|
| The best possible rule | [Adams and MacKay 2007](https://doi.org/10.48550/arXiv.0710.3742): exact online inference over the time since the last change, when what follows a change is independent of what came before | stage 3f's ceiling is this model, cut down to six possible rules per region. A change here swaps the berries, so a rule that knew that could do better still; that figure is reported beside it |
| Learning how often changes come | [Wilson et al. 2010](https://doi.org/10.1162/NECO_a_00007): the rate of change is itself inferred from the data | not used by stage 3f's observer, which is given the rate |
| What should move the rate of forgetting | [Nassar et al. 2010](https://doi.org/10.1523/JNEUROSCI.0822-10.2010): a cut-down ideal observer sets its learning rate from how surprising an outcome is and how long things have been stable | the planned learned rule was to be shown surprise and how much count it holds; it was not built |
| Whether a network can learn this | [Genewein et al. 2023](https://doi.org/10.48550/arXiv.2302.03067): networks trained on coin flips whose bias switches nearly matched the Bayes-optimal predictor, and when the switches came at regular intervals they learned the intervals and did as well as one told them; some were less robust off the training distribution | changes in stage 3f come at irregular times, so that a timetable cannot be learned |
| Learned forgetting gates | [Gers et al. 2000](https://doi.org/10.1162/089976600300015015), read as the 1999 technical report: a network can learn when to clear its own memory | the general idea; the planned rule was to set how much of a count table to keep, not a cell's contents |
| Mixing several forgetting speeds | [Herbster and Warmuth 1998](https://doi.org/10.1023/A:1007424614876) (not read in full): follow whichever expert has done best lately | the planned untrained rival in stage 3f, not built |

Stage 3e, which came before 3f, asked whether one fixed forgetting speed was enough on noisy, brief visits with changes on a regular timetable. Its stop rule fired (one speed came within 6.8 points of each condition's best; the limit was 8), so no forgetting rule was built there. Stage 3f's check stopped too: with changes at irregular times, an exact observer that could only forget was 4.8 points ahead of the best single speed, under the 8 required. [Both records](STOPS_3E_3F.md).

## Coverage

This is the review needed to choose stage 1, with the memory work for stage 3 added later. It is not the full review in the master specification. Developmental robotics, artificial life, open-ended learning and meta-learning beyond recurrent agents still need proper reading.
