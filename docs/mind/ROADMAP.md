# Roadmap

A stage starts only when the one before has met criteria fixed in advance.

| Stage | Question | Evidence needed | Status |
|---|---|---|---|
| 1. Minimal organism | Can it learn to perceive, act, predict and adapt? | `HYPOTHESES.md` | finished. H1, H3, H5a and H5b met; H2a missed, so nothing is validated |
| 2. Communication | Can people ask it things without a language model passing off its own knowledge? | labelled questions, rejected inventions, identical behaviour with and without | built; behaviour unaffected; topic recognition weak (58%) |
| 3. Persistent memory | Does a store the core can read improve later lives? | gain over the same core with an empty or shuffled store, after restarts; less forgetting than H8 | next, once it is decided how to treat the missed H2a |
| 4. World model | Does using predictions to choose beat not using them? | gain over the same core without planning, in new worlds | planned |
| 5. Self-model | Does it notice and adapt when its own body changes? | faster recovery than an identical agent without one | planned |
| 6. Metacognition | Does its confidence track its errors, and change what it does? | calibration on new worlds, and a gain from acting on it | planned |
| 7. Curiosity | Does self-chosen exploration speed up learning? | gain over random exploration with equal steps | planned |
| 8. Internet research | Can it answer new questions with checked sources? | to be defined | planned |
| 9. Abstract reasoning | Does it form concepts that transfer? | to be defined | planned |
| 10. Integration | Is the whole better than its parts? | to be defined | planned |

**Why stage 3 is next.** Everything the agent works out is lost at the end of a life. H8 showed that later training damages the first skill. By its own rule the gate to stage 3 is not met, because no configuration reached the 80% mark for foreseeing meal outcomes, which can be reached. Going on is a decision for the project owner, not something the results grant. Stages 5 to 7 need experience that lasts.
