# Roadmap

A stage starts only when the one before has met criteria fixed in advance.

| Stage | Question | Evidence needed | Status |
|---|---|---|---|
| 1. Minimal organism | Can it learn to perceive, act, predict and adapt? | `HYPOTHESES.md` | finished. Stage 1 validated nothing. In stage 1b, version B met H1, H2a, H3 and H5a, without ranking meals better than A |
| 2. Communication | Can people ask it things without a language model passing off its own knowledge? | labelled questions, rejected inventions, identical behaviour with and without | built; behaviour unaffected; topic recognition weak (58%) |
| 3. Persistent memory | Does a store the core can read improve later lives? | gain over the same core with an empty or shuffled store, after restarts; less forgetting than H8 | next, if the project owner decides to start it |
| 4. World model | Does using predictions to choose beat not using them? | gain over the same core without planning, in new worlds | planned |
| 5. Self-model | Does it notice and adapt when its own body changes? | faster recovery than an identical agent without one | planned |
| 6. Metacognition | Does its confidence track its errors, and change what it does? | calibration on new worlds, and a gain from acting on it | planned |
| 7. Curiosity | Does self-chosen exploration speed up learning? | gain over random exploration with equal steps | planned |
| 8. Internet research | Can it answer new questions with checked sources? | to be defined | planned |
| 9. Abstract reasoning | Does it form concepts that transfer? | to be defined | planned |
| 10. Integration | Is the whole better than its parts? | to be defined | planned |

**Why stage 3 is next.** Everything the agent works out is lost at the end of a life. H8 showed that later training damages the first skill. [Stage 1b](RESULTS_1B.md) met the gate under its fixed rule, with a limit worth knowing: the passing version calls harm more often and does not tell berries apart any better. Starting stage 3 is a decision for the project owner. Stages 5 to 7 need experience that lasts.
