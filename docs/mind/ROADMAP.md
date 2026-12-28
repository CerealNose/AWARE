# Roadmap

A stage starts only when the one before has met criteria fixed in advance.

| Stage | Question | Evidence needed | Status |
|---|---|---|---|
| 1. Minimal organism | Can it learn to perceive, act, predict and adapt? | `HYPOTHESES.md` | validation running |
| 2. Communication | Can people ask it things without a language model passing off its own knowledge? | labelled questions, rejected inventions, identical behaviour with and without | built; benchmark pending |
| 3. Persistent memory | Does a store the core can read improve later lives? | gain over the same core with an empty or shuffled store, after restarts; less forgetting than H8 | next |
| 4. World model | Does using predictions to choose beat not using them? | gain over the same core without planning, in new worlds | planned |
| 5. Self-model | Does it notice and adapt when its own body changes? | faster recovery than an identical agent without one | planned |
| 6. Metacognition | Does its confidence track its errors, and change what it does? | calibration on new worlds, and a gain from acting on it | planned |
| 7. Curiosity | Does self-chosen exploration speed up learning? | gain over random exploration with equal steps | planned |
| 8. Internet research | Can it answer new questions with checked sources? | to be defined | planned |
| 9. Abstract reasoning | Does it form concepts that transfer? | to be defined | planned |
| 10. Integration | Is the whole better than its parts? | to be defined | planned |

**Why stage 3 is next.** Everything the agent works out is lost at the end of a life. Whether forgetting between worlds is also a problem is measured by H8. Stages 5 to 7 need experience that lasts.
