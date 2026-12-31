# Roadmap

A stage starts only when the one before has met criteria fixed in advance.

| Stage | Question | Evidence needed | Status |
|---|---|---|---|
| 1. Minimal organism | Can it learn to perceive, act, predict and adapt? | `HYPOTHESES.md` | finished. Stage 1 validated nothing. In stage 1b, version B met H1, H2a, H3 and H5a, without ranking meals better than A |
| 2. Communication | Can people ask it things without a language model passing off its own knowledge? | labelled questions, rejected inventions, identical behaviour with and without | built; behaviour unaffected; topic recognition weak (58%) |
| 3. Persistent memory | Does a store the core can read improve later lives? | gain over the same core with an empty or shuffled store, after restarts; less forgetting than H8 | part 3a, stored meals for a named place, met its criteria ([results](RESULTS_3.md)). Part 3b, counted facts about traits used at new places, met its criteria ([results](RESULTS_3B.md)). Both together, filled by the individual itself, met their criteria and are now used by the program ([results](RESULTS_TOGETHER.md)). Less forgetting passed its marks in a separate study ([stage 3d](RESULTS_3D.md)); the program does not use it |
| 4. World model | Does using predictions to choose beat not using them? | gain over the same core without planning, in new worlds | stopped twice at its first check: too little to gain in the open valley ([results](RESULTS_4.md)) or with walls added ([results](RESULTS_4B.md)); nothing built or scored |
| 5. Self-model | Does it notice and adapt when its own body changes? | faster recovery than an identical agent without one | planned |
| 6. Metacognition | Does its confidence track its errors, and change what it does? | calibration on new worlds, and a gain from acting on it | planned |
| 7. Curiosity | Does self-chosen exploration speed up learning? | gain over random exploration with equal steps | planned |
| 8. Internet research | Can it answer new questions with checked sources? | to be defined | planned |
| 9. Abstract reasoning | Does it form concepts that transfer? | to be defined | planned |
| 10. Integration | Is the whole better than its parts? | to be defined | planned |

**Where stage 3 stands.** Meals stored outside the weights now carry over to a later visit ([stage 3a](RESULTS_3.md)). Counted facts about traits now carry over to places never visited ([stage 3b](RESULTS_3B.md)). One individual now keeps both and uses them in the program ([results](RESULTS_TOGETHER.md)); in that world place memory added nothing beyond the facts. The stage is not finished: the agent forms no concepts of its own, old evidence is discounted at a rate set by hand, and later training can still damage the program's first skill (H8). Stored lives with random moves limited that damage in a separate study that needed the experimenter's help ([stage 3d](RESULTS_3D.md)). A new way of choosing between the two memories, for places that break their region's rule, failed in practice and was not scored ([results](RESULTS_CHOOSER.md)). A second try, with the facts reader retrained on such places, met its criteria, narrowly, and the program now uses it ([results](RESULTS_CHOOSER2.md)). Learned, adaptive forgetting is a separate future experiment.
