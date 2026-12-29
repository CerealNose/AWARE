# Decisions

| Date | Decision | Reason |
|---|---|---|
| 28 Dec 2026 | Develop on the branch `artificial-mind`, in a separate package and folder | The published AWARE research studies language models. This is a different experiment. The earlier code, results and history stay untouched |
| 28 Dec 2026 | Park experiment 003 on its own branch | Its pilot met the rule for stopping. The master specification replaced it |
| 28 Dec 2026 | Start with a GRU agent, not a world-model or symbolic system | Smallest design that can adapt within a life, with clean ablations. See `RESEARCH.md` |
| 28 Dec 2026 | Read PyTorch from the existing environment, install the rest separately | Avoids a second 2.5 GB copy and leaves the older projects' environment unchanged |
| 28 Dec 2026 | Freeze standard, W0.1, W0.03 and NoP, with no more tuning on this valley | W had been tried at five values on one seed. More would fit the valley, not test the idea |
| 28 Dec 2026 | Choose the individual by a fixed rule that weighs prediction, not by highest energy | The aim is a general learner. Eating blindly already earns about 18 units |
| 28 Dec 2026 | Ship seven screens, not fourteen | The other seven would show functions that do not exist |
| 28 Dec 2026 | Read API keys from environment variables | Nothing to store, so nothing to leak |
| 29 Dec 2026 | Make one more, final attempt at H2a on this valley (stage 1b), with its rules published first | The mark can be reached, and harmful meals were rare in training |

Decisions already recorded here also serve as the development log. `EXPERIMENTS.md` and `BENCHMARKS.md` from the specification are covered by `HYPOTHESES.md` and `RESULTS.md`, to avoid saying things twice.
