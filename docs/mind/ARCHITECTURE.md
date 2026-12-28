# Architecture

Three layers, kept apart in code and by tests.

```
  you  <->  language interface  <-- facts only --  Mind  <->  valley
            (replaceable)                          core, state, journal
```

| Layer | Files | Learned or programmed |
|---|---|---|
| A. Core | `core.py`, `learn.py` | learned from random weights |
| A. Continuing individual | `life.py`: state, identity, journal, save and restore | programmed |
| B. Language interface | `language.py` | programmed; may call a language model |
| C. Environment | `world.py`, `baselines.py` | programmed |
| Measurement | `evaluate.py`, `stage1.py`, `check.py` | programmed |
| Laboratory | `gui.py` | programmed |

## One step of the core

1. **Perceive.** A 5 by 5 view, the last move and the energy just got from each berry kind enter two layers of 192 units.
2. **Update.** A recurrent state of 192 units takes in what was perceived. This is the only memory.
3. **Foresee.** For each of five moves, it predicts the next view and whether it will be fed, harmed or neither.
4. **Act.** A separate output gives the chance of each move, and one is drawn.
5. **Compare.** The journal records what was foreseen and what happened.

The predictions do not feed into the choice. Whether they should is a question for stage 4.

445,741 weights in all. Training uses PPO on whole lives. Weights are fixed during a life, so learning within a life is carried by the recurrent state.

## Rules that tests enforce

- The core, the learner and the individual never import the language interface or the laboratory.
- The core takes the same actions with the interface off, on, failing or lying.
- A restart continues exactly where it stopped. After a crash, records newer than the last save are removed.
- The hidden rule cannot be read from the view.
- Every topic can be answered with no language model.

## What is not built

Lasting memory that the core can use, a self-model, metacognition, curiosity, its own goals, internet research, voice, images and documents. The journal is a record for people. The core cannot read it.
