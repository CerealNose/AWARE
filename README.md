# AWARE

**Can a language model tell what is happening inside it, or does it only look that way?**

AWARE runs small, preregistered tests of whether language models can report on their own computation. It studies function. It cannot show consciousness or experience, and makes no claim about either.

## Status

One experiment is finished. A second is preregistered and has had its [diagnostics](docs/DIAGNOSTICS_002.md) and a short pilot, but has not been run.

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
| [docs/THIRD_PARTY.md](docs/THIRD_PARTY.md) | Model and software licences |
| `aware/`, `tests/`, `configs/` | Code, tests and settings |
| `results/` | Tables and every raw model answer |

## Quick start

```
pip install -e .[dev]
pytest -q
```

Python 3.12 or later. The tests need no download or GPU.

## Licence

MIT for this code. The models are downloaded separately under their own licences.
