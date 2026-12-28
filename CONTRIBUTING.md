# Contributing

Corrections, failed replications and stronger baselines are the most useful contributions.

1. **State the question first.** A new experiment needs a file in `docs/` with its hypotheses, data, tests and stopping rule, committed before its test data is run.
2. **Do not weaken a baseline.** If a change makes a baseline worse, explain why in the pull request.
3. **Never edit a finished experiment.** Correct it with a dated note, and keep the original numbers.
4. **Keep it small.** Add infrastructure only when an experiment needs it.
5. Run `ruff check .` and `pytest -q` before opening a pull request.

Do not commit model weights, private data, credentials or personal file paths. Claims about consciousness or experience are out of scope: nothing here can test them.
