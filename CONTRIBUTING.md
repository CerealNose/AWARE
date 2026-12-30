# Contributing

Corrections, failed replications and stronger baselines are the most useful contributions.

1. **State the question first.** A new experiment needs a file in `docs/` with its hypotheses, data, tests and stopping rule, committed before its test data is run.
2. **Do not weaken a baseline.** If a change makes a baseline worse, explain why in the pull request.
3. **Never edit a finished experiment.** Correct it with a dated note, and keep the original numbers.
4. **Keep it small.** Add infrastructure only when an experiment needs it.
5. Run `ruff check .` and `pytest -q` before opening a pull request.

Do not commit model weights, private data, credentials or personal file paths. Claims about consciousness or experience are out of scope: nothing here can test them.

## Publishing research updates

Start a short-lived branch from the latest target branch. Open a pull request for each substantive change, including reports, protocols and corrections. Keep protocol changes separate from scored results so readers can see which rules were fixed before training.

- Target [artificial-mind](https://github.com/CerealNose/AWARE/tree/artificial-mind) for agent experiments and their evaluation records. Publish the protocol before scoring.
- Target [main](https://github.com/CerealNose/AWARE/tree/main) for the public overview and website. Link to the exact research commit so readers can reproduce the comparison even after the branch advances.
- In the pull request, identify the question, list the checks you ran and distinguish practice from formal scoring. For a correction, link the earlier finding and explain what changed.

Check the diff and test results before merging. Routine automated badge and progress updates can continue directly on main. Publish final verdicts separately after checking the evidence.
