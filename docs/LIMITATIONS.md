# Known limitations

## Experiment 001

- **Two small models from one family.** Nothing here speaks to larger models or other families.
- **Artificial interventions.** They may not resemble anything that happens in normal use.
- **Matching is approximate.** Strengths come from a coarse grid and are matched on one measure, the change in the next word for one question. Some removal cells fall short of the target because removal cannot exceed 100%. Compare groups with the measured impact beside them.
- **Removal is not silence.** Shrinking or averaging a state at one layer still lets later layers add to it, and the result may stand out in its own way. A positive result for removal would weaken the salience explanation but would not prove introspection.
- **One main wording.** A second wording from earlier work is reported as secondary.
- **Answer-bias correction** uses 40 untouched lists. Uncorrected results are reported too.
- **Self-reported timestamps.** The preregistration is a git commit, not a third-party registry entry.
- **AI involvement.** The code, the runs and the write-up were produced by an AI model (Claude) under human direction. Independent checking is especially welcome.

## Experiment 002

- **Pilot files** in `results/experiment_002/pilot/` are development runs that shaped the design. They are not test results.

- **Stopped at the time limit.** Preregistered scores for the trained report come from one seed. The second seed was scored after the limit and is labelled post-budget. Each control has one seed.
- **Seeds are not replications.** Both share the model, data and training examples. Intervals cover test lists only.
- **S2 is confounded.** A text change can be seen in the text, so a system that never sees the internal change can answer "text or processing". The input-only control beats the trained report.
- **Weak outside observer on "which part".** Its training loss stayed near chance. Beating it says little about what a better observer could do.
- **The report is trained.** It is a learned readout, not an ability the model had before training.
- **Effect size reveals "changed or not".** Untouched lists have exactly zero effect, so that control scores 100% on S1 by construction.
- **Empty rows.** In the untouched-lists reliability table every answer is right, so AUC is undefined (nan).
- **Exploratory only.** A strategy that combines the untouched twin with the text answers came close to the report on text-versus-processing (88.4 against 90.8 on all unseen changes pooled, report seed 0). It was not preregistered.
- **Small model, one data set, generated sentences.**
