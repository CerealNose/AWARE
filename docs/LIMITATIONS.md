# Known limitations

- **Two small models from one family.** Nothing here speaks to larger models or other families.
- **Artificial interventions.** They may not resemble anything that happens in normal use.
- **Matching is approximate.** Strengths come from a coarse grid and are matched on one measure, the change in the next word for one question. Some removal cells fall short of the target because removal cannot exceed 100%. Compare groups with the measured impact beside them.
- **Removal is not silence.** Shrinking or averaging a state at one layer still lets later layers add to it, and the result may stand out in its own way. A positive result for removal would weaken the salience explanation but would not prove introspection.
- **One main wording.** A second wording from earlier work is reported as secondary.
- **Answer-bias correction** uses 40 untouched lists. Uncorrected results are reported too.
- **Self-reported timestamps.** The preregistration is a git commit, not a third-party registry entry.
- **AI involvement.** The code, the runs and the write-up were produced by an AI model (Claude) under human direction. Independent checking is especially welcome.
