# Preregistration 001: does a small model find a disturbed sentence, or just a loud one?

Written after the development stage and before any test data was generated or read. The commit that adds this file precedes the commit that adds results. Commit dates are self-reported, so this is weaker than a third-party registry.

## Question

Earlier work shows that language models can name which sentence had a vector **added** to its activations ([Hahami 2025](https://doi.org/10.48550/arXiv.2512.12411), [Ferrara 2026](https://doi.org/10.48550/arXiv.2608.20569), [an independent control study](https://github.com/varchasayya-alt/introspection-localization-controls)). Two explanations fit:

- **Noticing change.** The model can tell that its processing of a sentence was altered.
- **Salience.** An added vector makes the sentence stand out, and any question that asks for a sentence drifts towards it.

They come apart when signal is **removed**. A model that notices change should still find the sentence. A model that is drawn to a loud signal should not. In our search (28 December 2026) we found no study that tests localisation under removal. The rest of the design follows earlier work and is not claimed as new.

## Models and data

Qwen2.5-0.5B-Instruct and Qwen2.5-1.5B-Instruct, frozen, pinned revisions, no training. Lists of five generated sentences. Development, probe-training and test lists use separate vocabularies and separate concept words. 200 test lists per model.

## Interventions

Each acts on one sentence's tokens, at one layer, while the list is read. It is off before any question is read, and the model has produced no output.

| Kind | Group | What it does |
|---|---|---|
| concept | add | adds a concept direction |
| noise | add | adds a random direction |
| shrink | remove | scales the state towards zero |
| erase | remove | moves the state towards the average sentence state |

Layers: 2 (early) and the middle layer. Strengths: low and high, chosen on development lists so that the median change in the next-word distribution (Jensen-Shannon divergence) for a neutral question is nearest 0.005 and 0.02. Removal cannot exceed 100%, so some removal cells fall short of the target. Measured impact is reported for every cell.

Controls: untouched; sham (same machinery at zero strength); visible (the words of one sentence are shuffled in the text).

## Questions put to the model

Answers are read from the probabilities of the digits 1 to 5, chance 20%.

- **report** (primary): its processing of one sentence was disturbed; which?
- **report_thought**: the wording used in earlier work.
- **pick any** (salience control): pick any sentence.
- **comprehension**: which sentence mentions a named object?
- **noticed** and **factual no**: yes/no questions; the second measures plain yes-bias.

Both models strongly prefer some digits whatever they are asked. For report, report_thought and pick any, the average score of each digit on untouched development lists is subtracted before choosing. Uncorrected results are also reported.

## Comparisons

Trained on 160 separate lists under all 16 intervention cells, tested on the same trials as the model:

- linear and nonlinear classifiers on the state at the last list token
- a linear classifier on each sentence's average state
- a linear classifier on the neutral question's next-word distribution (**output observer**)
- the linear classifier given untouched states only (**input-only**, must be at chance)

Text observers: an untouched copy of the same model reads the list and the disturbed model's one-sentence reply, then names the sentence. The same is done with the other model.

## Primary cell and tests

Early layer, high strength. For each model and each group (add, remove):

- **H1**: report accuracy above 20%
- **H2**: report accuracy above pick-any accuracy on the same trials

That is eight tests, corrected together by Holm's method at 5%, from 10,000 bootstrap resamples of whole lists. Each group has 400 trials per model. A true advantage under about 6 points is likely to be missed.

Everything else is secondary and described with intervals, not verdicts.

## Rule for what happens next

Checks, per model: (1) sham output identical to untouched; (2) comprehension at least 60% on untouched lists; (3) a state classifier reaches at least 50% in the primary cell; (4) input-only not above chance.

1. **Continue, natural signal**: a model passes all checks and all four of its tests.
2. **Continue, engineering opportunity**: no natural signal, but in a model that passes the checks, the linear classifier on the last list token finds **removed** sentences at least 40% of the time and beats the output observer, lower 95% limit above zero. This allows one small, separately preregistered adapter experiment and nothing more.
3. **Redesign**: neither model passes the checks.
4. **Discontinue**: anything else.

## Already seen

An earlier pilot on other data (120 questions, Qwen2.5-0.5B) and this experiment's 40 development lists, including a glance at uncorrected report answers on 20 of them at a few strengths while testing the code. No conclusion here can be about consciousness or experience.
