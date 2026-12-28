# Plan 002: odd text or altered processing?

**Status: proposal. Not preregistered, not run.** It becomes a preregistration when its settings are fixed on development data and committed, before the test split is generated.

## Hypothesis

**H.** A small language model can tell a change made inside it from a change made to its text.

**Rival (R).** It only notices that a sentence is odd, whatever the cause. Experiment 001 is consistent with R.

These differ on one measurable point: given that a sentence was disturbed, can the model say whether the text or its processing was changed?

## Step 1: no training

| Item | Choice |
|---|---|
| Models | Qwen2.5-1.5B-Instruct (primary), SmolLM2-1.7B-Instruct (replication in another family) |
| Conditions | Hidden change at an early, a middle and a late layer; visible change; untouched; sham |
| Visible changes | Shuffled words, a replaced word, misspellings. The strength is matched to each hidden change by the effect on a neutral question |
| Primary question | One sentence is unusual. Was its text changed, or was your processing of it changed? Two options, order and wording counterbalanced |
| Second question | Which sentence? Asked with report, pick-any and "which sentence reads oddly?" wordings |
| Test items | 400 lists per model |

Controls: input-only classifier (must be at chance for hidden changes); output observer trained on the same examples; linear and nonlinear state classifiers; text observers; an unrelated two-option question to measure option bias.

**Success, all required, in the primary model:**

1. Text-or-processing accuracy above 60% balanced, lower 95% limit above 50%.
2. Better than the output observer, lower limit above zero.
3. Holds for hidden changes at the middle layer, not only the early one.
4. "Which sentence was disturbed?" beats "which sentence reads oddly?" for hidden changes, lower limit above zero.

With 400 lists, a true accuracy of 57% would be told apart from 50% about 80% of the time.

**If it fails:** report R as the better account of untrained behaviour in these models. That closes the natural-ability question at this scale.

## Step 2: one small adapter, only if justified

The gap that could justify training is already visible: at the middle layer a linear classifier reached 72.2% and the report 15.9%. The question would be whether a trained report **transfers to a kind of change it never saw**. Published attempts mostly fail here.

| Item | Choice |
|---|---|
| Adapter | LoRA rank 8 on Qwen2.5-1.5B, base weights frozen, one configuration, three seeds |
| Training kinds | concept, shrink, plus visible changes labelled as text |
| Withheld kinds | noise and erase at withheld layers; one new kind fixed in advance |
| Rivals, same examples | Output observer; linear and nonlinear state classifiers; the same adapter trained with inputs only |

**Success, all required:** at least 10 points above the output observer on withheld kinds with the lower limit above zero; false alarms below 5% (upper limit) on untouched and visible-change lists; follows the state when it is overwritten with another trial's; loss of general ability under 2 points.

**Stop** after this one configuration if any of these fails. No second architecture, no larger model, no self-correction work.

## Computing budget

| Step | Work | Limit |
|---|---|---|
| Speed check | 50 lists, 50 training steps | 10 minutes |
| Step 1 | Two models, no training | 2 GPU-hours |
| Step 2 | Three seeds plus rivals | 6 GPU-hours |

These are caps, not estimates: a step that would exceed its cap after the speed check is cut down or dropped before it starts. For scale, experiment 001 took about 40 minutes for the test stage of the 1.5B model on two CPU cores. One 12 GB GPU, one job at a time.

## Decision needed

Step 1 needs approval. Step 2 needs a separate approval after step 1 is reported.
