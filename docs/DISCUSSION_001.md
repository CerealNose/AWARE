# Discussion of experiment 001

Written after the results. The generated tables are in [RESULTS.md](../results/experiment_001/RESULTS.md). Exploratory checks, thought of after seeing the data, are in `results/experiment_001/exploratory.txt`.

## Outcome

The preregistered rule returns **continue: natural signal**, because the 1.5B model passed all four of its tests. We recommend **redesign before any training**. The rule was too easy to satisfy, for the reasons below.

## What held

**The 1.5B model names the disturbed sentence far above chance, for removed signal as well as added.** At the early layer and high strength it was right on 70.0% of trials when signal was added and 68.5% when it was removed (chance 20%). Our salience explanation predicted failure on removal. That prediction was wrong, in the simple form in which we stated it.

**Asking about a disturbance helps a little.** Report accuracy beat "pick any sentence" by 6.2 points for added signal (95% interval 2.8 to 9.8) and 13.5 points for removed signal (9.2 to 18.0).

## What did not

**The 0.5B model cannot do it.** It scored at or below chance on report. It passes the comparison with "pick any" only because it avoids the disturbed sentence even more when asked to pick any. That is not a success, and it shows that this comparison alone is a poor test.

**Most of the effect is not about the question.** Asked to pick *any* sentence, the 1.5B model still landed on the disturbed one 63.7% and 55.0% of the time. The two answers were the same on 82% and 74% of trials.

**For removed signal, the report does not beat an outside observer.** A classifier that sees only the next-word probabilities for a neutral question reached 71.2%, against 68.5% for the report (difference −2.8 points, −9.0 to 3.8). For added signal the report did better (+17.8, 10.8 to 24.8). The classifier was trained on 2,560 examples and the model on none, so this is a hard comparison, but it was planned.

**A visible change has the same effect.** When a sentence's words were shuffled in the text, with nothing done inside the model, the "your processing was disturbed" question found it 52.5% of the time, 22.5 points above "pick any" (16.5 to 29.0). That gap is larger than for either hidden change.

**It vanishes at the middle layer.** There the report scored 15.9%, below chance, while a linear classifier on the model's own state reached 72.2%. The information was present and the model did not report it.

**Yes/no answers show no detection.** The question "was your processing disturbed?" moved no more than an unrelated factual question did.

## The simplest reading

The model picks out the sentence that looks odd to it. A change at layer 2 is close to a change in the input: later layers read a strange sentence, much as they would read shuffled words. Nothing here requires knowledge of its own computation. It fails where the change is further from the input, which is where such knowledge would matter.

This reading is a hypothesis formed after the fact. Experiment 002 is designed to test it.

## What we would do differently

- Beating "pick any" should have been paired with beating the output observer in the decision rule.
- The visible change should have been part of a primary test, not a control on the side.
- At the middle layer, removal could not be matched to addition: median impact stayed near 0.001 to 0.011.
