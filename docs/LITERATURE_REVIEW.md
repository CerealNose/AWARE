# Can a language model know its own internal state?

Literature review for Project AWARE, 28 December 2026.

The evidence supports a narrow claim. Language models can be made to report that something disturbed their processing, and sometimes where. It does not yet show that they know what the disturbance was, that the report uses access an outside observer lacks, or that the ability helps them reason. Models of the size AWARE can run (0.36 to 1.5 billion parameters) show no reliable untrained ability on the usual test. Fine-tuning produces large detection scores in bigger models, but no study read here compares such a trained reporter with both a text-only observer and an activation probe trained on the same examples. A narrower question is open now, without any training: whether a model can find a disturbance that removes signal instead of adding it. AWARE starts there.

## What has been shown

### Large models sometimes notice

The most cited result is modest. [Lindsey 2026](https://doi.org/10.48550/arXiv.2601.01828) added the activation pattern of a concept to Claude models and asked whether they noticed an injected thought. Claude Opus 4.1 succeeded on about 20% of trials at its best layer and strength, and the production models raised no false alarms in 100 control trials. Performance depended heavily on layer, strength and post-training; base models had high false-alarm rates and no net ability. The paper sets four requirements for introspection: the report is accurate, depends causally on the state, is not read from the model's own output, and draws on an internal representation of the state. It offers only indirect evidence for the last and makes no claim about consciousness.

Open models give similar partial results. In Gemma3-27B, [Macar 2026](https://doi.org/10.48550/arXiv.2603.21396) traced detection to a distributed circuit in which some features normally suppress a default "no". The base model said yes about as often without an injection (42.3%) as with one (about 40%), and preference training is what produced the low false-alarm rate. A single trained bias vector raised detection by about 75 points on held-out concepts, which suggests that ordinary prompting under-elicits the ability in a model of that size.

### Small models mostly do not

At AWARE's scale the untrained starting point is close to nothing. An independent [replication on Qwen2.5](https://github.com/feliciachen01/Introspection) (0.5B to 7B; a code repository, not a paper) found at most three successes in 7,000 injected trials. The 0.5B model said yes to 29% of undisturbed prompts and 21% of disturbed ones, which is bias and not detection. In [Hahami 2026](https://doi.org/10.48550/arXiv.2607.14111), Llama-3.2-1B was at chance before training, the 3B model reached about 65% and the 8B model about 88% at best on a two-way comparison.

### Models can often point to the place

Asking *where* gives much stronger results than asking *whether*. [Hahami 2025](https://doi.org/10.48550/arXiv.2512.12411) added a vector to one of ten sentences and found that Llama-3.1-8B named the right one up to 88% of the time, for early layers only; later layers fell to chance. The authors trace this to attention heads just after the injection. [Rubin 2026](https://doi.org/10.48550/arXiv.2611.15267) compared the model's answer with a linear probe in OLMo 3. Early in pretraining the probe reached 98.3% while the model's own answer was at chance; after pretraining they reached 99.1% and 89.6%. Injected later, at layer 6, the model fell to 37.7% and the probe to 83.1%.

An [independent preregistered control study](https://github.com/varchasayya-alt/introspection-localization-controls) (a code repository, not a paper) replicated the result in Llama and Tülu models up to 8B. Random vectors worked as well as concepts. A reader without internal access did poorly when the text was copied intact. The effect also leaked into unrelated questions: "which is longest?" was drawn to the disturbed sentence on 41% of trials, against 82.5% for the injection question.

### Training helps a lot

Fine-tuning changes the picture for detection. [Fonseca Rivera 2025](https://doi.org/10.48550/arXiv.2511.21399) trained seven models of 7B to 70B with low-rank adapters. The best reached 95.5% detection and 71.2% concept identification on held-out concepts with no false alarms, although two of the smaller models stopped at 43% and 50%. Hahami's 1B model rose from 9.6% to 60.6% at finding the disturbed sentence.

These gains carry three warnings. Detection transferred only to vectors that resembled the training vectors: other extraction methods scored about 0 to 9%, and random directions 0%. General ability fell in both studies. And detecting the steering did not help Fonseca Rivera's models resist it; they were steered more easily than before.

A caution on novelty: Ferrara also trained a reporter (Qwen2.5-7B), which caught every held-out change of the kind and layer it was trained on and no shams, but missed most other kinds and layers. Training a reporter is therefore not new, and poor transfer is the known failure.

## Why the claims are disputed

### Saying yes is not noticing

A yes/no question can be answered correctly for the wrong reason. Injected vectors push models toward yes on any question. Across 40 settings, Hahami found that the push on "do you detect an injected thought?" and on factual questions whose answer is no correlated at r = 0.999, leaving no usable signal (−0.006 ± 0.033). [Miller's analysis](https://zjmiller.github.io/detection/) of four open models (a web article, not a paper) reaches a related conclusion: strong injections pull the yes/no balance of every question toward a concept-specific midpoint.

### Noticing is not knowing the cause

Models seem to register disturbance more than content. [Ferrara 2026](https://doi.org/10.48550/arXiv.2608.20569) compared concept injections with random vectors matched for their effect on the model's output, a control that most earlier work lacks. Llama-8B could find the disturbed sentence 96% of the time against 10% by chance, but the matched random vectors were found as well or better in most settings, and simple detection was near chance (area under the curve, AUC, 0.48 to 0.55). [Lederman 2026](https://doi.org/10.48550/arXiv.2603.05414) found that large models detect some injections but mostly guess the concept: about three quarters of wrong guesses were "apple". The authors withdrew an earlier reading that favoured direct access after finding that prompt length had confounded it.

[Singh 2026](https://doi.org/10.48550/arXiv.2605.26242) makes the general argument. Reports that look introspective can come from detecting an anomaly or reading the prompt, and classifiers that see only the input matched the models' self-reports in one well-known design, the neurofeedback method of [Ji-An 2025](https://doi.org/10.48550/arXiv.2505.13763) (not read in full). When Singh's team asked models to tell an altered activation from an altered prompt, most failed.

### A report can bypass the state

A correct report may track something that travels with the internal state and not the state itself. [Tang 2026](https://doi.org/10.48550/arXiv.2610.38911) tested this by overwriting the state and checking whether the report followed. Ordinary fine-tuning gave good agreement on natural values but near-chance agreement after overwriting, for late-layer signals at early positions. Training on overwritten values largely repaired this. The repair did not extend to layers or neurons absent from training, and probes on the original model failed the overwriting test too. Of the studies read here, this is the strongest test of whether a report is causally grounded, and it was run on models of AWARE's size (Llama-3.2-1B and Gemma-2-2B).

## Is access really privileged?

Results on whether a model knows itself better than others can know it are split. [Binder 2024](https://doi.org/10.48550/arXiv.2410.13787) found that models trained to predict their own behaviour beat other models trained on the same data: 48.5% against 31.8% for Llama-70B. The advantage was almost absent in GPT-3.5 and disappeared on long outputs. [Song 2025](https://doi.org/10.48550/arXiv.2503.07513) tested 21 open models without fine-tuning and found no self-advantage in judging language once similarity between models was controlled.

[Ashuach 2026](https://doi.org/10.48550/arXiv.2604.12373) explains part of the split. Probes on a model's own states and probes on a different model's states predicted its errors about equally well, because models tend to fail on the same questions. On questions where the two models disagreed, own-state probes gained about 5% on factual recall and nothing consistent on mathematics. Any claim that AWARE predicts its own failures therefore needs a second model as the observer and a separate score on such disagreements.

## Monitoring and self-correction

Detecting odd internal states from outside is an established field. [Johnston 2025](https://doi.org/10.48550/arXiv.2504.08812) (not read in full) finds that anomaly detectors on activations can work well but vary greatly between models and tasks. Such detectors and simple probes ([Alain 2016](https://doi.org/10.48550/arXiv.1610.01644), not read in full) are the baselines a self-report has to be judged against. Output confidence is another: [Guo 2017](https://doi.org/10.48550/arXiv.1706.04599) (not read in full) showed that modern networks are often overconfident and that a one-parameter correction helps.

Internal states do carry information about errors. [Orgad 2024](https://doi.org/10.48550/arXiv.2410.02707) (not read in full) reports that probes can detect errors that the output does not reveal, and [Kadavath 2022](https://doi.org/10.48550/arXiv.2207.05221) (not read in full) that larger models can estimate whether they know an answer.

Acting on that information is the weak link. [Huang 2023](https://doi.org/10.48550/arXiv.2310.01798) (not read in full) found that models struggle to correct their own reasoning without outside feedback and sometimes get worse. The survey by [Kamoi 2024](https://doi.org/10.48550/arXiv.2406.01297) (not read in full) found no convincing success from prompting alone in general tasks, and better prospects with reliable feedback or large-scale training. Under activation steering, [McKenzie 2026](https://doi.org/10.48550/arXiv.2602.06941) saw Llama-70B restart and recover in 3.8% of responses and smaller models in under 1%. An unsteered model given the same off-topic text corrected itself more often, so much of the effect comes from the model rereading its own output.

Training a network to predict its own states has a side effect worth measuring. [Premakumar 2024](https://doi.org/10.48550/arXiv.2407.10188) (not read in full) reports that it makes small networks simpler, so part of a self-model's success may come from the network becoming easier to predict.

## What this says about consciousness

Nothing in AWARE can settle a question about experience. [Butlin 2023](https://doi.org/10.48550/arXiv.2308.08708) (not read in full) surveys recurrent processing, global workspace and higher-order theories, among others, and derives properties to look for in AI systems. The authors judged no system of the time a strong candidate. Three design ideas do carry over as engineering hypotheses: a recurrent reader, a shared limited-capacity channel, and a representation of the model's own state. [Comsa 2025](https://doi.org/10.48550/arXiv.2506.05068) (not read in full) offers a definition that needs no claim about experience: a report is introspective when it accurately describes an internal state through a causal link to that state. AWARE adopts it.

## The question AWARE takes first

Every localisation study found here adds a vector to the chosen sentence. That leaves two readings. The model may notice that its processing changed. Or the addition may simply make the sentence louder, so that any question asking for a sentence drifts towards it.

Removing signal separates them. A model that notices change should still find a sentence whose state was shrunk or replaced by an average one. A model drawn to loud signals should not. **Can a language model locate a disturbance that removes signal, better than it "locates" it when asked to pick any sentence?** We found no study that asks this. Ferrara used scaling only in yes/no detection.

Questions left for later, and only if the first result justifies them:

1. Does a trained reporter carry over to kinds of change it never saw? Published attempts mostly fail here.
2. Does it beat a probe-based trigger, or a simple uncertainty trigger, at improving answers for equal compute?
3. Does the report follow the state when the state is overwritten?

## Coverage

The papers read in full came as automatic summaries of their full text, not the text itself, so check an exact number against the paper before reusing it. DOIs were resolved, but retraction status was not available for these preprints. Preprints from the last few weeks may be missing, and forward citations were followed only through web search.
