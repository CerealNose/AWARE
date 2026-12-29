# Stage 3b · Do facts learned in some places help in places never visited?

**Protocol, published before formal scoring · 29 December 2026.** No scored Stage 3b results are reported here. Every figure below comes from one network on practice regions, which are never scored.

## Question

[Stage 3a](RESULTS_3.md) showed that stored meals help when a frozen agent returns to the same named place. It said nothing about new places. Here the good berry depends on something a place shows: can meals from some places help an agent choose at places it has never visited?

## Design

- **Networks.** The five version-B networks from Stage 1b, seeds 11 to 15, frozen and checked to be unchanged after training.
- **Regions and places.** Each place has three yes-or-no traits. In each region one trait, drawn at random, decides which berry is good; the other two mean nothing. The good berry does not change during a visit. The agent cannot see the traits or regions.
- **Claims.** Every meal is stored with its region, place and traits. For each region, trait and value, the program counts how often each berry fed and how often it harmed. A meal counts half as much for every 2 visits made to its region since. The counting and the halving are ordinary code, not learned (`aware_mind/semantic.py`).
- **Reader.** A small separate network is shown the counts for a new place's own traits and returns the agent's starting state. It reads each trait with the same weights and learns how far to trust each. With no claims it returns the blank state exactly.
- **Training, one reader per network.** 300 updates. Each draws 16 new regions, fills a store with visits from the blank state, then visits 256 places the store has not seen, starting from the reader's state. The rule never changes during training. Losses are those of Stage 1b version B. Only the reader's weights change.
- **Scoring.** For each seed, 64 regions (from 1310000 + 10 × seed), each with 16 visited places, stored once, and 16 new places. New places show each of the 8 trait combinations twice, so a choice made on the wrong trait is right exactly half the time. No code has drawn these regions before.
- **Changed rule.** In the same regions the rule is reversed and up to 16 further places are visited. The same new places are then scored after 4, 8 and 16 of those visits.

## Engineered forgetting is not learned forgetting

The two-visit half-life is a fixed setting, chosen by hand. If scores recover after a reversal, it is because the store drops old meals, not because the reader or the network noticed a change and learned to forget. T5 therefore tests this setting together with the reader's use of the store. It does not test H8 (learned forgetting), which stays untested. Adaptive forgetting, where a system learns for itself how fast to discount old evidence, is a separate future experiment with its own pass rules.

## Measures

- **First meal right:** of the lives that ate, the share whose first meal was the good kind.
- **Early energy:** energy gained in the first 50 steps. **Whole-life energy:** all 200 steps.

## Pass rules

All six must hold. Means are over the five seeds; T4's interval is a 95% t interval. These rules are the ones in the plan approved before the first practice run, and none has been changed.

| Rule | Pass condition |
|---|---|
| T1 | First meal right at new places, true claims: mean at least 80% |
| T2 | The same with empty claims: mean from 45% to 55% |
| T3 | The same with trait-shuffled claims (each place's meals filed under another place's traits): mean from 45% to 55% |
| T4 | Early energy, true minus empty claims, paired by seed: lower limit above zero |
| T5 | First meal right 16 visits after the rule is reversed: mean no more than 5 points below T1's mean |
| T6 | Identical after restart: saved claims and readers reloaded in a new process give every figure again, within 0.000001 |

## One scored round

Once scoring begins, nothing is changed: no code, setting, reader or pass rule. Every seed, control and rule is reported, failures included. Any miss is a recorded fail. If the run is interrupted for a technical reason it is repeated unchanged, and that is reported.

## The counting baseline

A plain rule with no agent and no training reads the same claims at the same new places: it trusts the trait whose two values disagree most about the two berries. Where the counts do not say, a place counts as half right. **Its figure is reported beside every scored figure, whether the reader passes or fails.** It has no pass mark.

## Also reported without a pass mark

Scores straight after the reversal, and after 4 and 8 visits; each of those, and after 16, also with old meals never halved; which trait the reader trusted most; whole-life energy; and the visits to the visited places.

## Practice: three runs, two of which failed the rule-change mark

All three used the network with seed 11 on the same practice regions (from 985000).

| | Run 1 | Run 2 | Run 3 (this protocol) |
|---|---|---|---|
| Old meals count half after | 8 visits | 8 visits | 2 visits |
| Rule reversals during training | no | yes | no |
| New places, true claims | 81.3% | 80.5% | 82.1% |
| New places, empty claims | 49.1% | 49.1% | 49.1% |
| New places, shuffled claims | 47.5% | 48.8% | 46.0% |
| Straight after the reversal | 18.7% | 19.5% | 17.9% |
| 4 visits after | 52.3% | 51.7% | 53.6% |
| 8 visits after | 52.5% | 51.3% | 70.3% |
| **16 visits after (T5)** | **52.5%, fail** | **50.2%, fail** | **84.5%, met** |
| 16 visits after, old meals never halved | 52.4% | 51.3% | 52.4% |
| Early energy, true / empty | 10.46 / 10.38 | 10.52 / 10.38 | 10.44 / 10.38 |
| Counting baseline, true claims | 100% | 100% | 100% |
| Counting baseline, 4 / 8 / 16 visits after | 32.8% / 52.3% / 99.2% | 32.8% / 52.3% / 99.2% | 57.8% / 96.9% / 100% |

**Run 1.** After a reversal the reader stayed near chance even 16 visits later, although the counting baseline read the same claims almost perfectly.

**Run 2** tested one explanation: the reader had never seen a rule change while training. In about half of the training regions the rule was then reversed partway through filling the store. It did not help, so the explanation was wrong or incomplete, and the change has been removed.

**What the claims showed next.** A visit holds far more good meals than harmful ones (46.3 against 6.6 on average). Score each berry as (fed − harmed) / (fed + harmed + 1). A meaningless trait then scores both berries as good. With an 8-visit half-life, 16 visits after a reversal the deciding trait scored the new good berry +0.92 and the new bad one +0.26, both still looking good. With a 2-visit half-life the scores were +0.98 and −0.84, close to those with no reversal (+0.98 and −0.90).

**Run 3** therefore changed only the half-life. Half-lives of 8, 4 and 2 visits were compared by looking at the counts on practice regions, and 2 was chosen. This is a setting tuned on practice data, so its practice score is likely to be kinder than a score on new regions.

**Risks seen in practice.** T1 was met by about 2 points and T3 by 1 point on one network. The early-energy gain behind T4 was small in all three runs.

## Code used

The first twelve characters of each file's SHA-256, with line endings read as LF. The scored run prints the same values. The code is to be published with the results.

| File | Digest |
|---|---|
| `configs/mind_stage3b.json` | `dfd7a43c58ac` |
| `aware_mind/world.py` | `e4035e2e343e` |
| `aware_mind/core.py` | `8281ce8f59e7` |
| `aware_mind/learn.py` | `71eeea3078da` |
| `aware_mind/semantic.py` | `4f200e84d2af` |
| `aware_mind/stage3.py` | `90a8443823df` |
| `aware_mind/stage3b.py` | `971ad1be0b98` |

Run 1 used `configs/mind_stage3b.json` `f458bad82d86` with the same `aware_mind/stage3b.py` as above. Run 2 used `configs/mind_stage3b.json` `6b992ef196fa` and `aware_mind/stage3b.py` `a2befe7f044a`. The records of runs 1 and 2 are kept.

## What this cannot show

The program, not the network, does the counting, and it is told each place's region and traits. The reader reads every trait the same way and weighs them against each other, which builds in that one trait may matter more than the rest. Nothing here is a concept the network formed for itself, recognition of places, learned forgetting, protection of the weights from forgetting, or anything about awareness.

Related work: [Kim et al. 2023](https://doi.org/10.1609/aaai.v37i1.25075) keep semantic memory as facts with strength counts, apart from episodic memory, and train an agent to decide what to store; here storage is fixed and only the reading is learned. [Wang et al. 2021](https://doi.org/10.48550/arXiv.2102.02926) found agents far short of an ideal observer when they had to infer hidden rules in their Alchemy benchmark. In people, [Niv et al. 2015](https://doi.org/10.1523/JNEUROSCI.2978-14.2015) and [Wilson and Niv 2012](https://doi.org/10.3389/fnhum.2011.00189) studied how one relevant feature among several is picked out from rewards. The first two were read as excerpts, not in full.
