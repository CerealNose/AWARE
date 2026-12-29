# AWARE-Mind · Stage 1 final results

29 December 2026 · 40 main runs and 12 longer runs completed

All four principal configurations learned to collect energy and adapted when the rewarding berry changed. None met the fixed requirement of **80% meal-outcome prediction**. W0.1 came closest at **75.3%**. NoP made the most good choices after a change (**93.9%**) and predicted **73.7%** of meal outcomes correctly.

**Selection decision.** The fixed rule selected no configuration. Standard seed 1 is the specified fallback for demonstrations and interface checks. The results do not establish self-awareness.

## What the two scores measure

In a grid world, one berry gives energy and the other costs energy. Their roles reverse without warning. Adaptation measures good choices at meals 3–10 after that change. Prediction measures whether the agent can forecast meal outcomes on the same recorded experiences, balanced across good and bad outcomes. A high score on one task does not imply a high score on the other.

| Configuration | Main adaptation | Main prediction | Long adaptation | Long prediction |
|---|---:|---:|---:|---:|
| Standard | 73.8% | 74.6% | 90.9% | 78.7% |
| W0.1 | 87.6% | 75.3% | 93.3% | 77.1% |
| W0.03 | 90.4% | 73.1% | 95.5% | 75.6% |
| NoP | 93.9% | 73.7% | 97.7% | 77.2% |

Main means cover five seeds per configuration. Longer runs used 600 updates on seeds 1–3 and were a separate comparison. They cannot change the main selection decision. Percentages above are rounded once from the underlying means. [Download the means](data/final-means.csv) or [inspect rounded individual results](current.md). The training records contain 210 main and 144 longer-run checkpoints.

![Final performance across all eight main configurations](figures/current-main.svg)

## How the decision was made

The version 3 protocol required learning (H1), prediction (H2a), adaptation (H3), transfer (H5a) and a leakage check. Four other configurations served as comparisons. W controls how strongly prediction training shapes the shared network. For NoP the predictors still train, but their errors cannot change the shared representation.

| Test | Finding across the four principal configurations |
|---|---|
| H1 · Learning | All reached at least 80% of the energy gap from random behaviour to a hand-written policy. |
| H2a · Prediction | All improved on simple visual guesses. Meal prediction ranged from 73.1% to 75.3%, below 80% for every candidate. |
| H3 · Adaptation | All exceeded the no-memory comparison by at least 15 percentage points with intervals above zero. |
| H5a and H5b · Transfer | All met the criteria in the four required and three additional unseen worlds. |
| Leakage | All stayed within 45–55% good choices with meal feedback muted. |
| H7 · Retention | Only NoP cleared 80% after a 50-step gap without berries. Its estimate was 83%, with substantial uncertainty across seeds. |
| H8 · Forgetting | None retained 80% of first-world energy after learning mirrored movements. Standard retained 30%, W0.1 68%, W0.03 76% and NoP 51%. |

H5b, H7 and H8 were supplementary. The main prediction requirement alone prevented selection. NoP exceeded Standard on adaptation by 20.0 percentage points (reported interval 11.1–29.0 points, Holm-adjusted p = 0.031). Five seeds limit precision. This is a controlled comparison within one project, without independent replication.

![Results for the separate longer runs](figures/current-long.svg)

## Interface checks · 29 December snapshot

All 22 software tests passed. The fallback core produced the same 5,000 actions with the interface off, using keywords, broken, misleading or model-backed. This checks action independence in the tested sequence. It does not establish that the interface describes the agent accurately.

### Language interface benchmark

Each interface received the same 36 questions. Accuracy measures whether the interface identified the intended topic. It does not measure the factual accuracy of the reply.

| Interface | Correct | Accuracy | Rejected | Failed | Median time |
|---|---:|---:|---:|---:|---:|
| Keywords | 21/36 | 58.3% | 0 | 0 | 0.00 s |
| Qwen3-VL 2B Thinking | 21/36 | 58.3% | 20 | 16 | 33.11 s |
| LLaVA 7B | 13/36 | 36.1% | 2 | 0 | 20.33 s |

Qwen3-VL used keyword fallback for topic selection on all 36 questions. Its 21 correct matches therefore reflect the keyword baseline. LLaVA selected 13 topics correctly, eight fewer than keywords. Rejected wording and recorded failures are separate diagnostics. Median time covers the full interface response.

[Benchmark CSV](data/language-benchmark.csv) · [Application screenshots](https://cerealnose.github.io/AWARE/#gallery)

## Proposed next steps

**Stage 1b · Protocol published, training pending.** Can equal weighting of harmful and good meals improve prediction? Longer Standard runs reached 79.4%, 77.2% and 79.6%. The target remains 80%. A [rule-informed observer](https://github.com/CerealNose/AWARE/blob/ecc383656229a782cbe7781ad64516ae2c2dc0a3/results/mind_stage1/prediction_ceiling.txt) reached 87.3% on the earlier test.

[Read the fixed protocol](https://github.com/CerealNose/AWARE/blob/ecc383656229a782cbe7781ad64516ae2c2dc0a3/docs/mind/STAGE1B.md) · [View the configuration](https://github.com/CerealNose/AWARE/blob/ecc383656229a782cbe7781ad64516ae2c2dc0a3/configs/mind_stage1b.json) · [Stage 1b on the website](https://cerealnose.github.io/AWARE/#stage1b)

The following proposals are separate from the Stage 1b decision rule.

1. Investigate why Qwen fell back to keywords and where LLaVA misclassified questions. Repeat the benchmark on fresh prompts before selecting an interface. Keep the Standard seed 1 fallback labelled unvalidated.
2. Break down prediction errors by berry, time since the switch and evidence available before each meal. Compare against simple memory-based predictors on fresh worlds.
3. Test how well a core retains its first skill after learning another. Compare a memory-preservation method with the unchanged baseline under equal training budgets.
4. Freeze the next protocol before collecting new test results. Keep the Stage 1 thresholds and results intact. Direct tests of self-modelling remain a separate research question.

[Explore the data](https://cerealnose.github.io/AWARE/#data) · [Roadmap](../ROADMAP.md) · [Earlier snapshot](2026-12-28.md)
