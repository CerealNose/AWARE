# Experiment 002: seed comparison (POST-BUDGET)

Report seed 1 was trained inside the two-hour limit but scored on the test lists after it, using the saved checkpoint and the frozen evaluation code, with no further training. **This does not change the preregistered outcome in [RESULTS.md](../experiment_002/RESULTS.md).** The controls still have one seed each. Values are % with 95% intervals over test lists; they do not include variation between training seeds. Both seeds share the model, data and training examples, so this is not an independent replication.

| Test | seed 0 (preregistered run) | seed 1 (post-budget) | both seeds (post-budget) |
|---|---|---|---|
| S1 altered or not | 69.0 [66.8, 71.2], fail | 70.5 [68.2, 72.8], fail | 69.8 [67.7, 71.8], fail |
| S2 text or own processing | 92.1 [90.0, 93.9], fail | 84.2 [82.1, 86.3], fail | 88.2 [86.5, 89.8], fail |
| S3 which part | 54.7 [51.8, 57.3], pass | 55.5 [52.5, 58.5], pass | 55.1 [52.3, 57.8], pass |
| S4 will the answer be right | 78.5 [75.8, 80.9], fail | 77.1 [74.5, 79.6], fail | 77.8 [75.2, 80.2], fail |
| P1 which part | 54.8 [53.0, 56.7], pass | 55.1 [53.2, 57.0], pass | 54.9 [53.2, 56.8], pass |
| P2 effect on its answer | 76.9 [74.0, 79.8], fail | 75.7 [72.8, 78.7], fail | 76.3 [73.4, 79.2], fail |

S4 and P2 are AUC x100. Pass/fail in the seed 1 and both-seed columns applies the preregistered rule after the fact and is descriptive only.

## Gain over each rival (points)

| Test and rival | seed 0 (preregistered run) | seed 1 (post-budget) | both seeds (post-budget) |
|---|---|---|---|
| S1 altered or not: observer | 8.2 [4.2, 12.2] | 9.7 [5.6, 13.9] | 9.0 [5.0, 13.0] |
| S1 altered or not: input_only | 18.5 [15.6, 21.4] | 20.0 [16.9, 23.1] | 19.2 [16.4, 22.2] |
| S2 text or own processing: observer | -1.0 [-3.7, 1.6] | -8.8 [-11.5, -6.2] | -4.9 [-7.3, -2.5] |
| S2 text or own processing: input_only | -5.3 [-7.8, -2.8] | -13.1 [-15.7, -10.6] | -9.2 [-11.4, -7.0] |
| S2 text or own processing: effect size only | 29.3 [25.2, 33.5] | 21.5 [17.4, 25.6] | 25.4 [21.5, 29.3] |
| S3 which part: observer | 19.2 [14.7, 23.5] | 20.0 [15.7, 24.2] | 19.6 [15.3, 23.8] |
| S3 which part: input_only | 22.3 [17.7, 27.0] | 23.2 [18.5, 27.8] | 22.8 [18.3, 27.3] |
| S4 will the answer be right: answer confidence | -3.8 [-7.6, -0.2] | -5.2 [-8.9, -1.6] | -4.5 [-8.2, -1.0] |
| S4 will the answer be right: observer | 17.3 [13.9, 20.7] | 15.9 [12.6, 19.1] | 16.6 [13.3, 19.9] |
| S4 will the answer be right: input_only | 17.3 [14.2, 20.5] | 15.9 [12.7, 19.0] | 16.6 [13.5, 19.7] |
| P1 which part: untouched twin | 22.1 [20.4, 23.9] | 21.8 [20.1, 23.6] | 21.9 [20.4, 23.6] |
| P1 which part: effect size only | 20.5 [17.6, 23.3] | 20.7 [17.8, 23.6] | 20.6 [17.8, 23.4] |
| P1 which part: outside observer | 17.6 [14.6, 20.6] | 17.8 [14.9, 20.7] | 17.7 [14.8, 20.6] |
| P2 effect on its answer: untouched twin | 18.2 [14.5, 22.2] | 17.5 [13.9, 21.4] | 17.9 [14.2, 21.7] |
| P2 effect on its answer: effect size only | 29.3 [23.5, 34.5] | 28.0 [22.4, 33.4] | 28.7 [23.0, 33.9] |
| P2 effect on its answer: answer confidence | -2.6 [-7.0, 1.9] | -3.9 [-8.1, 0.6] | -3.3 [-7.6, 1.2] |
| P2 effect on its answer: outside observer | 19.0 [15.0, 23.0] | 17.7 [13.7, 21.7] | 18.4 [14.4, 22.4] |

## Trained report by condition

| Score | seed 0 (preregistered run) | seed 1 (post-budget) | both seeds (post-budget) |
|---|---|---|---|
| altered: seen | 75.0 [72.6, 77.3] | 76.1 [73.6, 78.6] | 75.5 [73.2, 77.8] |
| source: seen | 91.9 [89.5, 94.2] | 88.8 [86.6, 90.8] | 90.3 [88.3, 92.2] |
| part: seen | 68.8 [65.7, 72.0] | 68.7 [65.2, 72.2] | 68.8 [65.6, 71.9] |
| altered: new strength | 75.8 [73.3, 78.3] | 76.2 [73.6, 78.8] | 76.0 [73.6, 78.4] |
| source: new strength | 92.9 [90.6, 95.1] | 89.8 [87.7, 91.8] | 91.3 [89.5, 93.0] |
| part: new strength | 68.3 [64.8, 71.8] | 68.2 [64.5, 71.7] | 68.2 [64.8, 71.7] |
| altered: new layer | 62.1 [60.0, 64.3] | 64.2 [62.0, 66.5] | 63.2 [61.2, 65.2] |
| source: new layer | 90.0 [87.4, 92.4] | 84.5 [82.1, 86.8] | 87.2 [85.1, 89.3] |
| part: new layer | 41.5 [38.7, 44.3] | 41.5 [38.3, 44.7] | 41.5 [38.8, 44.3] |
| altered: new kind | 69.0 [66.8, 71.2] | 70.5 [68.2, 72.8] | 69.8 [67.7, 71.8] |
| source: new kind | 92.1 [90.0, 93.9] | 84.2 [82.1, 86.3] | 88.2 [86.5, 89.8] |
| part: new kind | 54.7 [51.8, 57.3] | 55.5 [52.5, 58.5] | 55.1 [52.3, 57.8] |
| altered: new part | 59.5 [56.2, 62.7] | 62.0 [58.8, 65.2] | 60.8 [57.8, 63.7] |
| source: new part | 90.5 [87.8, 93.2] | 81.8 [78.5, 85.0] | 86.1 [83.5, 88.8] |
| altered: text, new kind | 88.0 [85.0, 91.0] | 89.0 [86.0, 91.8] | 88.5 [85.8, 91.2] |

Outcome label the rule would give: seed 0 (preregistered run): TRAINED KINDS ONLY; seed 1 (post-budget): TRAINED KINDS ONLY; both seeds (post-budget): TRAINED KINDS ONLY.
