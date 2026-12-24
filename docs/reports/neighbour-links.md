# Do links between accounts help the simpler models?

**No clear gain on RBIH.** Links do find some mules in tight groups, but not more mules overall.

Real links: `neighbours-real-20261224T110357Z-b32f3a6`. Shuffled links: `neighbours-shuffled-20261224T112803Z-5a9f1cc`.
Graph facts: `graph-checks-20261224T110327Z-38d2a2d`.

Scored on held-out training accounts at the last snapshot: 55,542 accounts, 757 mules (1.36%). Validation
was not used, so don't compare these with the validation report. Every model had eight settings, chosen on
the same held-out accounts, so all scores are slightly optimistic. Trees average three seeds. Brackets are
95% intervals. Average AUC is the mean of the AUCs inside and outside `part_0396`.

## Headline: all rows

| Model | Links | PR-AUC | Top 100 | Top 100, outside the file | In tight groups (of 24) | Elsewhere (of 733) |
|---|---|---|---|---|---|---|
| Rules | none | 0.025 (0.022-0.030) | 6 (3-12) | 6 | 0 | 6 |
| Rules | real | 0.028 (0.024-0.033) | 9 (5-16) | 7 | 2 | 7 |
| Rules | shuffled | 0.025 (0.023-0.030) | 6 (3-12) | 6 | 0 | 6 |
| Logistic regression | none | 0.148 (0.123-0.175) | 41 (32-51) | 37 | 0 | 41 |
| Logistic regression | real | 0.160 (0.134-0.189) | 44 (35-54) | 38 | 13 | 31 |
| Logistic regression | shuffled | 0.130 (0.110-0.154) | 36 (27-46) | 28 | 0 | 36 |
| Trees | none | 0.184 (0.157-0.217) | 46 (37-56) | 38 | 0 | 46 |
| Trees | real | 0.194 (0.168-0.225) | 46 (37-56) | 45 | 0 | 46 |
| Trees | shuffled | 0.185 (0.161-0.217) | 47 (38-57) | 38 | 0 | 47 |

| Gain over no links | Links | PR-AUC | Top 100 | Average AUC |
|---|---|---|---|---|
| Rules | real | +0.003 (+0.001 to +0.005) | +3 (-2 to +8) | +0.006 (-0.003 to +0.015) |
| Rules | shuffled | +0.000 (+0.000 to +0.000) | +0 (+0 to +0) | +0.000 (+0.000 to +0.000) |
| Logistic regression | real | +0.012 (-0.007 to +0.030) | +3 (-8 to +14) | +0.020 (+0.007 to +0.036) |
| Logistic regression | shuffled | -0.018 (-0.026 to -0.010) | -5 (-11 to +4) | +0.006 (-0.004 to +0.017) |
| Trees | real | +0.010 (-0.007 to +0.027) | +0 (-8 to +10) | +0.037 (+0.024 to +0.048) |
| Trees | shuffled | +0.000 (-0.012 to +0.013) | +1 (-9 to +9) | +0.015 (+0.003 to +0.026) |

- **Top 100:** no model clearly finds more mules with real links.
- **Tight groups:** logistic regression finds 13 of the 24 mules there with real links and none with shuffled
  links, so that signal is real. But it finds 10 fewer elsewhere, so the total hardly moves.
- **Trees:** the average AUC rises by 0.037 with real links, but by 0.015 with shuffled ones too. Part of that
  gain did not come from who deals with whom. We have not tested why.
- **The trees find none of the group mules in the top 100.** The groups only become visible in 2024, so there
  are very few examples to learn from.

## Is 38 to 45 outside the file clear?

No. It could be luck. From `outside-gain-20261224T133517Z-7491dde`: 50,592 accounts and 358 mules outside
`part_0396`, 2,000 paired resamples. Nothing was retuned because of it.

| Trees, outside the file | Top 100 | PR-AUC |
|---|---|---|
| Real links minus no links | +7 (-3 to +14) | -0.009 (-0.031 to +0.016) |
| Real links minus shuffled links | +7 (-1 to +15) | +0.010 (-0.014 to +0.036) |
| Real minus no links, ignoring the file's rows | +0 (-8 to +10) | +0.007 (-0.017 to +0.028) |

The gain is also one of many comparisons, and it vanishes when the file's rows are ignored.

## Ignoring part_0396's rows

The warning in the validation report applies here too.

| Model | Links | PR-AUC | Top 100 | Top 100, outside the file | In tight groups (of 24) | Elsewhere (of 733) |
|---|---|---|---|---|---|---|
| Rules | none | 0.030 (0.026-0.036) | 9 (5-16) | 5 | 0 | 9 |
| Rules | real | 0.037 (0.032-0.046) | 16 (10-24) | 8 | 3 | 13 |
| Rules | shuffled | 0.030 (0.026-0.035) | 9 (5-16) | 5 | 0 | 9 |
| Logistic regression | none | 0.194 (0.166-0.227) | 49 (39-59) | 41 | 1 | 48 |
| Logistic regression | real | 0.186 (0.158-0.217) | 50 (40-60) | 39 | 11 | 39 |
| Logistic regression | shuffled | 0.176 (0.150-0.205) | 47 (38-57) | 38 | 0 | 47 |
| Trees | none | 0.236 (0.204-0.271) | 51 (41-61) | 45 | 0 | 51 |
| Trees | real | 0.246 (0.215-0.281) | 53 (43-62) | 45 | 2 | 51 |
| Trees | shuffled | 0.221 (0.192-0.253) | 46 (37-56) | 43 | 0 | 46 |

| Gain over no links | Links | PR-AUC | Top 100 | Average AUC |
|---|---|---|---|---|
| Rules | real | +0.007 (+0.005 to +0.011) | +7 (+2 to +14) | +0.014 (+0.008 to +0.020) |
| Rules | shuffled | +0.000 (+0.000 to +0.000) | +0 (+0 to +0) | +0.000 (+0.000 to +0.000) |
| Logistic regression | real | -0.008 (-0.023 to +0.006) | +1 (-7 to +9) | +0.006 (-0.005 to +0.017) |
| Logistic regression | shuffled | -0.018 (-0.037 to -0.001) | -2 (-9 to +10) | +0.004 (-0.010 to +0.018) |
| Trees | real | +0.009 (-0.006 to +0.027) | +2 (-8 to +15) | +0.016 (+0.004 to +0.029) |
| Trees | shuffled | -0.016 (-0.028 to -0.002) | -5 (-14 to +7) | +0.015 (+0.003 to +0.027) |

With these rows ignored, the trees' AUC gain is the same for real and shuffled links.

## Do the neighbour inputs reveal the file?

Slightly. On their own they guess who is in `part_0396` with an AUC of 0.64 (real links) and 0.611
(shuffled), against 0.783 for the accounts' own inputs (`last-file-checks-20261224T102255Z-ee93fca`).

## Whose accounts are in the graph

See [decision 0005](../decisions/0005-graph.md). At the last snapshot: 54,583 training, 13,798 validation,
22,714 test and 60,736 unlabelled accounts. Only payments up to 31 December 2024 were read, and no labels.
