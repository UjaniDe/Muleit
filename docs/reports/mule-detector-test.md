# Final test: mule detectors on RBIH

**The test did not show that the trees are better than logistic regression.** We don't call them equal.
We recommend logistic regression as the simpler choice. The trees' lead on validation is not confirmed.

Run: `final-test-20261224T141204Z-654c9b1`, following the [approved plan](../final-test-plan.md). The test set was opened once, on 24
December 2026, and the opening is logged in `locked/detection-test-log.jsonl`. Nothing was retuned afterwards.

The data is described as synthetic, and this is not evidence of performance at a bank.

The test set has 23,465 accounts and 153 mules (0.65%). Outside `part_0396` there are 21,403 and 56 (0.26%).
Accounts are judged at 30 June 2025 using payments up to 23 June. Scoring is strict: a mule flagged
after 31 December 2025 counts as a false alarm. Brackets are 95% intervals.

## The deciding number

PR-AUC, trees minus logistic regression, all rows, all accounts: **-0.035 (-0.082 to +0.012)**.

The interval includes zero, so the plan's middle outcome applies.

## Headline: all rows

PR-AUC for guessing is 0.0065 for everyone and 0.0026 outside the file.

| Accounts | Model | PR-AUC | Top 50 | Top 100 | Top 200 | Top 500 |
|---|---|---|---|---|---|---|
| Everyone | Rules | 0.015 (0.011-0.024) | 3 (1-8) | 3 (1-8) | 6 (3-13) | 17 (11-27) |
| Everyone | Logistic regression | 0.166 (0.114-0.235) | 21 (15-28) | 39 (30-49) | 46 (35-59) | 59 (46-75) |
| Everyone | Trees | 0.132 (0.090-0.189) | 11 (6-18) | 25 (18-34) | 46 (35-59) | 70 (56-87) |
| Outside the file | Rules | 0.006 (0.004-0.010) | 0 (0-4) | 0 (0-4) | 1 (0-6) | 5 (2-12) |
| Outside the file | Logistic regression | 0.213 (0.114-0.333) | 19 (13-26) | 22 (15-31) | 28 (20-39) | 33 (24-46) |
| Outside the file | Trees | 0.152 (0.086-0.251) | 13 (8-20) | 25 (18-34) | 32 (23-43) | 35 (25-48) |

| Accounts | Difference | PR-AUC | Mules in top 100 | Average AUC |
|---|---|---|---|---|
| Everyone | Trees minus logistic regression | -0.035 (-0.082 to +0.012) | -14 (-21 to -4) | +0.015 (-0.017 to +0.049) |
| Everyone | Trees minus rules | +0.116 (+0.075 to +0.171) | +22 (+13 to +31) | +0.057 (-0.003 to +0.120) |
| Everyone | Logistic regression minus rules | +0.151 (+0.096 to +0.220) | +36 (+25 to +45) | +0.042 (-0.017 to +0.103) |
| Outside the file | Trees minus logistic regression | -0.061 (-0.139 to +0.014) | +3 (-3 to +9) | -0.010 (-0.062 to +0.037) |
| Outside the file | Trees minus rules | +0.145 (+0.083 to +0.250) | +25 (+16 to +35) | +0.140 (+0.055 to +0.221) |
| Outside the file | Logistic regression minus rules | +0.206 (+0.114 to +0.329) | +22 (+14 to +32) | +0.150 (+0.061 to +0.234) |

- **The top 100 favours logistic regression:** 39 mules against 25, and the interval for the difference is
  below zero. This was not the deciding number, so it doesn't change the conclusion, but it
  points the same way.
- **It depends on how many alerts are checked.** Both find 46 in the top 200, and the trees find 70
  against 59 in the top 500. The run has no interval for those differences.
- **Outside the file,** the trees were not shown to be better there either.
- **Both trained models clearly beat the rules** on PR-AUC, for everyone and outside the file.

Trees, top 100 by seed: 25, 24, 24, 23, 28. The tables use their average score.

## Other results the plan asks for

| Model | Top 100, times better than random | AUC inside the file | AUC outside | Average |
|---|---|---|---|---|
| Rules | 5 (2-13) | 0.622 (0.571-0.674) | 0.717 (0.654-0.780) | 0.669 |
| Logistic regression | 60 (46-75) | 0.557 (0.483-0.631) | 0.867 (0.798-0.936) | 0.712 |
| Trees | 38 (27-53) | 0.598 (0.522-0.673) | 0.857 (0.790-0.923) | 0.728 |

| Model | Top 100, late mules left out | Early catches in the top 100 | Half were flagged more than | Score reveals the file (AUC) |
|---|---|---|---|---|
| Rules | 3 | 1 | (one mule, 221 days later) | 0.591 (0.579-0.602) |
| Logistic regression | 40 | 6 | 217 days later | 0.562 (0.545-0.579) |
| Trees | 27 | 10 | 224 days later | 0.627 (0.613-0.642) |

The set has 34 late-flagged mules in all.

| Accounts (trees) | Expected mules | Actual |
|---|---|---|
| Everyone | 1.26% | 0.65% (0.56-0.76) |
| In part_0396 | 3.39% | 4.7% (3.87-5.71) |
| Not in part_0396 | 1.06% | 0.26% (0.2-0.34) |
| Lowest half | 0.45% | 0.34% (0.25-0.46) |
| 50-90% | 1.19% | 0.22% (0.15-0.34) |
| 90-99% | 3.5% | 1.89% (1.39-2.57) |
| Top 1% | 24.59% | 22.22% (17.37-27.97) |

The probabilities are too high: 1.26% expected against 0.65% actual. As on validation, they are too low
inside the file and too high outside it.

## Beside validation

PR-AUC should be lower here even for an equally good model, because mules are rarer. So the last columns
divide it by the score for guessing. They have no intervals, and we don't explain the changes.

| Model | PR-AUC, validation | PR-AUC, test | Times guessing, validation | Times guessing, test |
|---|---|---|---|---|
| Rules | 0.020 | 0.015 | 2 | 2 |
| Logistic regression | 0.121 | 0.166 | 11 | 25 |
| Trees | 0.195 | 0.132 | 18 | 20 |

Validation run: `baselines-validation-20261224T103854Z-2c5bb2b`.

## Ignoring part_0396's rows

**Warning: this is not the headline, and it doesn't rescue the trees.** Here the trees are clearly better on
PR-AUC for everyone, but not outside the file. The plan fixed beforehand that this version can't decide the result.
Among training accounts in that file, ignoring the rows changed the recent history of a far larger share of
innocent accounts than of mules (`signals-20261224T103222Z-2dfd97e`), so the damage itself may separate them.

| Accounts | Model | PR-AUC | Top 50 | Top 100 | Top 200 | Top 500 |
|---|---|---|---|---|---|---|
| Everyone | Rules | 0.057 (0.029-0.101) | 15 (10-22) | 19 (12-28) | 21 (14-31) | 25 (17-36) |
| Everyone | Logistic regression | 0.174 (0.123-0.238) | 18 (12-25) | 29 (21-38) | 44 (34-56) | 73 (59-90) |
| Everyone | Trees | 0.228 (0.158-0.304) | 23 (16-30) | 39 (30-49) | 69 (56-83) | 83 (68-101) |
| Outside the file | Rules | 0.036 (0.011-0.091) | 6 (3-12) | 9 (5-16) | 12 (7-20) | 13 (8-22) |
| Outside the file | Logistic regression | 0.181 (0.090-0.282) | 9 (5-15) | 15 (9-23) | 24 (16-34) | 34 (24-47) |
| Outside the file | Trees | 0.229 (0.140-0.356) | 15 (10-22) | 30 (22-40) | 35 (26-47) | 37 (27-50) |

| Accounts | Difference | PR-AUC | Mules in top 100 | Average AUC |
|---|---|---|---|---|
| Everyone | Trees minus logistic regression | +0.054 (+0.012 to +0.101) | +10 (+3 to +18) | -0.004 (-0.025 to +0.017) |
| Everyone | Trees minus rules | +0.171 (+0.113 to +0.241) | +20 (+10 to +30) | +0.059 (+0.006 to +0.119) |
| Everyone | Logistic regression minus rules | +0.117 (+0.066 to +0.173) | +10 (+1 to +19) | +0.063 (+0.006 to +0.124) |
| Outside the file | Trees minus logistic regression | +0.048 (-0.041 to +0.156) | +15 (+7 to +23) | +0.018 (-0.014 to +0.050) |
| Outside the file | Trees minus rules | +0.193 (+0.108 to +0.316) | +21 (+12 to +30) | +0.158 (+0.082 to +0.232) |
| Outside the file | Logistic regression minus rules | +0.145 (+0.059 to +0.245) | +6 (-1 to +12) | +0.140 (+0.058 to +0.220) |

| Model | Top 100, times better than random | AUC inside the file | AUC outside | Average |
|---|---|---|---|---|
| Rules | 29 (19-43) | 0.643 (0.598-0.689) | 0.726 (0.659-0.793) | 0.684 |
| Logistic regression | 44 (32-59) | 0.630 (0.547-0.712) | 0.866 (0.797-0.934) | 0.748 |
| Trees | 60 (46-75) | 0.605 (0.518-0.691) | 0.884 (0.822-0.945) | 0.744 |

| Model | Top 100, late mules left out | Early catches in the top 100 | Half were flagged more than | Score reveals the file (AUC) |
|---|---|---|---|---|
| Rules | 19 | 1 | (one mule, 240 days later) | 0.575 (0.563-0.586) |
| Logistic regression | 30 | 4 | 233 days later | 0.413 (0.399-0.427) |
| Trees | 43 | 10 | 222 days later | 0.458 (0.445-0.471) |

| Accounts (trees) | Expected mules | Actual |
|---|---|---|
| Everyone | 1.18% | 0.65% (0.56-0.76) |
| In part_0396 | 2.23% | 4.7% (3.87-5.71) |
| Not in part_0396 | 1.08% | 0.26% (0.2-0.34) |
| Lowest half | 0.39% | 0.41% (0.31-0.54) |
| 50-90% | 1.09% | 0.12% (0.07-0.21) |
| 90-99% | 2.9% | 1.04% (0.69-1.57) |
| Top 1% | 28.74% | 30.77% (25.21-36.95) |

Trees, top 100 by seed: 40, 40, 40, 40, 38.

## What this means from here

This test set is used. Any later RBIH model is compared on validation or cross-validation, and labelled
as not tested here. The plan is left exactly as approved, because its hash is saved with the result, so
it still says that the test set has not been opened.
