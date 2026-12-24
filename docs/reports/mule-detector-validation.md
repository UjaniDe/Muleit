# Mule detectors on validation

Written from saved runs, before the test set was opened. **The [final test](mule-detector-test.md) did not
confirm the trees' lead over logistic regression shown here.** Brackets are 95% intervals. Scoring is strict:
a mule flagged after the window counts as a false alarm.

Main comparison: `baselines-validation-20261224T103854Z-2c5bb2b`. Trees: `detectors-validation-20261224T102723Z-6a02214`.
Validation has 14,038 accounts and 156 mules (1.11%). Outside `part_0396` there are 12,796 and 82 (0.64%).

## Headline: all rows

PR-AUC is the share of alerts that are mules, averaged as mules are found. Guessing scores 0.011 for
everyone and 0.006 outside the file. Top 50 to 500 are mules found in that many alerts.

| Accounts | Model | PR-AUC | Top 50 | Top 100 | Top 200 | Top 500 |
|---|---|---|---|---|---|---|
| Everyone | Rules | 0.020 (0.016-0.027) | 1 (0-5) | 3 (1-8) | 10 (6-18) | 22 (15-33) |
| Everyone | Logistic regression | 0.121 (0.084-0.183) | 20 (14-27) | 28 (20-38) | 41 (31-53) | 59 (46-75) |
| Everyone | Trees | 0.195 (0.136-0.268) | 25 (18-32) | 31 (23-41) | 54 (43-67) | 71 (57-88) |
| Everyone | Trees without artefact inputs | 0.187 (0.133-0.255) | 20 (14-27) | 32 (24-42) | 52 (41-65) | 64 (51-80) |
| Outside the file | Rules | 0.012 (0.008-0.019) | 0 (0-4) | 3 (1-8) | 8 (4-15) | 13 (8-22) |
| Outside the file | Logistic regression | 0.076 (0.034-0.156) | 11 (6-18) | 15 (9-23) | 20 (13-30) | 24 (16-35) |
| Outside the file | Trees | 0.152 (0.080-0.244) | 14 (9-21) | 24 (17-33) | 30 (21-41) | 32 (23-44) |
| Outside the file | Trees without artefact inputs | 0.138 (0.075-0.225) | 16 (10-23) | 24 (17-33) | 28 (20-39) | 29 (20-41) |

| Difference, all rows | PR-AUC | Mules in top 100 |
|---|---|---|
| Logistic regression minus rules | +0.101 (+0.064 to +0.153) | +25 (+17 to +35) |
| Trees minus logistic regression | +0.074 (+0.032 to +0.119) | +3 (-5 to +11) |
| Trees without artefact inputs minus trees | -0.008 (-0.041 to +0.019) | +1 (-4 to +6) |

- The trees beat logistic regression on PR-AUC, but not clearly in the top 100.
- On held-out training accounts the two were level: 0.720 for trees and 0.720 for logistic regression, on the
  average of the AUCs inside and outside the file. So the lead on validation needed confirming, and the test did
  not confirm it.
- The rules are better than guessing but weak. The signs they kept are in the run; all 13 candidates are in
  `src/muleit/models/rules.py`.

## Without the artefact inputs

Retrained without `counterparties_180d` and the share of payments just under Rs 50,000 (30, 90 and 180 days).

- The top 100 barely changes: 31 mules before, 32 after. The average AUC falls by 0.031.
- It hardly closes the leak. The inputs' ability to guess who is in the file goes from 0.783 to 0.758,
  and the finished score's from 0.602 to 0.591. `counterparties_90d` now does the job of the 180-day count.

## Ignoring part_0396's rows

**Warning: don't read these higher numbers, including the 42 mules in the trees' top 100, as a better model.**
Ignoring the rows changes the last 180 days of 45% of innocent accounts in the file but only 10% of its
mules (`signals-20261224T103222Z-2dfd97e`), so the damage itself may separate them. Every account is still scored.

| Accounts | Model | PR-AUC | Top 50 | Top 100 | Top 200 | Top 500 |
|---|---|---|---|---|---|---|
| Everyone | Rules | 0.026 (0.019-0.044) | 3 (1-8) | 6 (3-12) | 15 (9-24) | 26 (18-38) |
| Everyone | Logistic regression | 0.224 (0.162-0.303) | 25 (18-32) | 36 (27-46) | 52 (41-65) | 69 (55-86) |
| Everyone | Trees | 0.253 (0.190-0.334) | 28 (21-34) | 42 (33-52) | 63 (51-76) | 79 (64-96) |
| Everyone | Trees without artefact inputs | 0.214 (0.155-0.290) | 24 (17-31) | 37 (28-47) | 55 (44-68) | 71 (57-88) |
| Outside the file | Rules | 0.014 (0.009-0.023) | 1 (0-5) | 4 (2-10) | 10 (6-18) | 14 (8-23) |
| Outside the file | Logistic regression | 0.162 (0.077-0.251) | 15 (10-22) | 21 (14-30) | 25 (17-36) | 29 (20-41) |
| Outside the file | Trees | 0.193 (0.106-0.297) | 20 (14-27) | 27 (19-36) | 31 (22-42) | 33 (24-46) |
| Outside the file | Trees without artefact inputs | 0.134 (0.068-0.222) | 16 (10-23) | 19 (12-28) | 27 (19-38) | 30 (21-42) |

| Difference, without part_0396 | PR-AUC | Mules in top 100 |
|---|---|---|
| Logistic regression minus rules | +0.198 (+0.131 to +0.259) | +30 (+20 to +41) |
| Trees minus logistic regression | +0.029 (-0.016 to +0.076) | +6 (+0 to +13) |
| Trees without artefact inputs minus trees | -0.039 (-0.088 to +0.004) | -5 (-12 to +1) |

## Being in part_0396

From `last-file-checks-20261224T102255Z-ee93fca`.

- File membership alone scored 0.695 before reweighting. Afterwards a model learns nothing from it (0.5). With the
  training weights carried to validation it is 0.492 (0.482-0.503).
- The allowed inputs can still guess who is in the file, among accounts that aren't mules: 0.783 with all
  rows, 0.658 without the file's rows.
- The finished trees still lean that way: 0.602 with all rows, 0.459 without. Reweighting reduces the leak but
  doesn't remove it.

| Input that reveals the file | Share of the model's gain | AUC alone | AUC alone, rows ignored |
|---|---|---|---|
| counterparties_180d | 26.9% | 0.479 | 0.374 |
| round_share_180d | 12.6% | 0.366 | 0.369 |
| merchant_types_30d | 7.0% | 0.372 | 0.359 |
| transactions_30d | 5.2% | 0.364 | 0.36 |
| account_age | 3.9% | 0.467 | 0.467 |
| days_since_last | 3.7% | 0.637 | 0.646 |
| merchant_types_180d | 2.7% | 0.392 | 0.367 |
| near_limit_share_90d | 2.5% | 0.421 | 0.354 |

An input whose AUC moves when the rows are ignored is an artefact: the added rows changed it. That is
`counterparties_180d` and `near_limit_share_90d`. One that stays the same describes the accounts themselves:
those in the file were already quieter. We can't tell whether that is behaviour or how they were picked.

### Accounts with no history left

| Set | Scored | No transactions in any other file | Nothing in 180 days, all rows | Nothing in 180 days, rows ignored |
|---|---|---|---|---|
| Last training snapshot | 55,542 | 1,059 (16 mules) | 1,460 (14 mules) | 2,168 (22 mules) |
| Validation | 14,038 | 292 (<10 mules) | 360 (<10 mules) | 568 (<10 mules) |

## Days since last transaction

| Accounts | All rows | Rows ignored |
|---|---|---|
| Everyone | 0.65 (0.61-0.69) | 0.65 (0.61-0.69) |
| In the file | 0.61 (0.55-0.67) | 0.74 (0.69-0.79) |
| Not in the file | 0.64 (0.59-0.69) | 0.64 (0.59-0.69) |

## Probabilities

Fitted on held-out training scores at the real mule rate, without weights.

| Accounts (trees, all rows) | Before | After | Actual |
|---|---|---|---|
| Everyone | 0.57% | 1.34% | 1.11% (0.95-1.3) |
| In part_0396 | 1.72% | 3.71% | 5.96% (4.77-7.42) |
| Not in part_0396 | 0.46% | 1.11% | 0.64% (0.52-0.79) |
| Lowest half | 0.18% | 0.44% | 0.46% (0.32-0.64) |
| 50-90% | 0.48% | 1.2% | 0.68% (0.49-0.93) |
| 90-99% | 1.53% | 3.76% | 3.72% (2.81-4.91) |
| Top 1% | 15.42% | 30.25% | 27.86% (21.1-35.8) |

Probabilities are too low inside the file and too high outside it. That is the price of not using the file.

## Periods with a flag spike

Training with and without the windows holding 15 September 2023 and 30 June 2024:

| Inputs | All periods | Without the two | Difference in AUC |
|---|---|---|---|
| all rows | 31 mules | 35 mules | 0.003 (-0.011 to 0.018) |
| without part_0396 | 42 mules | 43 mules | -0.007 (-0.017 to 0.003) |

No clear difference, so all periods stay in. A flag on a cutoff day counts once, in the window it ends.

## Early catches

Never used to choose a model. These are counted as false alarms above.

- Trees, all rows: 22 mules in the top 100 were flagged later, half of them more than 278 days later.
- Trees, without part_0396: 24 mules in the top 100 were flagged later, half of them more than 252 days later.

## Seeds

Mules in the top 100 for seeds 1-5: [33, 31, 34, 31, 34] with all rows, [41, 42, 44, 43, 45] without the file's rows. The tables above use their average score.
