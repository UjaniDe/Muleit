# Mule detectors on validation

Written from saved runs. The test set has not been opened. An AUC of 0.5 is guessing. "Times better"
compares the top 100 alerts with that group's own mule rate. Brackets are 95% intervals.

Trained and scored in `detectors-validation-20261224T102723Z-6a02214`: 14,038 accounts, 156 mules (1.11%).

| Accounts scored | Model | Inputs | Mules in top 100 | Times better | AUC |
|---|---|---|---|---|---|
| Everyone, strict (headline) | Rules | all rows | 0 | 0.0x (0.0-3.3) | 0.55 (0.51-0.59) |
| Everyone, strict (headline) | Rules | without part_0396 | 0 | 0.0x (0.0-3.3) | 0.56 (0.52-0.59) |
| Everyone, strict (headline) | Trees | all rows | 31 | 27.9x (20.5-36.6) | 0.78 (0.73-0.82) |
| Everyone, strict (headline) | Trees | without part_0396 | 42 | 37.8x (29.5-46.6) | 0.78 (0.74-0.83) |
| Late mules left out | Rules | all rows | 0 | 0.0x (0.0-3.3) | 0.55 (0.52-0.59) |
| Late mules left out | Rules | without part_0396 | 0 | 0.0x (0.0-3.3) | 0.56 (0.52-0.59) |
| Late mules left out | Trees | all rows | 36 | 32.2x (24.4-40.9) | 0.78 (0.73-0.83) |
| Late mules left out | Trees | without part_0396 | 53 | 47.4x (38.7-55.9) | 0.79 (0.74-0.83) |
| In part_0396 | Rules | all rows | 3 | 0.5x (0.2-1.4) | 0.52 (0.47-0.58) |
| In part_0396 | Rules | without part_0396 | 9 | 1.5x (0.8-2.7) | 0.59 (0.54-0.65) |
| In part_0396 | Trees | all rows | 27 | 4.5x (3.2-6.1) | 0.76 (0.69-0.82) |
| In part_0396 | Trees | without part_0396 | 42 | 7.0x (5.5-8.7) | 0.83 (0.77-0.90) |
| Not in part_0396 | Rules | all rows | 0 | 0.0x (0.0-5.8) | 0.55 (0.49-0.60) |
| Not in part_0396 | Rules | without part_0396 | 0 | 0.0x (0.0-5.8) | 0.54 (0.49-0.60) |
| Not in part_0396 | Trees | all rows | 24 | 37.5x (26.1-51.9) | 0.73 (0.67-0.80) |
| Not in part_0396 | Trees | without part_0396 | 27 | 42.1x (30.1-56.9) | 0.74 (0.67-0.81) |

"Without part_0396" ignores that file's rows when working out the inputs. Every account is still scored.

## What to trust

- **The rows outside the file are the cleanest evidence**, because the file can't have helped there.
- Trees find 11 more mules (95% interval 5 to 18) without the file's rows. Don't read that as a better
  model. Ignoring the rows changes the last 180 days of 45% of innocent accounts in the file but only 10%
  of its mules (`signals-20261224T103222Z-2dfd97e`), so the damage itself may separate them.
- The rules are a weak baseline, close to guessing. Beating them says little.
- Validation was not used to choose settings, but it has now been looked at.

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

Mules in the top 100 for seeds 1-5: [33, 31, 34, 31, 34] with all rows, [41, 42, 44, 43, 45] without the file's rows. The table above uses their average score.
