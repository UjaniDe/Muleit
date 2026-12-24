# Final test plan: mule detectors on RBIH

Status: waiting for approval

The test set has not been opened. This plan is fixed before it is, and its hash is saved with the
result. To approve it, change the line above to `Status: approved`. The code refuses to open the
test set without that exact line.

## What changed since the first version, and why

The first version was approved on condition that the test date's inputs passed a check without labels.
They failed, so the test set stayed shut (`input-check-20261224T135543Z-df954bd`).

| | First version | This version |
|---|---|---|
| Accounts judged at | 30 June 2025 | 30 June 2025 |
| Last payment used | 30 June 2025 | **23 June 2025** |
| Models, test accounts, labels, lock, deciding number, wording | | Unchanged |

**Why.** Payments fade out from 24 June. The last week had 57% of the normal number, and 30 June had 100
payments. 91% of accounts looked silent for more than a day, against 9% normally, and that is an input to
the models. A result on such data could not tell a weak model from broken data.

**How 23 June was chosen.** From payment counts alone (`cutoff-check-20261224T140029Z-58be458`). Each day
was compared with the same weekday in the four weeks before 16 June, for everyone and outside
`part_0396`. 23 June is the last normal day in both. The exact rule was written after we had seen
June's totals, but before we ran it on the earlier snapshots, which all pass.

**No test label or score had been seen** when this was changed. The test set has never been opened, so
`locked/` holds no log of an opening. All we know about its labels is the counts shown before it was
locked, such as 153 mules and 34 flagged late (`detection-split-20261224T100615Z-ba3f16a`).

**The cost.** The last week before the test date is not used. A bank with a week's delay in its data
would be in the same position. Account age and days since the last payment are counted to 23 June.

## The question

At 30 June 2025, using payments up to 23 June, which accounts will be flagged as mules in the next six
months? The test set has 23,465 scored accounts and 153 mules, 0.65%
(`detection-split-20261224T100615Z-ba3f16a`). None was used in training, tuning or validation.

## The models, frozen

All were trained on the training accounts only, with settings chosen by cross-validation there.
Validation accounts are not added. Hashes and settings: `final-models-20261224T133859Z-57e792e`.

| Model | Role | Trained in |
|---|---|---|
| Boosted trees without links, average of 5 seeds | **Main model** | `detectors-validation-20261224T102723Z-6a02214` |
| Logistic regression | Main comparison | `baselines-validation-20261224T103854Z-2c5bb2b` |
| Rules (our own list, not a bank's) | Simple comparison | `baselines-validation-20261224T103854Z-2c5bb2b` |

Models with links, and trees without the artefact inputs, are not tested.

## What decides it

One number: **the difference in PR-AUC, trees minus logistic regression**, on all rows, all scored
accounts, with strict scoring (a mule flagged after 31 December 2025 counts as a false alarm).

The interval is 95%, from 2,000 paired resamples of the test accounts. It covers which accounts we
happened to get, not the luck of training.

## What else is reported, whatever it shows

None of these can replace the deciding number.

| Result | Interval |
|---|---|
| PR-AUC for each model, beside the score for guessing | 95%, 500 resamples |
| Mules in the top 50, 100, 200 and 500 alerts | 95%, Wilson |
| Top 100 as a multiple of picking at random | 95%, Wilson |
| AUC inside and outside `part_0396`, and their average | 95% for each side (DeLong); none for the average |
| Trees minus logistic regression, trees minus rules, logistic regression minus rules: PR-AUC, top 100, average AUC | 95%, 2,000 paired resamples |
| Top 100 for each of the 5 seeds | The five values |
| Late-flagged mules left out; early catches; expected against actual mule rate; how far each score reveals the file | As in the validation report |

**Outside `part_0396`.** PR-AUC, top 50 to 500 and all three differences are repeated on only the
accounts that are not in that file, ranked among themselves. This always sits beside the headline,
because the file gives mules away.

**Ignoring `part_0396`'s rows.** Everything is repeated with the models trained that way. It is
reported alongside with its warning, and never as the headline.

## What we will say

| Trees minus logistic regression, PR-AUC | We say |
|---|---|
| Whole interval above zero | "The boosted trees ranked mules better than logistic regression on accounts neither had seen." |
| Interval includes zero | "The test did not show that the trees are better than logistic regression." We don't call them equal. We recommend logistic regression as the simpler choice, and the validation lead is described as not confirmed. |
| Whole interval below zero | "Logistic regression did better than the trees." It becomes the recommended model, and the README says so in the same place. |

- **If the trees win for everyone but not clearly outside the file**, the same sentence adds: "but this
  was not shown outside `part_0396`, so the lead may depend on that file."
- **If the trees don't clearly beat the rules**, we say the trained model was not shown to beat a
  simple list of warning signs.
- **If results are lower than on validation**, we report that too. PR-AUC should be lower even for an
  equally good model, because mules are rarer here (0.65% against 1.11%). We compare multiples of
  guessing, and don't explain a drop without evidence.
- Every version says the data is described as synthetic, and that this is not evidence of performance at a bank.

## Rules for opening it

1. It is opened once, after approval, from committed code. Every opening is logged in `locked/`.
2. Inputs are built and models checked first. Scores are saved before any result is worked out.
3. If the run crashes without a result, we fix only the crash, open it again, and report both openings.
4. Nothing is retuned afterwards. Any later RBIH model is compared on validation or cross-validation
   and labelled as not tested here, because this test set will have been used.

## The rehearsal with a gap is for information only

Written and committed before that rehearsal was run. Inputs will stop on 23 June 2025, a week before
the test date, and the rehearsal repeats that gap on validation with inputs up to 24 December 2024.

Whatever it shows, it cannot change the cutoff, the models, the deciding number, or what we will say
for each outcome. The cutoff was chosen from payment counts alone, without labels
(`cutoff-check-20261224T140029Z-58be458`).

## Rehearsals on validation

**Without the gap**, `test-rehearsal-20261224T133922Z-a5a4cf3` ran everything from building the inputs to
saving the result. PR-AUC and the mules found in the top 50 to 500 match the published results.

**With the gap**, `test-rehearsal-20261224T140159Z-0255568` used payments up to 24 December 2024. Every
interval for the change includes zero, so the missing week makes no clear difference. The rule above
was committed first, in 0255568, the commit in the run's ID.

### All rows

| Accounts | Model | PR-AUC, no gap | PR-AUC, gap | Change | Top 100, no gap | Top 100, gap | Change |
|---|---|---|---|---|---|---|---|
| Everyone | Rules | 0.020 (0.016-0.027) | 0.019 (0.015-0.026) | -0.001 (-0.004 to +0.002) | 3 (1-8) | 2 (1-7) | -1 (-5 to +2) |
| Everyone | Logistic regression | 0.121 (0.084-0.183) | 0.123 (0.080-0.185) | +0.001 (-0.013 to +0.015) | 28 (20-38) | 28 (20-38) | +0 (-5 to +4) |
| Everyone | Trees | 0.195 (0.136-0.268) | 0.194 (0.141-0.263) | -0.001 (-0.028 to +0.021) | 31 (23-41) | 34 (26-44) | +3 (-3 to +10) |
| Outside the file | Rules | 0.012 (0.008-0.019) | 0.010 (0.007-0.016) | -0.002 (-0.004 to +0.001) | 3 (1-8) | 3 (1-8) | +0 (-4 to +2) |
| Outside the file | Logistic regression | 0.076 (0.034-0.156) | 0.082 (0.034-0.163) | +0.005 (-0.003 to +0.019) | 15 (9-23) | 14 (8-22) | -1 (-3 to +2) |
| Outside the file | Trees | 0.152 (0.080-0.244) | 0.141 (0.074-0.239) | -0.011 (-0.038 to +0.024) | 24 (17-33) | 22 (15-31) | -2 (-6 to +3) |

| Trees minus logistic regression, PR-AUC | No gap | Gap |
|---|---|---|
| Everyone | +0.074 (+0.031 to +0.121) | +0.071 (+0.029 to +0.120) |
| Outside the file | +0.076 (+0.018 to +0.142) | +0.059 (+0.003 to +0.126) |

### Ignoring part_0396's rows

The usual warning applies.

| Accounts | Model | PR-AUC, no gap | PR-AUC, gap | Change | Top 100, no gap | Top 100, gap | Change |
|---|---|---|---|---|---|---|---|
| Everyone | Rules | 0.026 (0.019-0.044) | 0.027 (0.019-0.041) | +0.000 (-0.009 to +0.007) | 6 (3-12) | 5 (2-11) | -1 (-5 to +2) |
| Everyone | Logistic regression | 0.224 (0.162-0.303) | 0.209 (0.150-0.286) | -0.015 (-0.045 to +0.017) | 36 (27-46) | 36 (27-46) | +0 (-5 to +4) |
| Everyone | Trees | 0.253 (0.190-0.334) | 0.247 (0.184-0.327) | -0.006 (-0.037 to +0.026) | 42 (33-52) | 44 (35-54) | +2 (-4 to +5) |
| Outside the file | Rules | 0.014 (0.009-0.023) | 0.016 (0.009-0.031) | +0.002 (-0.002 to +0.011) | 4 (2-10) | 4 (2-10) | +0 (-2 to +3) |
| Outside the file | Logistic regression | 0.162 (0.077-0.251) | 0.155 (0.075-0.251) | -0.006 (-0.047 to +0.037) | 21 (14-30) | 20 (13-29) | -1 (-4 to +2) |
| Outside the file | Trees | 0.193 (0.106-0.297) | 0.179 (0.100-0.286) | -0.014 (-0.062 to +0.043) | 27 (19-36) | 25 (18-34) | -2 (-6 to +2) |

| Trees minus logistic regression, PR-AUC | No gap | Gap |
|---|---|---|
| Everyone | +0.029 (-0.017 to +0.078) | +0.038 (-0.003 to +0.078) |
| Outside the file | +0.031 (-0.026 to +0.101) | +0.023 (-0.028 to +0.081) |

24 validation accounts opened during the gap, so they are scored with an age of 0 and no payments. No
account at all opened between 24 and 30 June 2025 (`input-check-20261224T140525Z-96e240a`).

**The real command.** `open` was run, with the gap, on validation dressed up as the test set, with a
temporary lock and log. It gave the same result, logged the opening and refused a second one. That
check was thrown away.

**The real inputs.** Built for 23 June 2025 without labels, they pass the check that the 30 June ones
failed (`input-check-20261224T140525Z-96e240a`).
