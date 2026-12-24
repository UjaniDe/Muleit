# Final test plan: mule detectors on RBIH

Status: waiting for approval

The test set has not been opened. This plan is fixed before it is, and its hash is saved with the
result. To approve it, change the line above to `Status: approved`. The code refuses to open the
test set without that exact line.

## The question

At 30 June 2025, which accounts will be flagged as mules in the next six months? The test set has
23,465 scored accounts and 153 mules, 0.65% (`detection-split-20261224T100615Z-ba3f16a`). None was
used in training, tuning or validation.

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

## Rehearsal

`test-rehearsal-20261224T133922Z-a5a4cf3` ran this whole plan on validation, from building the inputs to
saving the result. PR-AUC and the mules found in the top 50 to 500 match the published validation results
for all three models, both versions of the inputs, and both everyone and outside the file.

The `open` command was also run on validation dressed up as the test set, with a temporary lock and
log. It gave the same result, logged the opening and refused a second one. That check was thrown away.

The real test set's inputs, for 30 June 2025, have not been built.
