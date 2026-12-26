# Final test: the graph network on AMLworld

**On synthetic AMLworld data, our graph network was worse than boosted trees with links: PR-AUC lower by 0.049 (0.024 to
0.075). We recommend the simpler model.**

**It used which accounts were joined: when similar pairs of accounts swapped partners, it scored lower by 0.152 (0.110 to
0.198), 3 shuffles.**

The code wrote both sentences, in wording fixed before the test.

Run `amlworld-final-test-20261226T055455Z-367b567`, following the [approved plan](../amlworld-plan.md), with the models frozen in
`amlworld-final-models-20261226T035051Z-33832c4`. The labels were opened once, on 26 December 2026, after every payment had been scored.
The opening is logged in `locked/amlworld-test-log.jsonl`. No crash, and nothing was retuned.

The data is fully synthetic, so this says nothing about accuracy at a bank.

## The deciding number

862,792 payments on 9-10 September, 956 of them laundering (0.111%). Brackets are 95% intervals.

| Model | PR-AUC | Each seed |
|---|---|---|
| Random guess | 0.001 | |
| **Boosted trees with link features** | **0.519 (0.435 to 0.599)** | 0.525, 0.515, 0.503, 0.520, 0.533 |
| Graph network, real links | 0.470 (0.386 to 0.552) | 0.472, 0.455, 0.467, 0.468, 0.490 |
| Graph network, shuffled links | 0.319 (0.242 to 0.401) | 0.306, 0.329, 0.322 |

| Difference | PR-AUC | Result |
|---|---|---|
| **Network minus trees** | **-0.049 (-0.075 to -0.024)** | **Loss.** The whole interval is below 0 |
| Real minus shuffled links | 0.152 (0.110 to 0.198) | The whole interval is above 0 |

The network's best seed scored below the trees' worst.

## Against validation

| | Validation, 7-8 September | Test, 9-10 September |
|---|---|---|
| Trees with link features | 0.545 | 0.519 |
| Graph network | 0.534 | 0.470 |
| Network minus trees | -0.011 (-0.034 to +0.011) | -0.049 (-0.075 to -0.024) |

Validation is from run `amlworld-test-rehearsal-20261226T035127Z-e7df325`. It showed no winner; the test did. Both models scored lower on
the test, and the network fell further. We don't know why.

## Also reported, deciding nothing

| | Network | Trees with links | Shuffled links |
|---|---|---|---|
| PR-AUC, 9 September | 0.419 | 0.494 | 0.298 |
| PR-AUC, 10 September | 0.537 | 0.550 | 0.343 |
| PR-AUC, ACH payments only | 0.538 | 0.594 | 0.364 |
| PR-AUC, accounts not seen laundering in training | 0.418 | 0.492 | 0.239 |
| Laundering in the top 100 | 97.2 | 99.4 | 95.0 |
| Laundering in the top 1,000 | 459.0 | 497.0 | 324.3 |
| Average F1, thresholds chosen on validation | 0.492 | 0.545 | 0.349 |

- **Most of the gap is on 9 September.** No interval was worked out for single days.
- **Training time.** The 5 networks took 12.7 hours (runs `amlworld-graph-tuning-20261224T171804Z-54158bb` and
  `amlworld-real-seeds-20261225T184132Z-dd2bc73`). The trees' 4 extra seeds took about 9 minutes (`amlworld-simple-20261224T153556Z-da66881`).
- **Laundering groups:** 484. The largest holds 4.9% of the laundering, under the 20% limit.

## What it does and doesn't show

- **Links matter, but the network isn't the best way to use them here.** The trees get the links too, as 34 features made by hand.
- **It is one network at one size.** It ran on a laptop, with fewer neighbours than the published version and settings at the
  edge of the ranges tried. A larger one might do better. We didn't test that, and the plan rules out trying now.
- **We can't say which part of the links helped,** such as loops, shared partners or money coming back.

## Limits

- Two test days of synthetic data. Many accounts are also in training, so this tests later days, not new customers.
- The control has 3 seeds, and its settings were chosen for real links.
- **The shuffle keeps activity only roughly on added days.** When 7-8 September were added to 1-6 September, 3.0% of the
  added payments no longer balanced out, for each of the 3 shuffles. 18% of the accounts paid on those days
  received a different number of payments than in reality. On the earlier days, none did. This could make real minus shuffled
  look slightly larger. It doesn't touch the deciding number. Run `amlworld-after-test-20261226T073129Z-1e6a37d`, saved after the test. The figure was
  in the plan before it, from a quick check.

## The days left out

The plan promised to describe 11-18 September after the test. They hold 1,108 payments, and 655 of them, 59%, are laundering, against
0.111% on the test days. By day it is 57% to 73%. Including them would have made every model look better than it is. No model
was scored on them. Same run, `amlworld-after-test-20261226T073129Z-1e6a37d`.

## Checking it

- Before scoring the new days, all 13 models scored some validation payments again and gave exactly their earlier scores.
- PR-AUC was worked out again with scikit-learn from the saved scores and labels. All 13 match.
- In the run file, the main results sit under `comparison`, then `validation`. That name comes from code shared with the rehearsal. The
  numbers there are the test days, as `scored_on` says.
