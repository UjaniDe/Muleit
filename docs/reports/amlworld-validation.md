# AMLworld: the simpler models on validation

**Validation, not a final test.** Settings, stopping points and the choice of model all used these days, so the
scores are probably a little high. The data is synthetic and says nothing about real banks. The test days,
9-10 September, were still locked when this was written. They have since been [opened once](amlworld-final-test.md).

Run `amlworld-simple-20261224T153556Z-da66881`. Trained on 1-6 September (2,767,865 payments, 2,530 laundering) and scored on
7-8 September (965,524 payments, 1,036 laundering, 0.107%).

## Results

PR-AUC, averaged over 5 training seeds (1 for logistic regression, which has no randomness). Higher is better.

| Model | All payments (95% interval) | ACH only | Newly seen accounts | Laundering in top 100 | In top 1,000 |
|---|---|---|---|---|---|
| Random guess | 0.001 | 0.008 | 0.0006 | 0.1 | 1 |
| Logistic regression | 0.018 (0.012 to 0.030) | 0.020 | 0.008 | 2 | 51 |
| Boosted trees | 0.069 (0.046 to 0.105) | 0.080 | 0.027 | 26 | 149 |
| **Boosted trees with link features** | 0.545 (0.461 to 0.619) | 0.633 | 0.372 | 100 | 550 |

- **ACH only:** 116,910 payments, 890 laundering.
- **Newly seen accounts:** payments where neither account was in a laundering payment in training. 849,472
  payments, 510 laundering. They may have made normal payments before.
- The intervals resample laundering payments that share accounts together, and cover the training seeds.

## The model to beat

**Boosted trees with link features** (depth 8, learning rate 0.05, 5 seeds). Its PR-AUC is higher than plain trees by
0.475 (0.405 to 0.534). Its hash is in `locked/amlworld-model-to-beat.json`.

## Laundering groups

There are 509 laundering groups in validation. The largest holds 50 of 1,036 laundering payments, **4.8%**,
well under the 20% limit. So the interval doesn't rest on one scheme.

## Is 0.54 too good?

It is eight times the score of the trees without links, so it was checked. Run `amlworld-link-check-20261224T160941Z-b996575`,
training days only.

- **No leak found.** A slow, separate method recomputed all 34 link features for 530 real payments,
  drawn from 300 laundering and 300 normal ones. None differed. The other 70 had
  too much history to check by hand. The slow method uses only strictly earlier minutes.
- **It isn't only recognising known launderers.** On newly seen accounts it still scores 0.372, against 0.027 for
  trees without links.
- **It may be learning the generator's habits.** That can't be ruled out on synthetic data. [Someone else's project](https://github.com/krishnasingh09-art/aml-network-analyzer-base)
  on this file reports 0.41 for its test days without the broken tail, with a different setup, so 0.54 is high.
- **Which features matter is unclear.** Leaving out groups of features gave unstable scores: 0.18 with everything,
  0.30-0.37 with any one of five groups removed, and 0.12 without the pair's history. That test learned from 1-4 September for a fixed 200 rounds, with no
  early stopping. It shows that a model like this can overfit badly, so no conclusion is drawn about features.

## Label delay

Trained on 1-4 September only, the same model scores 0.486 instead of 0.545. Two more days of delay cost about 0.06,
though it also had fewer payments to learn from. A bank's delay would be weeks.

## Limits

- Validation chose the number of rounds, and the overfitting above shows how much that matters. Expect a lower test
  score.
- 49% of the laundering in validation is between newly seen accounts, so 51% involves an account already seen laundering.
- At least one of the network's 15-payment limits cuts off some history for 45% of training payments (same
  link-check run). The trees see totals over all of it.
