# MuleIt

An AI/ML project packaged as a tool for bank fraud teams. It finds mule accounts, recommends how
much scam money to hold, and is tested against an AI criminal that adapts. Bank staff decide.

See [SPEC.md](SPEC.md) for the full specification.

## Status

**M1, the mule detector, is in progress.** Rules, logistic regression and boosted trees are trained, and
the final test on the first dataset is done. On a second dataset, IBM's synthetic AMLworld, three simpler
models are trained and scored on [validation only](docs/reports/amlworld-validation.md). A graph
network with 5 seeds averages PR-AUC 0.534 there, against 0.545 for the best simpler model. The difference,
-0.011 (-0.033 to +0.010), does not show that either is better (run `amlworld-real-seeds-20261225T184132Z-dd2bc73`). With
shuffled links the network falls to 0.382 over 3 seeds, 0.152 lower (0.112 to 0.203), so it does use which accounts are
joined (run `amlworld-shuffled-seeds-20261225T191445Z-86be44e`). All of this is on validation. Still to do in M1: one final test on locked days.

Built: ledger, event queue, dataset checks, detectors, links between accounts, graph neural network.
Not built yet: simulator, hold recommendations, explanation checker, demo.

## Results

Every number names its saved run ID and data source. All model results below use RBIH-NFPC-Phase-2, which
is described as synthetic, so they say nothing yet about accuracy at a bank.

### Final test

**The test did not show that the boosted trees are better than logistic regression**, so we recommend
logistic regression, the simpler model. The deciding number was fixed in the
[test plan](docs/final-test-plan.md) beforehand: PR-AUC, trees minus logistic regression, -0.035 (-0.082 to
+0.012).

23,465 accounts that no model had seen, 153 of them mules (0.65%). Brackets are 95% intervals. One file in
the dataset, `part_0396`, gives mules away, so results without its accounts sit beside the headline.
Run: [`final-test-20261224T141204Z-654c9b1`](runs/final-test-20261224T141204Z-654c9b1.json)

| Model | PR-AUC (guessing: 0.0065) | Mules in top 100 alerts | Top 100, outside that file |
|---|---|---|---|
| Rules | 0.015 (0.011-0.024) | 3 (1-8) | 0 (0-4) |
| **Logistic regression** | 0.166 (0.114-0.235) | **39 (30-49)** | 22 (15-31) |
| Boosted trees | 0.132 (0.090-0.189) | 25 (18-34) | 25 (18-34) |

Both trained models clearly beat the rules, which are our own list and not a bank's. All results are in the
[test report](docs/reports/mule-detector-test.md).

On validation the trees had looked better: 31 mules in the top 100 against 28, and a higher PR-AUC
([validation report](docs/reports/mule-detector-validation.md),
[`baselines-validation-20261224T103854Z-2c5bb2b`](runs/baselines-validation-20261224T103854Z-2c5bb2b.json)).

### Do links between accounts help?

Not clearly. On held-out training accounts, the trees found 46 mules in the top 100 without links, 46
with real links and 47 with shuffled ones, so no graph neural network will be trained on this dataset.
More in the [links report](docs/reports/neighbour-links.md).
Runs: [`neighbours-real-20261224T110357Z-b32f3a6`](runs/neighbours-real-20261224T110357Z-b32f3a6.json),
[`neighbours-shuffled-20261224T112803Z-5a9f1cc`](runs/neighbours-shuffled-20261224T112803Z-5a9f1cc.json)

### Other checks

| Check | Result | Data | Run ID |
|---|---|---|---|
| M0 gate: money is conserved after every event | 10,000 of 10,000 runs passed | Random ledger operations | [`m0-conservation-20261224T092101Z-44b08ae`](runs/m0-conservation-20261224T092101Z-44b08ae.json) |
| Mule rate among labelled accounts | 2.79% | RBIH-NFPC-Phase-2 | [`rbih-inspection-20261224T092103Z-44b08ae`](runs/rbih-inspection-20261224T092103Z-44b08ae.json) |

See the [dataset inspection](docs/reports/rbih-inspection.md) for details and licence.

## Development

```bash
uv sync
uv run pytest
uv run ruff check .
```
