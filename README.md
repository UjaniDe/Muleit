# MuleIt

An AI/ML project packaged as a tool for bank fraud teams. It finds mule accounts, recommends how
much scam money to hold, and is tested against an AI criminal that adapts. Bank staff decide.

See [SPEC.md](SPEC.md) for the full specification.

## Status

**M1, the mule detector, is in progress.** Rules, logistic regression and boosted trees are trained and
compared on validation. The final test set is locked and has not been opened; the
[test plan](docs/final-test-plan.md) is waiting for approval.

Built: ledger, event queue, dataset checks, detectors, links between accounts.
Not built yet: graph neural network, simulator, hold recommendations, explanation checker, demo.

## Results

Every number names its saved run ID and data source. All of it uses RBIH-NFPC-Phase-2, which is
described as synthetic, so it says nothing yet about accuracy at a bank.

### Mules found on validation

14,038 accounts, 156 of them mules (1.11%). Brackets are 95% intervals. One file in the dataset,
`part_0396`, gives mules away, so results without its accounts sit beside the headline.
Run: [`baselines-validation-20261224T103854Z-2c5bb2b`](runs/baselines-validation-20261224T103854Z-2c5bb2b.json)

| Model | PR-AUC (guessing: 0.011) | Mules in top 100 alerts | Top 100, outside that file |
|---|---|---|---|
| Rules | 0.020 (0.016-0.027) | 3 (1-8) | 3 (1-8) |
| Logistic regression | 0.121 (0.084-0.183) | 28 (20-38) | 15 (9-23) |
| **Boosted trees** | 0.195 (0.136-0.268) | **31 (23-41)** | **24 (17-33)** |

The trees lead on PR-AUC, but the two trained models tied in cross-validation, so the lead is not
confirmed. More in the [validation report](docs/reports/mule-detector-validation.md).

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
