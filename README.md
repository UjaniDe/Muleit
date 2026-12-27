# MuleIt

An AI/ML project about mule accounts: bank accounts used to move scam money.

**What exists today:**

- Models that rank accounts and payments by how suspicious they are, each tested once on locked synthetic data.
- A simulator of scams with five scripted criminals, and simple rules for holding or stopping money. Practice results only.

**Planned, not built:** a checker for customers' explanations ([plan](docs/m4-plan.md), waiting for approval), and a screen for
bank staff. The aim is a tool that recommends while bank staff decide.

**Postponed:** a trained model that decides how much to hold, and an AI criminal that adapts. The reason is under Status.

See [SPEC.md](SPEC.md) for the full specification, which describes the whole plan and not only what exists.

## Status

**M1, the mule detector, is finished.** On each of two synthetic datasets, a more complex model was compared
once with a simpler one on locked data, by a plan fixed beforehand. Neither beat the simpler one.

**M2, the simulator, is built, but its gate has not been passed.** On practice cases, an oracle that knows the truth beat the best simple
rule by 13.5 points, below our 15-point mark (run [`m2-tune-20261226T214341Z-132cf32`](runs/m2-tune-20261226T214341Z-132cf32.json)). We stopped before the
locked test, so this is a practice finding, not a final result. It has a known, unfixed bug: see the [M2 plan](docs/m2-plan.md).

**Stopping payments before anyone complains: closed.** Yes by our rule, but not convincing, because payment size alone did as well in rupees.
The full version won't be built. In our invented world, a trained model stopped 37.8% of stolen money
in the average case, against 9.3% for the best of three simple rules, with equal harm. But trees that saw only the payment's size stopped 24.8%, and as many rupees as
the full model, so the rules we chose were weak. At a more realistic scam rate, which is a guess, under 1% of its alerts would be right. See the
[report](docs/reports/early-quick-answer.md), run [`early-quick-answer-20261227T070104Z-9af33a3`](runs/early-quick-answer-20261227T070104Z-9af33a3.json).

**M3, the learned hold policy and the AI criminal, is postponed.** The two practice results above are the reason: simple hold rules came close to
our best possible player, and acting early wasn't convincing. That leaves little sign that a learned policy would add enough. It isn't proof that it can't.

Built: ledger, event queue, dataset checks, detectors, links between accounts, graph neural network, simulator with
scripted criminals and simple hold rules. Not built yet: hold recommendations for bank staff, explanation checker, demo.

## Results

Every number names its saved run ID and data source. There are two datasets, RBIH-NFPC-Phase-2 and IBM's AMLworld.
Both are described as synthetic, so the results say nothing yet about accuracy at a bank. They are never combined.

### Final test on RBIH: which accounts are mules?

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

### Final test on AMLworld: which payments are laundering?

**On synthetic AMLworld data, our graph network was worse than boosted trees with links: PR-AUC lower by 0.049
(0.024 to 0.075). We recommend the simpler model.** The deciding number and this wording were fixed in the
[plan](docs/amlworld-plan.md) beforehand.

862,792 payments on two later days, 956 of them laundering (0.111%).
Run: [`amlworld-final-test-20261226T055455Z-367b567`](runs/amlworld-final-test-20261226T055455Z-367b567.json)

| Model | PR-AUC (guessing: 0.001) | Laundering in top 1,000 |
|---|---|---|
| **Boosted trees with link features**, 5 seeds | **0.519 (0.435-0.599)** | 497 |
| Graph network, 5 seeds | 0.470 (0.386-0.552) | 459 |
| Graph network with shuffled links, 3 seeds | 0.319 (0.242-0.401) | 324 |

The network did use which accounts were joined: when similar pairs of accounts swapped partners, it scored lower by
0.152 (0.110 to 0.198). The trees get the links too, as features made by hand, and used them better here. More in the
[test report](docs/reports/amlworld-final-test.md).

### Do links help on RBIH?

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
