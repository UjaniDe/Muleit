# MuleIt

An AI/ML project packaged as a tool for bank fraud teams. It finds mule accounts, recommends how
much scam money to hold, and is tested against an AI criminal that adapts. Bank staff decide.

See [SPEC.md](SPEC.md) for the full specification.

## Status

Milestone M0 is done: ledger, event queue and dataset inspection. Next is M1, the mule detector. No
models yet.

## Results

Every number here names its saved run ID and data source. Model results: TBD.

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
