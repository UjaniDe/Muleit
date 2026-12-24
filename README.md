# MuleIt

An AI/ML project packaged as a tool for bank fraud teams. It finds mule accounts, recommends how
much scam money to hold, and is tested against an AI criminal that adapts. Bank staff decide.

See [SPEC.md](SPEC.md) for the full specification.

## Status

Milestone M0: ledger, event queue and dataset inspection. No models yet.

## Results

Every number here names its saved run ID and data source. Model results: TBD.

| Check | Result | Data | Run ID |
|---|---|---|---|
| M0 gate: money is conserved after every event | 10,000 of 10,000 runs passed | Random ledger operations | [`m0-conservation-20261224T075350Z-0df156f`](runs/m0-conservation-20261224T075350Z-0df156f.json) |

## Development

```bash
uv sync
uv run pytest
uv run ruff check .
```
