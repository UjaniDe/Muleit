# MuleIt

An AI/ML project packaged as a tool for bank fraud teams. It finds mule accounts, recommends how
much scam money to hold, and is tested against an AI criminal that adapts. Bank staff decide.

See [SPEC.md](SPEC.md) for the full specification.

## Status

Milestone M0: ledger, event queue and dataset inspection. No models yet.

## Results

TBD. Every number here will name its saved run ID and data source.

## Development

```bash
uv sync
uv run pytest
uv run ruff check .
```
