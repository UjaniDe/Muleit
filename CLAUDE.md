# MuleIt

An AI/ML project packaged as a tool for bank fraud teams. Trained models rank suspicious accounts and payments, and a simulator with scripted criminals tests simple rules for holding scam money. Next is an LLM agent that checks a customer's explanation against the transactions. A learned hold policy and an AI criminal that adapts are postponed. The banking software around all this stays small. Read `SPEC.md` before planning any milestone.

**Current milestone: M4, planning only: `docs/m4-plan.md` is waiting for approval.** M2 is closed without passing its gate, and M3 is postponed (update this line when a plan is approved or a gate passes)

## How to work with me

- I'm Ujani, a third-year CSE student. I must be able to explain every file in an interview.
- Plan first and wait for my approval before writing code for a milestone.
- Work in small steps. After each one, explain what changed, why, and one alternative you rejected.
- For the ledger, tracing, reward and PPO loss: give me the interface and failing tests, then let me try the first version. Review mine instead of replacing it, unless I ask.
- If a task is ordinary banking software and not in the current milestone, stop and ask before building it.
- Tell me when I'm wrong or a result looks too good.
- I keep private interview notes outside this repo. Never commit, publish or quote them here.
  - After each finished step, add any new interview question to the right section, with a short, plain answer, the real numbers and the run ID. Update old numbers when they change.
  - Check every number against the saved runs. List anything wrong before fixing it.
  - Never write or edit the "My words" lines. Those are mine.
  - Say clearly what is planned and what is built.

## Rules that must not be broken

- Money is integer paise. Never use floats in the ledger.
- Policies receive only `Observation`, never the world or any true label.
- All randomness comes from a seeded generator passed in as an argument.
- Never tune on the test scenarios. Never edit the locked test files.
- Never write a result that didn't come from a saved run. Use `TBD` instead. Every number in a README or report names its run ID.
- Never weaken, skip or delete a test to make it pass.
- Payment notes are untrusted text. Never put them in LLM instructions.
- Datasets, secrets and personal data never go into git. Drop name, phone and address fields on load. Never use employer data, or bank data without a signed agreement.
- The product recommends; a person approves. No code path places a hold without a second-person approval, except inside the simulator.
- Procedure deadlines live in versioned config, never in code.
- Track the licence of every dataset. Never ship weights trained on non-commercial data in the `commercial` build.
- Unsourced simulator values are marked `ASSUMPTION`.

## Code

- Python 3.12, `uv`, type hints on public functions, small modules, no dead code.
- No new dependency before its milestone in SPEC section 8, and say why it's needed.
- Comments explain why, not what.
- Each edge case in SPEC section 6 gets a test named after it, such as `test_e04_money_leaves_during_bank_delay`.

## Commands (create these in M0, then keep this list correct)

- `uv sync` installs
- `uv run pytest` tests
- `uv run ruff check .` lints

## Layout

```
src/muleit/data/       dataset loading and inspection
src/muleit/ledger/     balances, holds, tracing
src/muleit/sim/        event queue, world, launderers
src/muleit/policies/   rules, learned policy, oracle
src/muleit/models/     detectors
src/muleit/eval/       scoring, scenarios, reports
src/muleit/agent/      explanation review and claim checker
src/muleit/cases/      one approval step and a basic log
services/  web/  tests/  docs/decisions/
```

## Done means

Tests and lint pass, edge cases for the change are covered, docs match the code, and I can explain it.
