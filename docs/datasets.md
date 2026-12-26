# Datasets

Raw data stays outside this repo. Git ignores data files, and a test fails if one is tracked.

## RBIH-NFPC-Phase-2

| | |
|---|---|
| Source | https://www.kaggle.com/datasets/abhyudayrbih/rbih-nfpc-phase-2, released by RBIH |
| Kaggle's subtitle | "Labeled Mule Account Synthetic Dataset Based on Real-world Mule patterns" |
| Real or synthetic | Unclear; see SPEC section 2 |
| Licence shown | CC BY-NC-SA 4.0, checked 24 December 2026 |
| Allowed builds | `portfolio` only. Never ship weights trained on it in `commercial` |
| Location | `~/muleit-data/rbih` |

The approved columns are listed in `src/muleit/data/rbih.py`. Anything else is refused.

**Downloaded for M0** (22 files, 440 MB): `accounts.parquet`, `train_labels.parquet`, and transaction
parts 1, 21, 41, 61 and 81 of each batch. Kaggle's tool recreates the batch folders itself:

```bash
uvx kaggle datasets download abhyudayrbih/rbih-nfpc-phase-2 \
    -f transactions/batch-1/part_0001.parquet -p ~/muleit-data/rbih
```

**Not downloaded**

| File | Reason |
|---|---|
| `demographics.parquet` | Names, phone numbers, addresses |
| `customers.parquet` | Dates of birth, home PIN codes |
| `customer_account_linkage.parquet` | Links accounts to customers |
| `transactions_additional/` | IP addresses, locations |

**Checked before use:** `counterparty_id`. All 396 files hold only coded values, with no phone numbers,
UPI IDs or names (run `counterparty-check-20261224T100410Z-15b46ed`).

**Account-to-account payments are very rare.** 0.01% of transactions name another account as the
counterparty (same run). All of them are in the last file, `part_0396`.

**The last file is different.** Most of the accounts in it also have history in other files, so one
file does not always hold an account's whole history.

**Not read**

- `transaction_id`: not needed.
- `branch_pin`, and account columns M0 doesn't need.

## IBM AMLworld, HI-Small

| | |
|---|---|
| Source | https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml, version 8 |
| Real or synthetic | **Synthetic** |
| Licence shown | Community Data License Agreement, Sharing 1.0, checked 24 December 2026 |
| Allowed builds | The licence allows commercial use, but we don't ship weights trained on it: see `docs/amlworld-plan.md` |
| Location | `~/muleit-data/amlworld` |
| Downloaded | `HI-Small_Trans.csv` only, 476 MB, 24 December 2026. Its SHA-256 is in run `amlworld-days-20261224T145506Z-f990ba2` |

```bash
uv run python -m muleit.data.amlworld --data ~/muleit-data/amlworld
```

`load` skips the label column. 11-18 September are excluded as incomplete (same run). 59% of those payments are laundering (`amlworld-after-test-20261226T073129Z-1e6a37d`).

**Not downloaded:** `HI-Small_accounts.csv` (account and owner details, not needed), `HI-Small_Patterns.txt`
(lists laundering payments), and all Medium, Large and LI files.
