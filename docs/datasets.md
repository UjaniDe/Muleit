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

**Checked before use:** `counterparty_id`. A sample of 20 files held only coded values, with no phone
numbers, UPI IDs or names (run `counterparty-check-20261224T082753Z-b126f54`).

**Not read**

- `transaction_id`: not needed.
- `branch_pin`, and account columns M0 doesn't need.
