# 0002: Reading Parquet files

**Decision.** Use PyArrow. Load the two small tables, and stream transactions in batches.

Python can't read Parquet by itself, and the full transaction table is too large for 8 GB of memory.
PyArrow reads only the columns asked for, so personal columns are never loaded.

**Rejected: DuckDB.** It is better at grouping and joining hundreds of millions of rows, but M0
doesn't need that. Reconsider it in M1 if PyArrow is measured to be too slow.
