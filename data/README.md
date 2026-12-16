# Data

Market data is **not** committed to this repository. It is downloaded from Yahoo Finance via the
unofficial `yfinance` library and recreated with:

```bash
python scripts/download_data.py
```

- `raw/` — one file per ticker exactly as downloaded, plus a metadata file (download time,
  parameters, library versions, SHA-256 hash per file).
- `processed/` — cleaned prices, returns, targets and features (Parquet).

Because `auto_adjust=True` back-adjusts history when new dividends are paid, a later download
can differ slightly from an earlier one. The stored hashes make such differences visible.
