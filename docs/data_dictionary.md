# ULB Credit Card Fraud Detection — Data Dictionary

> **Honesty notice:** `V1`–`V28` are anonymized PCA-transformed numerical components published by ULB. Their real-world meanings (merchant, customer, location, device, etc.) are unavailable and must **never** be fabricated. `Time` is elapsed seconds from the first transaction (not a calendar timestamp). `Amount` is reported without assuming currency beyond source documentation.

## Source & Schema Summary

- **Dataset:** Public ULB Credit Card Fraud Detection (`creditcard.csv`, local Git-ignored path `data/raw/creditcard.csv`)
- **Rows:** `284,807`
- **Columns:** `31` (`30` numeric features + `1` binary target label)
- **File Size:** `150,828,752` bytes
- **SHA-256:** `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`
- **Attribution & License:** See [`../DATA_NOTICE.md`](../DATA_NOTICE.md) (not covered by CreditGuard's MIT code license).

## Column Definitions & Observed Statistics

All statistics below were measured directly from `data/raw/creditcard.csv` via `scripts/run_day2_eda.py` (`reports/eda_summary.json`, Git-ignored).

| Column | Role | Dtype | Constraints | Observed Min | Observed Max | Mean | Std | Median | Nulls | Description |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `Time` | Feature | `float64` | Required, finite, `>= 0` | `0.0000` | `172792.0000` | `94813.8596` | `47488.1460` | `84692.0000` | `0` | Elapsed seconds since the first transaction in the dataset (`47.9978` hours total span). Not a calendar timestamp. |
| `V1` | Feature (PCA) | `float64` | Required, finite | `-56.4075` | `2.4549` | `0.0000` | `1.9587` | `0.0181` | `0` | Anonymized PCA component 1 (real-world meaning unavailable). |
| `V2` | Feature (PCA) | `float64` | Required, finite | `-72.7157` | `22.0577` | `0.0000` | `1.6513` | `0.0655` | `0` | Anonymized PCA component 2 (real-world meaning unavailable). |
| `V3` | Feature (PCA) | `float64` | Required, finite | `-48.3256` | `9.3826` | `-0.0000` | `1.5163` | `0.1798` | `0` | Anonymized PCA component 3 (real-world meaning unavailable). |
| `V4` | Feature (PCA) | `float64` | Required, finite | `-5.6832` | `16.8753` | `0.0000` | `1.4159` | `-0.0198` | `0` | Anonymized PCA component 4 (real-world meaning unavailable). |
| `V5` | Feature (PCA) | `float64` | Required, finite | `-113.7433` | `34.8017` | `0.0000` | `1.3802` | `-0.0543` | `0` | Anonymized PCA component 5 (real-world meaning unavailable). |
| `V6` | Feature (PCA) | `float64` | Required, finite | `-26.1605` | `73.3016` | `0.0000` | `1.3323` | `-0.2742` | `0` | Anonymized PCA component 6 (real-world meaning unavailable). |
| `V7` | Feature (PCA) | `float64` | Required, finite | `-43.5572` | `120.5895` | `-0.0000` | `1.2371` | `0.0401` | `0` | Anonymized PCA component 7 (real-world meaning unavailable). |
| `V8` | Feature (PCA) | `float64` | Required, finite | `-73.2167` | `20.0072` | `0.0000` | `1.1944` | `0.0224` | `0` | Anonymized PCA component 8 (real-world meaning unavailable). |
| `V9` | Feature (PCA) | `float64` | Required, finite | `-13.4341` | `15.5950` | `-0.0000` | `1.0986` | `-0.0514` | `0` | Anonymized PCA component 9 (real-world meaning unavailable). |
| `V10` | Feature (PCA) | `float64` | Required, finite | `-24.5883` | `23.7451` | `0.0000` | `1.0888` | `-0.0929` | `0` | Anonymized PCA component 10 (real-world meaning unavailable). |
| `V11` | Feature (PCA) | `float64` | Required, finite | `-4.7975` | `12.0189` | `0.0000` | `1.0207` | `-0.0328` | `0` | Anonymized PCA component 11 (real-world meaning unavailable). |
| `V12` | Feature (PCA) | `float64` | Required, finite | `-18.6837` | `7.8484` | `-0.0000` | `0.9992` | `0.1400` | `0` | Anonymized PCA component 12 (real-world meaning unavailable). |
| `V13` | Feature (PCA) | `float64` | Required, finite | `-5.7919` | `7.1269` | `0.0000` | `0.9953` | `-0.0136` | `0` | Anonymized PCA component 13 (real-world meaning unavailable). |
| `V14` | Feature (PCA) | `float64` | Required, finite | `-19.2143` | `10.5268` | `0.0000` | `0.9586` | `0.0506` | `0` | Anonymized PCA component 14 (real-world meaning unavailable). |
| `V15` | Feature (PCA) | `float64` | Required, finite | `-4.4989` | `8.8777` | `0.0000` | `0.9153` | `0.0481` | `0` | Anonymized PCA component 15 (real-world meaning unavailable). |
| `V16` | Feature (PCA) | `float64` | Required, finite | `-14.1299` | `17.3151` | `0.0000` | `0.8763` | `0.0664` | `0` | Anonymized PCA component 16 (real-world meaning unavailable). |
| `V17` | Feature (PCA) | `float64` | Required, finite | `-25.1628` | `9.2535` | `-0.0000` | `0.8493` | `-0.0657` | `0` | Anonymized PCA component 17 (real-world meaning unavailable). |
| `V18` | Feature (PCA) | `float64` | Required, finite | `-9.4987` | `5.0411` | `0.0000` | `0.8382` | `-0.0036` | `0` | Anonymized PCA component 18 (real-world meaning unavailable). |
| `V19` | Feature (PCA) | `float64` | Required, finite | `-7.2135` | `5.5920` | `0.0000` | `0.8140` | `0.0037` | `0` | Anonymized PCA component 19 (real-world meaning unavailable). |
| `V20` | Feature (PCA) | `float64` | Required, finite | `-54.4977` | `39.4209` | `0.0000` | `0.7709` | `-0.0625` | `0` | Anonymized PCA component 20 (real-world meaning unavailable). |
| `V21` | Feature (PCA) | `float64` | Required, finite | `-34.8304` | `27.2028` | `0.0000` | `0.7345` | `-0.0295` | `0` | Anonymized PCA component 21 (real-world meaning unavailable). |
| `V22` | Feature (PCA) | `float64` | Required, finite | `-10.9331` | `10.5031` | `-0.0000` | `0.7257` | `0.0068` | `0` | Anonymized PCA component 22 (real-world meaning unavailable). |
| `V23` | Feature (PCA) | `float64` | Required, finite | `-44.8077` | `22.5284` | `0.0000` | `0.6245` | `-0.0112` | `0` | Anonymized PCA component 23 (real-world meaning unavailable). |
| `V24` | Feature (PCA) | `float64` | Required, finite | `-2.8366` | `4.5845` | `0.0000` | `0.6056` | `0.0410` | `0` | Anonymized PCA component 24 (real-world meaning unavailable). |
| `V25` | Feature (PCA) | `float64` | Required, finite | `-10.2954` | `7.5196` | `0.0000` | `0.5213` | `0.0166` | `0` | Anonymized PCA component 25 (real-world meaning unavailable). |
| `V26` | Feature (PCA) | `float64` | Required, finite | `-2.6046` | `3.5173` | `0.0000` | `0.4822` | `-0.0521` | `0` | Anonymized PCA component 26 (real-world meaning unavailable). |
| `V27` | Feature (PCA) | `float64` | Required, finite | `-22.5657` | `31.6122` | `-0.0000` | `0.4036` | `0.0013` | `0` | Anonymized PCA component 27 (real-world meaning unavailable). |
| `V28` | Feature (PCA) | `float64` | Required, finite | `-15.4301` | `33.8478` | `-0.0000` | `0.3301` | `0.0112` | `0` | Anonymized PCA component 28 (real-world meaning unavailable). |
| `Amount` | Feature | `float64` | Required, finite, `>= 0` | `0.0000` | `25691.1600` | `88.3496` | `250.1201` | `22.0000` | `0` | Benchmark transaction amount (currency not assumed beyond source docs). |
| `Class` | Target metadata | `int64` | Required, strictly `{0, 1}` (non-boolean) | `0` | `1` | `0.001727` | — | `0` | `0` | Benchmark ground-truth label (`0` = legitimate: `284,315`, `1` = fraud: `492`). Never used as a model input. |

## Row Identity Policy

The raw CSV does not contain a transaction ID column. CreditGuard's splitter preserves the **0-based CSV row index** (`pandas.DataFrame.index`) through chronological sorting and partitioning so every split row maps unambiguously back to its source record.

**Day 3+ ML pipeline contract:** Extract `DataFrame.index` as metadata named **`original_row_id`**, exclude `original_row_id` (and `Class`) from all model feature matrices, and preserve `original_row_id` through predictions and evaluation outputs.

## Prohibited Fields (Rejected at Load Time)

`creditguard.data.ulb_loader` rejects any CSV containing case-insensitive matches for: `pan`, `card_number`, `cardnumber`, `primary_account_number`, `cvv`, `cvc`, `cvv2`, `pin`, `track_data`, `track1`, `track2`, `password`, `passwd`, `secret`, `api_key`, `ssn`, `account_number`, `iban`.
