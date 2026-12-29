# Data Quality & EDA Report — Day 2 (ULB Dataset)

> **Scope note:** This report documents dataset validation, exploratory statistics, and chronological split verification performed on Day 2. **No machine learning model was trained, no scaler/resampler was fit, and no SQLite database was seeded.**

## 1. Provenance & Validation Verdict

| Check | Result |
|---|---|
| Local path (Git-ignored) | `data/raw/creditcard.csv` |
| File size | `150,828,752` bytes |
| SHA-256 | `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89` |
| Overall status (`strict_quality=True`) | **`passed_with_warnings`** (only warning: exact duplicate rows reported explicitly) |
| Total records / columns | `284,807` rows / `31` columns |
| Required columns present | `31 / 31` (`True`) |
| Unexpected extra columns | `0` (`[]`) |
| Prohibited sensitive columns | `0` (`[]`) |
| Numeric non-boolean dtypes | `True` (`Time`, `V1`–`V28`, `Amount` = `float64`; `Class` = `int64`) |
| Missing values (NaN/null) | `0` |
| Infinite values (`±inf`) | `0` |
| Invalid `Class` labels (outside `{0, 1}`) | `0` |
| Negative `Amount` values | `0` |
| Negative `Time` values | `0` |
| Monotonically increasing `Time` | `True` (`0` out-of-order transitions) |

## 2. Duplicate Record Analysis

| Metric | Count | Notes |
|---|---:|---|
| Exact duplicate rows (`keep="first"`) | `1,081` | `19` with `Class=1` (fraud), `1,062` with `Class=0` (legitimate) |
| Total rows in exact duplicate groups (`keep=False`) | `1,854` | Rows sharing an exact 31-column match with at least one other row |
| Feature-only duplicate rows (`keep="first"`) | `1,081` | Matches exact duplicate count |
| Conflicting-label feature-duplicate groups | `0` | No identical feature vector carries both `Class=0` and `Class=1` |

**Day 2 policy:** Exact duplicates are **reported explicitly and retained** in the raw validation & chronological split rather than silently dropped. Day 3 model training should evaluate sensitivity to duplicate handling explicitly if desired (keeping test-split accounting transparent and never leaking across partitions).

## 3. Class Imbalance

| Class | Count | Share (%) |
|---|---:|---:|
| `0` (Legitimate) | `284,315` | `99.827251%` |
| `1` (Fraud) | `492` | `0.172749%` |
| **Total** | **`284,807`** | **`100.000000%`** |

- **Imbalance ratio (legit : fraud):** `577.876 : 1`
- **Frequency:** ~1 fraudulent record per `578.876` transactions.
- **Implication for Day 3:** Accuracy is uninformative on this dataset. Evaluation must emphasize PR-AUC (Average Precision), precision/recall at explicit thresholds, confusion matrices, and operational alert volume.

## 4. `Amount` Distribution

| Subset | Count | Min | p25 | Median | Mean | Std | p75 | p95 | p99 | p99.9 | Max | Skewness |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Overall | `284,807` | `0.00` | `5.60` | `22.00` | `88.35` | `250.12` | `77.165` | `365.00` | `1,017.97` | `3,000.00` | `25,691.16` | `16.978` |
| `Class=0` | `284,315` | `0.00` | `5.65` | `22.00` | `88.29` | `250.11` | `77.05` | `364.41` | `1,016.97` | `3,000.00` | `25,691.16` | `17.003` |
| `Class=1` | `492` | `0.00` | `1.00` | `9.25` | `122.21` | `256.68` | `105.89` | `640.91` | `1,357.43` | `1,970.62` | `2,125.87` | `3.754` |

- **Zero-amount transactions:** `1,825` (`0.6408%` of all rows), including `27` fraud rows (`1.4795%` fraud rate — notably above the `0.1727%` dataset base rate).
- **Amount bands:**

| Band | Total Count | Share (%) | Fraud Count | Fraud Rate (%) |
|---|---:|---:|---:|---:|
| `0` | `1,825` | `0.6408%` | `27` | `1.4795%` |
| `(0, 10]` | `98,439` | `34.5634%` | `222` | `0.2255%` |
| `(10, 50]` | `90,781` | `31.8746%` | `57` | `0.0628%` |
| `(50, 100]` | `37,254` | `13.0804%` | `56` | `0.1503%` |
| `(100, 500]` | `47,366` | `16.6309%` | `95` | `0.2006%` |
| `(500, 1000]` | `6,202` | `2.1776%` | `26` | `0.4192%` |
| `> 1000` | `2,940` | `1.0323%` | `9` | `0.3061%` |

## 5. `Time` Distribution (Elapsed Seconds — No Calendar Assumption)

- **Range:** `0.0` to `172,792.0` seconds (`47.9978` hours)
- **Unique timestamps:** `124,592` (max `36` transactions sharing a single elapsed second)
- **6-hour elapsed windows:**

| Window | Total Count | Fraud Count | Fraud Rate (%) |
|---|---:|---:|---:|
| `[0, 6)h` | `12,340` | `55` | `0.4457%` |
| `[6, 12)h` | `35,061` | `91` | `0.2595%` |
| `[12, 18)h` | `46,850` | `71` | `0.1515%` |
| `[18, 24)h` | `50,535` | `64` | `0.1266%` |
| `[24, 30)h` | `11,594` | `69` | `0.5951%` |
| `[30, 36)h` | `35,851` | `27` | `0.0753%` |
| `[36, 42)h` | `49,585` | `63` | `0.1271%` |
| `[42, 48)h` | `42,991` | `52` | `0.1210%` |

Fraud prevalence varies noticeably over the two ~24-hour cycles (`0.0753%` to `0.5951%` across 6-hour windows), reinforcing why chronological splitting is essential instead of random shuffling. Full 1-hour bins are available in `reports/eda_summary.json` (Git-ignored).

## 6. Exploratory Feature Correlations & Separation

Descriptive Pearson correlations on the full dataset (for EDA only — no feature selection or model fitting performed):

- **Top positive correlations with `Class`:** `V11` (`+0.1549`), `V4` (`+0.1334`), `V2` (`+0.0913`), `V21` (`+0.0404`), `V19` (`+0.0348`)
- **Top negative correlations with `Class`:** `V17` (`-0.3265`), `V14` (`-0.3025`), `V12` (`-0.2606`), `V10` (`-0.2169`), `V16` (`-0.1965`)
- **Largest absolute standardized mean differences (`Class=1` vs `Class=0`):** `V14` (`-2.2591`), `V4` (`+2.0133`), `V11` (`+1.8822`), `V12` (`-1.8670`), `V10` (`-1.6061`), `V16` (`-1.4824`)
- **Top pairwise feature correlations:** `(V2, Amount)` `-0.5314`, `(Time, V3)` `-0.4196`, `(V7, Amount)` `+0.3973`, `(V5, Amount)` `-0.3864`, `(V20, Amount)` `+0.3394`

*(PCA components `V1`–`V28` remain anonymized; no real-world meaning is attributed to them.)*

## 7. Chronological 70 / 15 / 15 Split Verification (Alt A Adopted)

Split method: `split_chronologically` (stable mergesort on `Time`, `group_boundary_timestamps=True` / Alt A, no random shuffling, no preprocessing/resampling, original 0-based CSV index preserved).

| Partition | Rows | Actual Share | Positional Range | `Time` Range (s) | `Time` Range (h) | Legitimate | Fraud | Fraud % | Row-ID SHA-256 (prefix) |
|---|---:|---:|---|---|---|---:|---:|---:|---|
| Train | `199,364` | `69.9997%` | `[0, 199364)` | `0.0` – `132,928.0` | `0.0000` – `36.9244` | `198,980` | `384` | `0.192613%` | `ae78b69fc24e9ae4...` |
| Validation | `42,722` | `15.0003%` | `[199364, 242086)` | `132,929.0` – `151,328.0` | `36.9247` – `42.0356` | `42,666` | `56` | `0.131080%` | `1126b354a3a27002...` |
| Test | `42,721` | `15.0000%` | `[242086, 284807)` | `151,329.0` – `172,792.0` | `42.0358` – `47.9978` | `42,669` | `52` | `0.121720%` | `604ffd17dc0e5501...` |

### Split Integrity Checks
- Overlap (`train ∩ val`, `train ∩ test`, `val ∩ test`): `0`, `0`, `0`
- Union equals source index (`284,807` rows): `True`
- `Time` monotonic within every partition and **strictly separated** across boundaries (`132,928.0 < 132,929.0` and `151,328.0 < 151,329.0`): `True`
- Original row identity preserved identically to source DataFrame: `True`
- Fraud label count conserved (`384 + 56 + 52 = 492`): `True`
- **Boundary tie note:** Alt A moved row `242085` (`Time = 151,328.0` s, `Amount = 41.95`, `Class = 0`) from test to validation so all three records at `151,328.0` s reside in validation (`0` boundary ties remain).
- See [`handoffs/day-2-review-corrections.md`](handoffs/day-2-review-corrections.md) for the full cross-partition duplicate audit and approved duplicate benchmark safeguards.
