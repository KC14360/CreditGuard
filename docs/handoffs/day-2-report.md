# CreditGuard — Day 2 Handoff Report (Dataset Validation & EDA)

- **Date:** 2026-12-29
- **Scope completed:** Dataset ingestion, strict schema/data-quality validation, exploratory data analysis, verified chronological 70/15/15 split, documentation updates, and automated unit tests.
- **Model training / SQLite / frontend status:** **Not started** (no ML model trained, no scaler/resampler fit, no SQLite DB created or seeded, no frontend files modified).

---

## 1. Files Created / Modified

### Modified (tracked)
- [`src/creditguard/data/ulb_loader.py`](../../src/creditguard/data/ulb_loader.py) — Added `DatasetProvenance`, `compute_file_provenance`, non-boolean/strict numeric dtype validation, non-finite/fractional `Class` rejection, duplicate group/class/feature-only/conflicting-label metrics, `amount_zero_count`, `time_out_of_order_count`, and `unexpected_columns` reporting (backward-compatible with existing Day 1 API).
- [`src/creditguard/data/splitter.py`](../../src/creditguard/data/splitter.py) — Preserved original 0-based CSV row identity via `DataFrame.index` (removed `reset_index(drop=True)`), rejected non-unique source indices, added deterministic per-split row-id SHA-256 fingerprints, time-boundary tie detection, `verify_chronological_split`, and `build_split_summary`.
- [`src/creditguard/data/__init__.py`](../../src/creditguard/data/__init__.py) — Exported new Day 2 symbols.
- [`tests/test_data_validation.py`](../../tests/test_data_validation.py) — Added 9 new test functions covering empty CSV/directory paths, boolean & fractional `Class`, non-numeric columns, negative `Time`, extra-column warnings, duplicate groups & conflicting labels, original row identity preservation, duplicate-index rejection, time-boundary ties, reproducibility, EDA summary, provenance hashing, and pipeline report output/missing-file handling.
- [`docs/dataset_manifest.md`](../dataset_manifest.md) — Updated with actual provenance, observed schema/dtypes, validation results, chronological split counts, class distributions, and boundary-tie note.
- [`README.md`](../../README.md) — Updated status to Day 2 complete; corrected inconsistency so it states model training begins on **Day 3**, not Day 2; final reconciled SQLite test-split seeding note specifies **`42,721` rows** under Alt A on **Day 5 (FastAPI and SQLite)**.

### Created (tracked)
- [`src/creditguard/data/eda.py`](../../src/creditguard/data/eda.py) — Read-only EDA summary generator (overview, class imbalance, `Amount` overall/by-class/bands, `Time` 6-hour & 1-hour elapsed bins, 30-feature summaries + class-conditional SMD, descriptive Pearson correlations).
- [`src/creditguard/data/pipeline.py`](../../src/creditguard/data/pipeline.py) — Orchestrates Day 2 validation, EDA, split verification, and JSON report writing (`allow_nan=False`).
- [`scripts/run_day2_eda.py`](../../scripts/run_day2_eda.py) — CLI runner using `get_settings()`.
- [`docs/data_dictionary.md`](../data_dictionary.md) — 31-column dictionary with observed dtypes, constraints, measured statistics, and explicit PCA anonymization notice.
- [`docs/data_quality_report.md`](../data_quality_report.md) — Narrative data-quality, duplicate, imbalance, distribution, correlation, and split verification report.
- [`docs/handoffs/day-2-report.md`](day-2-report.md) — This handoff report.

### Generated locally (Git-ignored under `reports/`)
- `reports/data_validation.json`
- `reports/eda_summary.json`
- `reports/split_summary.json`

---

## 2. Dataset Provenance

- **Dataset:** Public ULB Credit Card Fraud Detection (`creditcard.csv`, European cardholders, September 2013)
- **Attribution & license:** Machine Learning Group (MLG) – Université Libre de Bruxelles (ULB); see [`DATA_NOTICE.md`](../../DATA_NOTICE.md) (separate from CreditGuard's MIT code license)
- **Local path (Git-ignored):** `data/raw/creditcard.csv`
- **File exists:** Yes
- **Size:** `150,828,752` bytes
- **SHA-256:** `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`
- **Raw file mutated:** No

---

## 3. Actual Dataset Statistics

- **Total records:** `284,807`
- **Total columns:** `31` (`Time`, `V1`–`V28`, `Amount` as `float64`; `Class` as `int64`)
- **Legitimate (`Class=0`):** `284,315` (`99.827251%`)
- **Fraud (`Class=1`):** `492` (`0.172749%`)
- **Class imbalance ratio (legit : fraud):** `577.876 : 1` (~1 fraud per `578.876` transactions)
- **`Amount`:** min `0.00`, p25 `5.60`, median `22.00`, mean `88.3496`, std `250.1201`, p75 `77.165`, p95 `365.00`, p99 `1,017.97`, p99.9 `3,000.00`, max `25,691.16`, skewness `16.9777`
  - `Class=0`: median `22.00`, mean `88.2910`, max `25,691.16`
  - `Class=1`: median `9.25`, mean `122.2113`, max `2,125.87`
  - Zero-amount rows: `1,825` (`0.6408%`), of which `27` are fraud (`1.4795%`)
- **`Time` (elapsed seconds, no calendar timestamp):** `0.0` to `172,792.0` s (`47.9978` hours), `124,592` unique timestamps, max `36` transactions per elapsed second, monotonically increasing (`0` out-of-order transitions)
- **Top descriptive correlations with `Class`:** positive `V11` (`+0.1549`), `V4` (`+0.1334`), `V2` (`+0.0913`); negative `V17` (`-0.3265`), `V14` (`-0.3025`), `V12` (`-0.2606`), `V10` (`-0.2169`), `V16` (`-0.1965`)

---

## 4. Validation Results

- **Overall verdict (`strict_quality=True`):** **`passed_with_warnings`**
- **Required columns (31/31):** Pass
- **Unexpected extra columns:** `0`
- **Prohibited sensitive columns:** `0`
- **Numeric non-boolean dtypes:** Pass
- **Missing / infinite values:** `0` / `0`
- **Invalid `Class` labels:** `0`
- **Negative `Amount` / `Time` values:** `0` / `0`
- **Exact duplicate rows (`keep="first"`):** `1,081` (`19` fraud, `1,062` legitimate) — **warning emitted; retained explicitly without silent dropping**
- **Total rows in exact duplicate groups (`keep=False`):** `1,854`
- **Feature-only duplicates (`keep="first"`):** `1,081`
- **Conflicting-label feature-duplicate groups:** `0`

---

> **Updated post-review:** See [`day-2-review-corrections.md`](day-2-review-corrections.md) for the cross-partition duplicate audit, adopted **Alt A** strict timestamp split (`199,364 / 42,722 / 42,721`), approved duplicate benchmark strategy, and reconciled 8-day schedule (SQLite test-split-only seeding on **Day 5**).

## 5. Split Sizes & Class Distributions (Original Pre-Review Row-Based Split)

Method: `split_chronologically` (stable mergesort on `Time`, no random shuffling, no preprocessing/resampling, original 0-based CSV row index preserved).

| Partition | Rows | Actual Share | `Time` Range (s) | `Time` Range (h) | Legitimate | Fraud | Fraud % | Row-ID SHA-256 |
|---|---:|---:|---|---|---:|---:|---:|---|
| Train | `199,364` | `0.699997` | `0.0` – `132,928.0` | `0.0000` – `36.9244` | `198,980` | `384` | `0.192613%` | `ae78b69fc24e9ae49c684f2776c4886c49eca2c6285056a9cd145e41c0fd106c` |
| Validation | `42,721` | `0.150000` | `132,929.0` – `151,328.0` | `36.9247` – `42.0356` | `42,665` | `56` | `0.131083%` | `cdd6feb521d4390326d300fe7a53837a36b15c5ee1191c2e956b7018ffed1f3a` |
| Test | `42,722` | `0.150003` | `151,328.0` – `172,792.0` | `42.0356` – `47.9978` | `42,670` | `52` | `0.121717%` | `d65ee5ae1cbfb6ff0810c6fbc9e43f5713b45246cd48edc6472898d8e077a1b2` |

- **Verification checks:** `all_checks_passed = true` (`0` overlap across all pairs, union matches all `284,807` source row IDs, `Time` monotonic within and across partitions, original row identity preserved, fraud count conserved `384 + 56 + 52 = 492`).
- **Boundary tie finding:** Train/validation has no tie (`132,928.0` vs `132,929.0`). Validation/test shares `Time = 151,328.0` s (`3` rows at that exact timestamp; stable mergesort preserves original CSV order).

---

## 6. Commands Executed & Actual Results

1. `.venv/bin/pytest -v` (baseline Day 1): `19 passed, 1 warning in 2.74s`
2. `.venv/bin/ruff check .` (baseline Day 1): `All checks passed!`
3. `.venv/bin/pytest tests/test_data_validation.py -v` (TDD RED): failed with `ImportError: cannot import name 'build_split_summary' from 'creditguard.data'` (expected before implementation).
4. `.venv/bin/pytest -v` (post-implementation, pre-fix): `1 failed, 27 passed` (boundary tie fixture set `Time=100.0` which sorted earlier than the 70/15 boundary; fixed test fixture to copy `df.loc[13, "Time"]`).
5. `.venv/bin/ruff check .` (pre-wrap): 2 `E501` line-length errors in `src/creditguard/data/eda.py` lines 303 & 305 (wrapped cleanly).
6. `.venv/bin/ruff check . && .venv/bin/python scripts/run_day2_eda.py`: `All checks passed!`, pipeline validated `284,807` rows, `Split verification passed: True`, wrote 3 JSON reports to `reports/`.
7. `.venv/bin/pytest -v --cov=creditguard.data --cov-report=term-missing`: **`28 passed, 1 warning in 0.91s`**
   - `src/creditguard/data/__init__.py`: `100%`
   - `src/creditguard/data/eda.py`: `99%`
   - `src/creditguard/data/pipeline.py`: `100%`
   - `src/creditguard/data/splitter.py`: `95%`
   - `src/creditguard/data/ulb_loader.py`: `99%`
   - **Total `creditguard.data` coverage: `98%`** (441 statements, 8 missed)
8. `.venv/bin/ruff check .`: `All checks passed!`
9. `.venv/bin/python scripts/check_environment.py`: `Python: 3.11.0`, `Platform: macOS-26.5.2-arm64-arm-64bit`, `Environment version check: OK`
10. `.venv/bin/python -m creditguard`: `creditguard: ok (version 0.1.0)`

---

## 7. Failures & Unresolved Issues

- **Schedule reconciliation:** `docs/06_8_day_poc_plan.md`, `README.md`, `docs/dataset_manifest.md`, `AGENTS.md`, and `src/creditguard/data/splitter.py` were reconciled during post-review corrections to the agreed Day 2–8 schedule (SQLite test-split-only seeding on **Day 5: FastAPI and SQLite**, `42,721` rows under Alt A).
- **Timestamp tie resolved (Alt A adopted):** Post-review corrections adopted Alt A (`group_boundary_timestamps=True`), moving row `242085` (`Time = 151,328.0` s, `Class = 0`) into validation to enforce strict `max(validation.Time) < min(test.Time)` (`199,364` train / `42,722` validation / `42,721` test).
- **Minor pre-existing warning:** `StarletteDeprecationWarning` from `fastapi/testclient.py` regarding `httpx` vs `httpx2` (unchanged from Day 1).
- **`src/creditguard/__main__.py` banner:** Still prints `"Milestone 1 scaffold is ready. No model has been trained yet."` (cosmetic; untouched as out of Day 2 scope).

---

## 8. Security & Git Checks

- **`git check-ignore -v` verified:**
  - `data/raw/creditcard.csv` → ignored by `.gitignore:43:*.csv`
  - `reports/data_validation.json` → ignored by `.gitignore:38:reports/**`
  - `reports/eda_summary.json` → ignored by `.gitignore:38:reports/**`
  - `reports/split_summary.json` → ignored by `.gitignore:38:reports/**`
- **Forbidden artifact scan:** `0` matches for `*.db`, `*.sqlite*`, `*.joblib`, `*.pkl`, or `.env` (outside `.git/`, `.venv/`, `frontend/node_modules/`).
- **Frontend untouched:** Confirmed via `git status --short` (no `frontend/` files modified or created).
- **Sensitive data check:** `0` prohibited payment/PII columns in `data/raw/creditcard.csv`; no raw transaction rows written to tracked docs.
- **Git push status:** **Not committed and not pushed** — awaiting user review and approval.

---

## 9. Recommended Day 3 Starting Point (Reconciled with Alt A)

1. Create the Day 3 supervised ML pipeline (`src/creditguard/ml/` + `scripts/train_pipeline.py`) consuming `load_ulb_dataset` and `split_chronologically` (default Alt A: `199,364` train / `42,722` validation / `42,721` test; strict `max(train.Time) < min(validation.Time)` and `max(validation.Time) < min(test.Time)`).
2. **Row identity contract (`original_row_id`):** Extract `DataFrame.index` (original 0-based CSV row ID preserved by `split_chronologically`) into metadata named `original_row_id`. Exclude `original_row_id` (and `Class`) from all model features, and preserve `original_row_id` through predictions and evaluation outputs.
3. Fit all preprocessing (`StandardScaler` / `RobustScaler` on `Time` and `Amount`, keeping `Class` and `original_row_id` strictly excluded) **on the train split only** (`199,364` rows).
4. **Day 3 models:** Train `LogisticRegression` and `RandomForestClassifier` (with `IsolationForest` and combined triage engine scheduled for **Day 4**). Apply the approved duplicate benchmark strategy: primary run on original train (`199,364` rows, duplicates retained); secondary run on deduplicated train-only copy (never using `Class` to pick retained rows); compare both on the untouched validation split (`42,722` rows); report conflicting-label groups separately; never deduplicate or modify validation/test.
5. Select models and thresholds **on the validation split only** (`42,722` rows), and evaluate the selected model once on the untouched chronological test split (`42,721` rows).
6. Add explicit zero-leakage tests verifying scalers/models never see validation, test, `Class`, or `original_row_id`.
7. Do not seed SQLite until **Day 5 (FastAPI and SQLite)** — test split only (`42,721` rows under Alt A).
