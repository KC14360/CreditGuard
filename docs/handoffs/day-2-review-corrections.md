# CreditGuard — Day 2 Review Corrections Handoff

- **Date:** 2026-12-29
- **Scope:** Cross-partition duplicate audit, `Time = 151328.0` boundary comparison, 8-day schedule reconciliation, and verification tests.
- **Model training / SQLite / frontend status:** **Not started** (no models trained, no DB created or seeded, no `frontend/` files modified, original dataset and existing chronological split unchanged).

---

## 1. Cross-Partition Duplicate Analysis (Critical)

Implemented reproducibly in [`src/creditguard/data/audit.py`](../../src/creditguard/data/audit.py) (`analyze_cross_partition_duplicates`) and emitted into Git-ignored `reports/split_summary.json` under `cross_partition_duplicate_analysis`.

Three column scopes were audited initially against the pre-review row-based split (`train=199,364`, `validation=42,721`, `test=42,722`) and re-verified after adopting **Alt A** (`train=199,364`, `validation=42,722`, `test=42,721`). Because the single moved row (`242085`) is neither an exact nor a non-time duplicate, all duplicate counts below are identical under both splits:

### A. Exact Duplicates (`Time` + `V1`–`V28` + `Amount` + `Class` — all 31 columns)
- **Total duplicate groups:** `773` (`1,854` rows participating; `1,081` extra duplicate rows)
- **Conflicting-label groups:** `0`
- **Cross-partition groups:** **`0`** (`0` unique rows crossing partitions, `0` fraud rows crossing partitions)

| Pair | Groups | Rows (A) | Rows (B) | Combined Rows | Fraud Rows | Conflicting-Label Groups |
|---|---:|---:|---:|---:|---:|---:|
| `train` / `validation` | `0` | `0` | `0` | `0` | `0` | `0` |
| `train` / `test` | `0` | `0` | `0` | `0` | `0` | `0` |
| `validation` / `test` | `0` | `0` | `0` | `0` | `0` | `0` |
| All three partitions | `0` | — | — | `0` | `0` | `0` |

**Within-partition exact duplicate breakdown:**

| Partition | Duplicate Groups | Rows in Groups | Extra Duplicate Rows (`keep="first"`) | Extra Fraud Dup Rows | Extra Legit Dup Rows | Total Fraud Rows in Groups |
|---|---:|---:|---:|---:|---:|---:|
| `train` | `540` | `1,256` | `716` | `18` | `698` | `30` |
| `validation` | `128` | `310` | `182` | `1` | `181` | `2` |
| `test` | `105` | `288` | `183` | `0` | `183` | `0` |
| **Total** | **`773`** | **`1,854`** | **`1,081`** | **`19`** | **`1,062`** | **`32`** |

### B. Feature-Identical WITH `Time` (`Time` + `V1`–`V28` + `Amount` — 30 columns)
- **Identical to Exact (A):** `773` total groups (`1,854` rows), **`0`** cross-partition groups, **`0`** conflicting-label groups.
- Because `train` (`[0.0, 132928.0]`), `validation` (`[132929.0, 151328.0]`), and `test` (`[151328.0, 172792.0]`) only share `Time = 151328.0` (and those 3 boundary rows are not duplicates), no `Time`-included duplicate can cross partitions.

### C. Feature-Identical WITHOUT `Time` (`V1`–`V28` + `Amount` — 29 columns)
> **Important finding for Day 3:** If models ignore `Time` (or heavily down-weight `Time`), identical feature vectors **do** repeat across partitions.

- **Total duplicate groups:** `5,149` (`14,293` rows participating)
- **Cross-partition groups:** **`1,335`**
- **Unique cross-partition rows (deduplicated):** **`4,171`** (`1,334` train, `1,406` validation, `1,431` test)
- **Cross-partition fraud rows:** **`0`** (all `4,171` cross-partition rows are `Class=0`)
- **Conflicting-label groups (entire dataset & cross-partition):** **`0`**

| Pair *(overlapping due to 187 3-way groups)* | Groups | Rows (A) | Rows (B) | Combined Rows | Fraud Rows | Conflicting-Label Groups |
|---|---:|---:|---:|---:|---:|---:|
| `train` / `validation` | `505` | `788` | `824` | `1,612` | `0` | `0` |
| `train` / `test` | `592` | `952` | `896` | `1,848` | `0` | `0` |
| `validation` / `test` | `612` | `995` | `942` | `1,937` | `0` | `0` |
| All three partitions | `187` | — | — | `1,226` | `0` | `0` |

**Top 10 `Amount` values among the `4,171` cross-partition non-time duplicate rows:** `1.98` (`919` rows), `1.00` (`498`), `0.89` (`423`), `1.29` (`305`), `9.99` (`249`), `0.76` (`212`), `0.99` (`184`), `1.79` (`171`), `15.00` (`117`), `8.99` (`82`). *(Because `V1`–`V28` are anonymized PCA features, no business/merchant meaning is attributed to these repeated legitimate rows.)*

### Approved Duplicate Benchmark Strategy (Adopted)
1. **Primary:** Train using the original training split (`199,364` rows) with duplicates retained.
2. **Secondary:** Train using a deduplicated training-only copy.
3. Compare both on the same untouched validation split (`42,722` rows).
4. **Never** deduplicate or modify validation or test data.
5. **Never** use `Class` to decide which duplicate to retain.
6. Report conflicting-label duplicate groups separately (`0` observed on current ULB data).
7. Select models and thresholds using validation only.
8. Evaluate the selected model once on the untouched test set (`42,721` rows).

*(Also recommended as an optional read-only diagnostic alongside primary untouched test evaluation: report a secondary diagnostic slice excluding the `896` test rows whose non-time features `(V1..V28, Amount)` appear in `train`.)*

---

## 2. Timestamp Boundary Analysis (`Time = 151328.0`)

Implemented reproducibly in [`src/creditguard/data/audit.py`](../../src/creditguard/data/audit.py) (`analyze_timestamp_boundaries`). **Existing split was not modified or replaced.**

### The Three Records at `Time = 151328.0`

| Original Row ID (0-based CSV) | `Time` (s) | `Amount` | `Class` | Existing Partition | Exact Duplicate? | Non-Time Feature Duplicate? |
|---:|---:|---:|---:|---|---|---|
| `242083` | `151328.0` | `1.98` | `0` | `validation` | `False` | `False` |
| `242084` | `151328.0` | `78.00` | `0` | `validation` | `False` | `False` |
| `242085` | `151328.0` | `41.95` | `0` | `test` | `False` | `False` |

All three records are legitimate (`Class=0`) and unique (no exact or non-time duplicates anywhere in the dataset). There is **no** timestamp tie at the `train` / `validation` boundary (`132928.0` vs `132929.0`).

### Side-by-Side Split Comparison

| Approach | Train Rows (Fraud / %) | Train `Time` (s) | Validation Rows (Fraud / %) | Validation `Time` (s) | Test Rows (Fraud / %) | Test `Time` (s) | Strict `val < test`? |
|---|---|---|---|---|---|---|---|
| **Existing: stable row-based 70/15/15** | `199,364` (`384` / `0.192613%`) | `0.0` – `132928.0` | `42,721` (`56` / `0.131083%`) | `132929.0` – `151328.0` | `42,722` (`52` / `0.121717%`) | `151328.0` – `172792.0` | No (`=`) |
| **Alt A: grouped → `validation` (`Time <= 151328.0`)** | `199,364` (`384` / `0.192613%`) | `0.0` – `132928.0` | `42,722` (`56` / `0.131080%`) | `132929.0` – `151328.0` | `42,721` (`52` / `0.121720%`) | `151329.0` – `172792.0` | **Yes** |
| **Alt B: grouped → `test` (`Time >= 151328.0`)** | `199,364` (`384` / `0.192613%`) | `0.0` – `132928.0` | `42,719` (`56` / `0.131089%`) | `132929.0` – `151327.0` | `42,724` (`52` / `0.121711%`) | `151328.0` – `172792.0` | **Yes** |

### Decision Adopted: Alt A (`group_boundary_timestamps=True`)
- Implemented as the default in [`src/creditguard/data/splitter.py`](../../src/creditguard/data/splitter.py) with strict verification (`strict_cross_train_val_ordered=True`, `strict_cross_val_test_ordered=True`).
- Verified final Alt A split on `data/raw/creditcard.csv`:
  - **Train:** `199,364` rows (`198,980` legit, `384` fraud, `0.192613%`), `Time` `[0.0, 132928.0]` s, row-ID SHA-256 `ae78b69fc24e9ae49c684f2776c4886c49eca2c6285056a9cd145e41c0fd106c`
  - **Validation:** `42,722` rows (`42,666` legit, `56` fraud, `0.131080%`), `Time` `[132929.0, 151328.0]` s, row-ID SHA-256 `1126b354a3a27002e1b6e1d58c099eca3c3414d8cb6f17896708a0ee687c5294`
  - **Test:** `42,721` rows (`42,669` legit, `52` fraud, `0.121720%`), `Time` `[151329.0, 172792.0]` s, row-ID SHA-256 `604ffd17dc0e55018d3b46a789f9b6729c1bcbddea979ec609fd52b5a3c03c73`
- Cross-partition duplicate counts are unchanged because row `242085` is neither an exact nor a non-time duplicate.
- Both `boundary_ties.train_validation_tied_time` and `boundary_ties.validation_test_tied_time` are now `False`.

---

## 3. Schedule Reconciliation

Updated all requested documents (plus `splitter.py`'s metadata string) to match the agreed 8-day schedule:
- **Day 2:** Dataset validation and EDA
- **Day 3:** Logistic Regression and Random Forest
- **Day 4:** Isolation Forest and combined risk engine
- **Day 5:** FastAPI and SQLite (**test-split-only SQLite seeding: `42,721` rows under adopted Alt A**)
- **Day 6:** Frontend integration
- **Day 7:** QA and security
- **Day 8:** Release and demo

Files reconciled:
- [`docs/06_8_day_poc_plan.md`](../06_8_day_poc_plan.md) — Updated Day 2–8 table and exit checks (`42,721` test rows seeded on Day 5).
- [`README.md`](../../README.md) — Added agreed schedule summary; aligned SQLite test-split seeding policy to **Day 5 (FastAPI and SQLite)** (`42,721` rows under Alt A).
- [`docs/dataset_manifest.md`](../dataset_manifest.md) — Updated SQLite seeding policy header/body to **Day 5 (FastAPI and SQLite)** (`42,721` rows under Alt A), recorded approved duplicate benchmark safeguards, and confirmed Day 2 does not seed SQLite.
- [`AGENTS.md`](../../AGENTS.md) — Updated chronological split rule to adopted Alt A (`199,364 / 42,722 / 42,721`), added approved duplicate benchmark strategy and `original_row_id` metadata contract, and aligned SQLite test-split seeding to **Day 5 (FastAPI and SQLite)** (`42,721` rows).
- [`src/creditguard/data/splitter.py`](../../src/creditguard/data/splitter.py) — Adopted Alt A (`group_boundary_timestamps=True`), added `approved_duplicate_benchmark_policy`, and updated `sqlite_demo_seeding_policy` to **Day 5 (FastAPI and SQLite)**.

### Day 3 Row Identity Contract (`original_row_id`)
- `split_chronologically` preserves the original 0-based CSV row ID as `pandas.DataFrame.index`.
- The Day 3+ ML pipeline **must** carry that index forward as metadata named **`original_row_id`**, exclude `original_row_id` (and `Class`) from all model feature matrices, and preserve `original_row_id` through predictions and evaluation outputs.

### Deferred Out-of-Scope Note (Frontend Untouched)
- `frontend/src/views/TransactionsView.tsx:150` (pre-existing Day 1 UI copy) still reads `"SQLite chronological test split (Day 3–4)"`. Left untouched per the Day 2 restriction ("Do not modify the frontend"); update during **Day 6 (Frontend integration)**.

No SQLite database was created or seeded.

---

## 4. Verification & Test Output

1. **TDD RED check:** `.venv/bin/pytest tests/test_data_validation.py -v` failed with `ImportError: cannot import name 'analyze_cross_partition_duplicates' from 'creditguard.data'` before `audit.py` was implemented.
2. **Full backend test suite + coverage (final post-Alt-A):** `.venv/bin/pytest -v --cov=creditguard.data --cov-report=term-missing`
   - Result: **`32 passed, 1 warning in 1.06s`** (pre-existing `StarletteDeprecationWarning` from `fastapi/testclient.py`)
   - Coverage:
     - `src/creditguard/data/__init__.py`: `100%`
     - `src/creditguard/data/audit.py`: `97%` (73 stmts, 2 missed — `train/val` tie branch when `tv_tied` is True)
     - `src/creditguard/data/eda.py`: `99%`
     - `src/creditguard/data/pipeline.py`: `100%`
     - `src/creditguard/data/splitter.py`: `96%` (137 stmts, 6 missed)
     - `src/creditguard/data/ulb_loader.py`: `99%`
     - **Total `creditguard.data`: `98%`** (535 stmts, 10 missed)
3. **Lint:** `.venv/bin/ruff check .` → **`All checks passed!`**
4. **Environment & smoke checks:** `scripts/check_environment.py` OK (`Python: 3.11.0`, `macOS-26.5.2-arm64-arm-64bit`); `python -m creditguard` → `creditguard: ok (version 0.1.0)`.
5. **Refreshed reports:** `.venv/bin/python scripts/run_day2_eda.py` → `train=199,364 (fraud=384), val=42,722 (fraud=56), test=42,721 (fraud=52)`, `Split verification passed: True`, `strict_cross_train_val_ordered: True`, `strict_cross_val_test_ordered: True`.
6. **Security, ignore & artifact checks:**
   - `data/raw/creditcard.csv` ignored by `.gitignore:43:*.csv`
   - `reports/data_validation.json`, `reports/eda_summary.json`, `reports/split_summary.json` ignored by `.gitignore:38:reports/**`
   - Forbidden artifact scan found only the Git-ignored `./data/raw/creditcard.csv` (zero `*.db`, `*.sqlite*`, `*.joblib`, `*.pkl`, `.env`)
   - Secret regex scan across `src/ scripts/ tests/ docs/ README.md AGENTS.md`: `No secret patterns detected.`
   - `0` frontend files modified, `0` models trained, `0` SQLite DBs created.

---

## 5. Git Review Status (Awaiting Approval Before Commit / Push)

- Safe tracked files staged explicitly by path (no `git add -A`, no excluded artifacts, **not committed, not pushed**).
- Awaiting explicit user approval of the reviewed diff before running `git commit` or `git push`.
