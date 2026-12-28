# Dataset Manifest & Provenance

## Expected Local Dataset

- **Dataset:** Public ULB Credit Card Fraud Detection (`creditcard.csv`)
- **Expected local path:** `data/raw/creditcard.csv` (Git-ignored)
- **Attribution & licensing:** See [`../DATA_NOTICE.md`](../DATA_NOTICE.md). The ULB dataset is **not** covered by CreditGuard's MIT code license.
- **Current repository status:** Not bundled and not yet downloaded locally. Do **not** commit this file to Git.

## Schema Contract (31 Columns)

| Column | Type | Meaning | Constraints |
|---|---|---|---|
| `Time` | float | Seconds elapsed from the first transaction in the dataset (not a calendar timestamp) | Required, numeric, finite, non-null, `>= 0` |
| `V1`–`V28` | float | Anonymized PCA-transformed components (real-world semantics unavailable) | Required, numeric, finite, non-null |
| `Amount` | float | Benchmark transaction amount (do not assume currency beyond source docs) | Required, numeric, finite, non-null, `>= 0` |
| `Class` | int | Binary benchmark ground-truth label (`0` = legitimate, `1` = fraud) | Required, integer values strictly in `{0, 1}` |

## Prohibited Fields

The loader explicitly rejects files containing sensitive payment/PII columns such as `pan`, `cvv`, `cvc`, `pin`, `track_data`, `card_number`, `password`, `secret`, `ssn`, `account_number`, or `iban` (case-insensitive).

## Quality Checks Performed by `creditguard.data.ulb_loader`

1. Verifies file exists; otherwise raises `DatasetNotFoundError` with setup instructions.
2. Rejects empty files and prohibited sensitive column names.
3. Confirms all 31 required columns are present.
4. Validates numeric dtypes and checks for nulls and infinite values.
5. Confirms `Class` contains only `{0, 1}` and `Time`/`Amount` are non-negative.
6. Reports exact row count, duplicate row count, fraud count, legitimate count, prevalence, min/max `Time`, min/max `Amount`, and whether rows are already sorted by `Time`.
7. Never mutates the raw source CSV.

## Splitting & Demo Database Seeding Policy

- **Chronological split:** Sort deterministically by `Time` using stable mergesort, then partition into:
  - Train: **70%** (model fitting, scaler fitting, Isolation Forest fitting, train reference distributions)
  - Validation: **15%** (threshold/weight selection and model comparison)
  - Test: **15%** (untouched final evaluation)
- **SQLite demo database rule:** Seed **only** the untouched chronological **test split** (~42,721 rows for the full 284,807-row ULB dataset, subject to actual dataset size and split boundaries).
  - Train and validation rows must **never** be inserted into the demo investigation database.
  - `Class` is stored strictly as ground-truth evaluation metadata, never as a model input.
  - No model, threshold, or risk weight may be tuned on test-split observations.

## Note on Unit-Test Fixtures

Unit tests in `tests/test_data_validation.py` construct tiny in-memory synthetic DataFrames solely to verify schema checks, error handling, and split invariants. Those fixtures are **never** used to claim model performance.
