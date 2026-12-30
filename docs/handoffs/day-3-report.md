# CreditGuard — Day 3 Handoff Report (Supervised Fraud Classification)

- **Date:** 2026-12-30
- **Scope completed:** Day 3 supervised modeling (`LogisticRegression` and `RandomForestClassifier`), approved duplicate-handling benchmark, validation-only threshold tuning, separate calibration assessment, versioned `joblib` artifact persistence, leakage/unit tests, JSON reports, and documentation.
- **Out-of-scope untouched:** **No** changes to `src/creditguard/data/`, `src/creditguard/api/`, `frontend/`, or SQLite. **No** `IsolationForest` or combined risk score implemented (scheduled for **Day 4**).

---

## 1. Files Created / Modified

- **Existing tracked files modified:** **`0`** (`git diff --stat` empty).

### Created (tracked once approved & committed)
- [`src/creditguard/ml/__init__.py`](../../src/creditguard/ml/__init__.py) — Public package exports.
- [`src/creditguard/ml/features.py`](../../src/creditguard/ml/features.py) — Strict feature/target/`original_row_id` separation, prohibited-column guard, and training-only feature deduplication (`keep="first"`, zero `Class` peeking) with conflicting-label reporting.
- [`src/creditguard/ml/models.py`](../../src/creditguard/ml/models.py) — Model A (`LogisticRegression` in `StandardScaler` `Pipeline`) and Model B (`RandomForestClassifier` in `Pipeline`), plus `fit_model_with_warning_capture` capturing `ConvergenceWarning`.
- [`src/creditguard/ml/evaluation.py`](../../src/creditguard/ml/evaluation.py) — Imbalanced binary metrics, deterministic validation-only threshold sweep/selection, calibration diagnostics (Brier, log loss, ECE, reliability bins), read-only non-time duplicate diagnostic slice, and `original_row_id`-preserving prediction frame builder.
- [`src/creditguard/ml/artifacts.py`](../../src/creditguard/ml/artifacts.py) — Versioned `joblib` save/load helpers with schema metadata validation and `predict_with_artifact`.
- [`src/creditguard/ml/pipeline.py`](../../src/creditguard/ml/pipeline.py) — End-to-end Day 3 orchestration reusing Day 2 Alt A split (`199,364 / 42,722 / 42,721`), enforcing disjoint `original_row_id`, running the 2×2 model × duplicate benchmark on validation only, evaluating the selected model once on untouched test, and writing strict JSON reports (`allow_nan=False`).
- [`scripts/train_pipeline.py`](../../scripts/train_pipeline.py) — CLI entrypoint consuming `get_settings()`.
- [`tests/test_ml_pipeline.py`](../../tests/test_ml_pipeline.py) — Unit/integration/regression tests covering target & `original_row_id` exclusion, feature order consistency, scaler fit-on-train-only, disjoint partitions, LR & RF determinism, duplicate experiment without `Class` peeking, `ConvergenceWarning` capture, validation-only threshold selection & metric reproducibility, strict artifact validation (structure, metadata dict, missing keys, feature schema, threshold metadata, score type, unfitted/invalid pipeline), inference threshold & score validation, and end-to-end synthetic pipeline run.
- [`docs/model_evaluation.md`](../model_evaluation.md) — Full evaluation narrative, threshold sweep, calibration bins, duplicate experiment deltas, and limitations.
- [`docs/handoffs/day-3-report.md`](day-3-report.md) — This handoff report.

### Generated locally (Git-ignored)
- `models/supervised_v1.0.0_random_forest_original.joblib` (`4.9M`, ignored by `.gitignore:40:*.joblib`)
- `models/supervised_v1.0.0_manifest.json` (`3.3K`, ignored by `.gitignore:36:models/**`)
- `reports/day3_model_comparison.json` (`63K`, ignored by `.gitignore:38:reports/**`)
- `reports/day3_evaluation_summary.json` (`22K`, ignored by `.gitignore:38:reports/**`)
- `reports/day3_duplicate_experiment.json` (`3.3K`, ignored by `.gitignore:38:reports/**`)

---

## 2. Model Configurations

Both models consume the exact same 30 ordered features (`Time`, `V1`–`V28`, `Amount`) and exact same Day 2 Alt A chronological partitions (`data/raw/creditcard.csv`, SHA-256 `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`).

| Model | Pipeline Steps | Key Hyperparameters | Imbalance Handling |
|---|---|---|---|
| **Model A: Logistic Regression** | `StandardScaler` → `LogisticRegression` | `C=1.0`, `solver="lbfgs"`, `max_iter=1000`, `tol=0.0001`, `fit_intercept=True`, `random_state=42` | `class_weight="balanced"` |
| **Model B: Random Forest** | `RandomForestClassifier` | `n_estimators=200`, `max_depth=16`, `min_samples_leaf=2`, `min_samples_split=2`, `max_features="sqrt"`, `criterion="gini"`, `bootstrap=True`, `random_state=42`, `n_jobs=-1` | `class_weight="balanced_subsample"` |

- **Convergence warnings:** `0` across all 4 runs. Logistic Regression converged in `37` iterations (`original`) and `34` iterations (`deduplicated`).

---

## 3. Duplicate Experiment Methodology & Results

Follows the approved Day 2 duplicate policy:
- **Primary (`original`):** Training split retained unchanged (`199,364` rows, `384` fraud).
- **Secondary (`deduplicated`):** Separate copy of the training split deduplicated strictly on the 30 feature columns (`keep="first"`, `used_class_for_retention=False`), yielding `198,648` rows (`366` fraud). Removed `716` duplicate rows (`18` fraud, `698` legitimate); `1,256` rows participated in training feature-duplicate groups.
- **Conflicting-label duplicate groups:** `0` (in both the training split and full dataset).
- **Validation & test modified:** `False`.
- **Validation deltas (`deduplicated` minus `original`):**
  - Logistic Regression: Δ AP `-0.000127`, Δ F1 `-0.005162`, Δ ROC-AUC `-0.000004`, FP `31 → 32`, FN `10 → 10`.
  - Random Forest: Δ AP `-0.001030`, Δ F1 `0.000000`, Δ ROC-AUC `-0.000665`, FP `0 → 0`, FN `12 → 12`.
- **Selected variant (validation only):** **`original`**.

---

## 4. Actual Validation Metrics (Validation Only — `42,722` rows, `56` fraud, `0.131080%`)

### At Validation-Selected Threshold (Max Validation F1)

| Model | Variant | Train Rows (Fraud) | Fit Time (s) | Conv. Warn (`n_iter`) | Val Thr | AP (PR-AUC) | ROC-AUC | Precision | Recall | F1 | Pred. Pos | FP | FN | TP | TN |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | `original` | `199,364` (`384`) | `0.3983` | `0` (`[37]`) | `0.995`* | `0.839355` | `0.982762` | `0.597403` | `0.821429` | `0.691729` | `77` | `31` | `10` | `46` | `42,635` |
| Logistic Regression | `deduplicated` | `198,648` (`366`) | `0.3621` | `0` (`[34]`) | `0.995`* | `0.839228` | `0.982758` | `0.589744` | `0.821429` | `0.686567` | `78` | `32` | `10` | `46` | `42,634` |
| **Random Forest (Selected)** | **`original`** | **`199,364` (`384`)** | **`22.1309`** | **`0` (n/a)** | **`0.30`** | **`0.871906`** | **`0.978501`** | **`1.000000`** | **`0.785714`** | **`0.880000`** | **`44`** | **`0`** | **`12`** | **`44`** | **`42,666`** |
| Random Forest | `deduplicated` | `198,648` (`366`) | `21.0382` | `0` (n/a) | `0.35` | `0.870876` | `0.977836` | `1.000000` | `0.785714` | `0.880000` | `44` | `0` | `12` | `44` | `42,666` |

*\*LR reached the upper boundary (`0.995`) of the configured validation-only `27`-point threshold grid; therefore `0.995` is the best threshold among the evaluated grid values, not necessarily the global optimum. The selected Random Forest model and threshold (`0.30`) and final test metrics remain unchanged.*

### At Reference Threshold `0.50` (Validation Only)
- LR `original`: P `0.053007`, R `0.928571`, F1 `0.100289`, Pred. Pos `981`, FP `929`, FN `4`
- LR `deduplicated`: P `0.050831`, R `0.928571`, F1 `0.096386`, Pred. Pos `1,023`, FP `971`, FN `4`
- RF `original`: P `1.000000`, R `0.714286`, F1 `0.833333`, Pred. Pos `40`, FP `0`, FN `16`
- RF `deduplicated`: P `1.000000`, R `0.732143`, F1 `0.845361`, Pred. Pos `41`, FP `0`, FN `15`

---

## 5. Selected Model & Threshold Rationale

- **Selected model:** `random_forest` (`Random Forest (balanced_subsample)`), training variant: **`original`** (`199,364` rows).
- **Primary selection metric:** Validation Average Precision (PR-AUC): `0.871906` vs `0.839355` (`+0.032551` over LR `original`) and `0.870876` (`+0.001030` over RF `deduplicated`).
- **Selected threshold:** **`0.30`** (frozen on validation only, maximizing validation F1 with deterministic tie-breaking: recall → lower FP → higher threshold; tied with `0.25` at `F1=0.88`, `P=1.0`, `R=0.785714`, `FP=0`, `FN=12`).
- **Precision/recall trade-off:** Lowering from `0.50` to `0.30` recovered `4` additional frauds on validation (`FN: 16 → 12`) with `0` additional false positives. The `recall >= 0.80` validation reference sits at threshold `0.20` (`P=0.957447`, `R=0.803571`, `FP=2`, `FN=11`).

---

## 6. Final Untouched Test Metrics (`42,721` rows, `52` fraud, `0.121720%`)

Evaluated **once** with the frozen validation-selected model and threshold (`0.30`):

- **AP (PR-AUC):** `0.778132` · **ROC-AUC (secondary):** `0.936066`
- **Precision:** `0.847826` · **Recall:** `0.750000` · **F1:** `0.795918`
- **Predicted positives:** `46` (`0.1077%` alert rate)
- **Confusion matrix:** `TN=42,662`, `FP=7`, `FN=13`, `TP=39`
- **Accuracy *(context only — not primary)*:** `0.999532`
- **Read-only `0.50` reference *(not used for selection)*:** P `0.972973`, R `0.692308`, F1 `0.808989`, `FP=1`, `FN=16`, `TP=36`.
- **Read-only non-time duplicate diagnostic slice (`41,825` rows excluding `896` overlapping legitimate rows):** AP `0.778135`, ROC-AUC `0.935961`, P `0.847826`, R `0.750000`, F1 `0.795918`, `FP=7`, `FN=13`.
- **Test calibration diagnostics (uncalibrated scores):** Brier `0.000408`, log loss `0.003980`, ECE `0.000674`, mean score `0.001517` vs prevalence `0.001217` (`1.25×`). Active score bins remain under-confident (`[0.6, 0.9)` is `33/33` fraud).

Full bin-by-bin calibration tables are in [`../model_evaluation.md`](../model_evaluation.md).

---

## 7. Data-Leakage Checks Performed

- `Class` excluded from `X` (target only) and `original_row_id` excluded from `X` (metadata only from `DataFrame.index`), enforced by assertions in `extract_features_and_metadata`.
- Exact 30-column feature order (`Time`, `V1`–`V28`, `Amount`) preserved and validated during both training and `predict_with_artifact`.
- Disjoint `original_row_id` partitions verified in both pipeline runtime assertions and `day3_evaluation_summary.json` (`train_val_row_id_disjoint`, `train_test_row_id_disjoint`, `val_test_row_id_disjoint` = `True`).
- `StandardScaler` inside the Logistic Regression `Pipeline` fitted strictly on the training split only (verified by unit test injecting `1,000,000` / `5,000,000` outliers in validation/test).
- Duplicate removal applied only to a copy of the training split using feature columns only (`used_class_for_retention = False`).
- Model, variant, and threshold locked on validation only before scoring the test set once (`test_used_for_selection_or_tuning = False`).

---

## 8. Test, Lint, Pipeline, Reload & Schema Verification Outputs

1. **TDD RED check:** `.venv/bin/pytest tests/test_ml_pipeline.py -v` → `ModuleNotFoundError: No module named 'creditguard.ml'` (expected before implementation).
2. **Backend pytest suite + coverage (final post-review):** `.venv/bin/pytest -v --cov=creditguard.ml --cov-report=term-missing` (pre-wrap) and `.venv/bin/pytest -q` (final post-wrap)
   - Result: **`84 passed, 1 warning in 2.96s`** (pre-existing `StarletteDeprecationWarning` from `fastapi/testclient.py`)
   - Coverage: `creditguard.ml` **`95%`** (`__init__.py` `100%`, `artifacts.py` `95%`, `evaluation.py` `95%`, `features.py` `89%`, `models.py` `97%`, `pipeline.py` `99%`).
3. **Ruff lint check:** `.venv/bin/ruff check .` → **`All checks passed!`**
4. **Day 3 training pipeline:** `.venv/bin/python scripts/train_pipeline.py` → exit code `0` (`52s`; selected model, threshold, and test metrics unchanged).
5. **Model artifact reload & full test-split schema inference smoke test (with strengthened validators):**
   - Artifact: `models/supervised_v1.0.0_random_forest_original.joblib` (`4.9M`) + `models/supervised_v1.0.0_manifest.json` (`3.3K`)
   - Output: `Saved artifact reload + inference OK: rows= 42721 flagged= 46 thr= 0.3` (columns: `['original_row_id', 'raw_score', 'flagged', 'score_type']`).
6. **Strict JSON & cross-report schema checks:** `parse_constant` rejecting `NaN`/`Infinity`, cross-checking `model_version`, `selected_threshold`, `feature_order`, provenance SHA-256, leakage flags, and `is_calibrated_probability == False` across all 3 reports and the manifest → **`Strict JSON & cross-report schema checks: ALL PASSED`**.
7. **Git-ignore & forbidden-file checks:** All 5 files under `models/` and `reports/` verified ignored by `.gitignore`; `git ls-files -co --exclude-standard` matched zero `*.csv`, `*.db`, `*.sqlite*`, `*.joblib`, `*.pkl`, or `.env` files (`no_forbidden_unignored_files`).

---

## 9. Known Limitations & Unresolved Issues

1. **Uncalibrated scores:** Both class-weighted models produce uncalibrated scores (`is_calibrated_probability = false`), not calibrated fraud probabilities. LR's mean score is `48.23×` base rate; RF's active bins `≥ 0.30` are under-confident despite low aggregate ECE.
2. **Logistic Regression threshold ceiling:** Fixed validation-only `27`-point grid ended at `0.995`, where LR F1 was still rising; `0.995` is the best threshold among the evaluated grid values, not necessarily the global optimum. A finer upper-tail sweep or calibration split would better characterize LR's peak F1 in future work.
3. **Temporal generalization gap:** RF AP dropped from `0.871906` (validation) to `0.778132` (test), and precision dropped from `1.000000` to `0.847826`, reflecting temporal shift and small fraud counts (`56` val / `52` test frauds).
4. **Static single-dataset POC:** ULB covers ~48 hours of September 2013 anonymized PCA data; results do not generalize directly to live payment traffic.
5. **Minor library notes:** Scikit-learn `1.9.1` reports `"penalty": "deprecated"` in `LogisticRegression.get_params()` introspection (no warning emitted, converged cleanly); pre-existing `StarletteDeprecationWarning` in `fastapi/testclient.py` remains unchanged from Day 1.

---

## 10. Git Status & Staged / Unstaged Changes

- **Staged changes:** None (`0` files staged).
- **Modified tracked files:** None (`git diff --stat` empty).
- **Untracked new Day 3 files (`git status --short`):**
  - `?? docs/handoffs/day-3-report.md`
  - `?? docs/model_evaluation.md`
  - `?? scripts/train_pipeline.py`
  - `?? src/creditguard/ml/`
  - `?? tests/test_ml_pipeline.py`
- **Commit / push status:** **Not committed and not pushed** — stopped awaiting review and explicit approval before committing or starting Day 4.
