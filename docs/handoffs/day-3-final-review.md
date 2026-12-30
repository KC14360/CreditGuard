# CreditGuard — Day 3 Final Review Handoff

- **Date:** 2026-12-30
- **Repository:** `https://github.com/KC14360/CreditGuard`
- **Baseline commit reviewed:** `b775fed` (`feat(ml): implement Day 3 supervised fraud classification pipeline`)
- **Metric source of truth:** [`docs/model_evaluation.md`](../model_evaluation.md) (no new model training or test-set tuning performed during cleanup)
- **Scope:** Final Day 3 review summary, robustness hardening recap, documentation cleanup (`README.md` + this report), and verification. **Day 4 has not started.**

---

## 1. Day 3 Completion Summary

- Implemented `src/creditguard/ml/` (`features.py`, `models.py`, `evaluation.py`, `artifacts.py`, `pipeline.py`, `__init__.py`) and CLI runner `scripts/train_pipeline.py`.
- Reused the Day 2 Alt A chronological split (`199,364` train / `42,722` validation / `42,721` test) with strict temporal separation (`max(train.Time) < min(val.Time)` and `max(val.Time) < min(test.Time)`).
- Enforced zero-leakage contracts: `Class` excluded as target only; `original_row_id` (from `DataFrame.index`) excluded as metadata only; preprocessing (`StandardScaler`) fitted on training data only; training-only feature deduplication (`keep="first"`, zero `Class` peeking).
- Trained and compared **Logistic Regression** (`class_weight="balanced"`) and **Random Forest** (`class_weight="balanced_subsample"`) on both `original` (`199,364` rows, `384` fraud) and `deduplicated` (`198,648` rows, `366` fraud; `716` removed, `0` conflicting-label groups) training splits.
- Selected model, training variant, and operating threshold strictly on validation data; evaluated once on the untouched chronological test split; saved versioned `joblib` artifact and JSON reports in Git-ignored `models/` and `reports/`.

---

## 2. Artifact & Inference Validation Improvements

Added during final code review (included in commit `b775fed`):

- **Shared validation helpers** (`src/creditguard/ml/evaluation.py`):
  - `VALID_SCORE_TYPES` restricting valid score labels to `uncalibrated_class_weighted_score`.
  - `validate_threshold()` rejecting booleans (`bool`, `np.bool_`), non-numeric values, `NaN`, `±inf`, and values outside strictly `(0, 1)`.
  - `validate_score_array()` enforcing non-empty 1-D finite numeric (non-boolean) arrays strictly in `[0, 1]`.
  - Reused in `compute_binary_metrics()` and `build_predictions_frame()` (with length and `score_type` validation).
- **Strict artifact persistence & reload validation** (`src/creditguard/ml/artifacts.py`):
  - Shared `_validate_feature_sequence()`, `_validate_artifact_metadata()`, and `_validate_fitted_pipeline()` across `save_model_artifact()`, `load_model_artifact()`, and `predict_with_artifact()`.
  - Confirms loaded payload is a `dict` containing `pipeline` and `metadata`; `metadata` is a `dict` with all `REQUIRED_METADATA_KEYS`; `pipeline` is a non-empty `sklearn.pipeline.Pipeline` with every non-passthrough step passing `check_is_fitted`; `feature_names` and `feature_order` are non-empty `list`/`tuple` sequences of unique non-empty strings free of `Class`/`original_row_id` and match exactly; `selected_threshold` is finite and strictly in `(0, 1)`; `score_type` is in `VALID_SCORE_TYPES`.
  - Documented `joblib` trusted-artifact security note (never load arbitrary user-supplied `joblib` files).
- **Inference threshold & score validation** (`predict_with_artifact()`):
  - Uses metadata `selected_threshold` by default and validates any explicit override threshold.
  - Rejects `Class`/`original_row_id` entering features, enforces exact saved feature order, preserves `original_row_id`, and validates emitted scores before returning predictions.

---

## 3. Regression Tests Added

Added in `tests/test_ml_pipeline.py` (total backend suite: `84` tests):

- **Artifact validation:** non-dict / missing-key payloads, non-dict metadata, missing required metadata keys, mismatched/string/empty/duplicate/forbidden/non-string feature schemas, invalid threshold metadata (`0`, `0.0`, `1`, `1.0`, `-0.25`, `1.5`, `NaN`, `inf`, `-inf`, `True`, `"0.5"`, `None`), invalid `score_type`, non-`Pipeline` object, unfitted `RandomForestClassifier`, and fitted classifier paired with an unfitted `StandardScaler`.
- **Inference validation:** valid default & custom threshold overrides, invalid thresholds (`0`, `0.0`, `1`, `1.0`, `-0.01`, `1.01`, `NaN`, `inf`, `-inf`, `True`) on both `predict_with_artifact` and `build_predictions_frame`, non-finite and out-of-range scores (`NaN`, `inf`, `-inf`, `-0.01`, `1.01`) on both `build_predictions_frame` and `predict_with_artifact` (via `_BadScoreClassifier`), length mismatch, and invalid `score_type`.
- **Preserved guarantees:** target exclusion, `original_row_id` exclusion, feature-order consistency, training-only `StandardScaler` fitting, disjoint partitions, training-only deduplication without `Class` peeking, LR & RF determinism, `ConvergenceWarning` capture, validation-only threshold selection, metric reproducibility, and artifact round-trip serialization/reload.

---

## 4. Model Selection & Final Test Metrics

All metrics below are taken directly from [`docs/model_evaluation.md`](../model_evaluation.md).

### Validation Comparison (`42,722` rows, `56` fraud, `0.131080%`)

| Model | Variant | Val Thr | AP (PR-AUC) | ROC-AUC | Precision | Recall | F1 | FP | FN |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | `original` | `0.995`* | `0.839355` | `0.982762` | `0.597403` | `0.821429` | `0.691729` | `31` | `10` |
| Logistic Regression | `deduplicated` | `0.995`* | `0.839228` | `0.982758` | `0.589744` | `0.821429` | `0.686567` | `32` | `10` |
| **Random Forest (Selected)** | **`original`** | **`0.30`** | **`0.871906`** | **`0.978501`** | **`1.000000`** | **`0.785714`** | **`0.880000`** | **`0`** | **`12`** |
| Random Forest | `deduplicated` | `0.35` | `0.870876` | `0.977836` | `1.000000` | `0.785714` | `0.880000` | `0` | `12` |

*\*See Section 5 for the Logistic Regression `0.995` upper-boundary threshold-grid note.*

- **Selected model:** `random_forest` (`Random Forest (balanced_subsample)`), training variant **`original`** (`199,364` rows, `384` fraud).
- **Selected threshold (validation only):** **`0.30`** (max validation F1 with recall → low-FP → higher-threshold tie-break).

### Final Untouched Test Evaluation (`42,721` rows, `52` fraud, `0.121720%`, frozen threshold `0.30`)

| Metric | Value |
|---|---:|
| Average Precision (PR-AUC) | **`0.778132`** |
| ROC-AUC (secondary) | **`0.936066`** |
| Precision | **`0.847826`** |
| Recall | **`0.750000`** |
| F1-score | **`0.795918`** |
| Predicted positives (alert rate) | **`46` (`0.1077%`)** |
| Confusion matrix (`TN / FP / FN / TP`) | **`42,662 / 7 / 13 / 39`** |
| Accuracy *(context only — not primary)* | `0.999532` |

- **Read-only non-time duplicate diagnostic slice (`41,825` rows excluding `896` overlapping legitimate rows):** AP `0.778135`, ROC-AUC `0.935961`, Precision `0.847826`, Recall `0.750000`, F1 `0.795918`, `FP=7`, `FN=13`.
- **Duplicate experiment summary:** Deduplicating the training split lowered validation AP slightly on both models (`LR: -0.000127`, `RF: -0.001030`), so `original` was retained.

---

## 5. Logistic Regression Threshold-Grid Limitation

- Threshold optimization ran strictly on **validation data only** over the configured `27`-point grid (`0.01` to `0.995`).
- Logistic Regression selected **`0.995`**, which is the **upper boundary** of the configured threshold grid (its validation F1 was still increasing because `class_weight="balanced"` shifts raw scores upward — mean score `0.063221` vs prevalence `0.001311`, `48.23×`).
- Therefore, `0.995` is the **best threshold among the evaluated grid values, not necessarily the global optimum**.
- The selected Random Forest model and threshold (`0.30`) and final test metrics remain unchanged; no test-set tuning was performed.

---

## 6. Verification Results

Verified at commit `b775fed` (and re-run during documentation cleanup — see cleanup response for live timestamps):

- **Pytest:** `.venv/bin/pytest -q` → `84 passed, 1 warning in 2.96s` (pre-existing `StarletteDeprecationWarning` from `fastapi/testclient.py`).
- **Ruff:** `.venv/bin/ruff check .` → `All checks passed!`.
- **Diff check:** `git diff --check` → clean (no whitespace issues or conflict markers).
- **Artifact & hygiene checks:** Local `data/raw/creditcard.csv`, `models/`, and `reports/` remain Git-ignored and excluded from commits; no `.env` files, credentials, or SQLite databases appear in tracked or unstaged changes.

---

## 7. Remaining Limitations

1. **Uncalibrated scores:** Both class-weighted models emit **uncalibrated model scores**, not calibrated fraud probabilities (`is_calibrated_probability = false`). Random Forest's active bins (`≥ 0.30`) are under-confident despite low aggregate ECE (`0.000884` validation / `0.000674` test).
2. **LR threshold-grid ceiling:** As noted in Section 5, a finer upper-tail sweep (e.g., `0.995`–`0.9999`) or a dedicated calibration split would be needed to locate Logistic Regression's true peak F1.
3. **Temporal generalization gap:** Random Forest AP dropped from `0.871906` (validation) to `0.778132` (test), and precision dropped from `1.000000` to `0.847826`, reflecting temporal shift and small fraud counts (`56` validation / `52` test frauds).
4. **Static anonymized benchmark:** ULB covers ~48 hours of September 2013 transactions with anonymized PCA features (`V1`–`V28`); results do not extrapolate directly to live production payments.
5. **Pre-existing minor notes:** Pre-existing `StarletteDeprecationWarning` in `fastapi/testclient.py` (from Day 1); `IsolationForest`, composite triage scoring, SQLite test-split seeding, and frontend integration remain scheduled for Days 4–6.
