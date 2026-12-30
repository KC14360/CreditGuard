# Supervised Model Evaluation — Day 3 (ULB Benchmark)

> **Terminology & Governance Notice:** All outputs from class-weighted Logistic Regression (`class_weight="balanced"`) and Random Forest (`class_weight="balanced_subsample"`) are **uncalibrated model scores**, **not** calibrated fraud probabilities. CreditGuard generates **human-review triage recommendations only** and never automatically approves, declines, or blocks payments. Anonymized PCA components (`V1`–`V28`) have no attributed real-world meanings.

---

## 1. Experiment Setup & Provenance

| Property | Value |
|---|---|
| Model version | `day3-supervised-1.0.0` |
| Dataset path (Git-ignored) | `data/raw/creditcard.csv` (`150,828,752` bytes) |
| Dataset SHA-256 | `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89` |
| Split strategy | Day 2 Alt A (`split_chronologically(..., group_boundary_timestamps=True)`) |
| Partitions | Train `199,364` (`384` fraud, `0.192613%`) · Val `42,722` (`56` fraud, `0.131080%`) · Test `42,721` (`52` fraud, `0.121720%`) |
| Time separation (elapsed seconds) | Train `[0.0, 132928.0]` < Val `[132929.0, 151328.0]` < Test `[151329.0, 172792.0]` |
| Permitted features (`30`) | `Time`, `V1`–`V28`, `Amount` (canonical order preserved in artifact) |
| Excluded from features | `Class` (target only), `original_row_id` (metadata only, preserved from `DataFrame.index`) |
| Selection basis | **Validation only** (primary metric: Average Precision / PR-AUC; tie-breakers: F1, lower FP, prefer `original` variant) |
| Test split usage | **Evaluated once** with frozen validation-selected model & threshold (`0` tuning or selection on test) |
| Environment | Python `3.11.0`, NumPy `2.4.6`, Pandas `3.1.2`, scikit-learn `1.9.1`, Joblib `1.6.0` |

### Zero-Leakage Checks Executed
- `Class` and `original_row_id` excluded from `X` via `extract_features_and_metadata` assertions.
- Disjoint `original_row_id` sets across train, validation, and test (`verification_all_passed = true`).
- `StandardScaler` inside the Logistic Regression `Pipeline` fitted strictly on the training split only (verified by unit test with extreme validation/test outliers).
- Deduplication performed strictly on a copy of the training split using feature columns only (`keep="first"`, never inspecting `Class`). Validation and test splits were never modified.

---

## 2. Candidate Model Comparison (Validation Set Only — `42,722` rows, `56` fraud, `0.131080%`)

Accuracy is **not** used as the primary metric because predicting all legitimate yields `99.8689%` on validation and `99.8783%` on test.

### At Validation-Selected Operating Threshold (Max Validation F1)

| Model | Training Variant | Train Rows (Fraud) | Fit Time (s) | Conv. Warnings (`n_iter`) | Val Thr | AP (PR-AUC) | ROC-AUC | Precision | Recall | F1 | Pred. Pos (Alert Rate) | FP | FN | TP | TN |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| Logistic Regression | `original` | `199,364` (`384`) | `0.3983` | `0` (`[37]`) | `0.995`* | `0.839355` | `0.982762` | `0.597403` | `0.821429` | `0.691729` | `77` (`0.1802%`) | `31` | `10` | `46` | `42,635` |
| Logistic Regression | `deduplicated` | `198,648` (`366`) | `0.3621` | `0` (`[34]`) | `0.995`* | `0.839228` | `0.982758` | `0.589744` | `0.821429` | `0.686567` | `78` (`0.1826%`) | `32` | `10` | `46` | `42,634` |
| **Random Forest (Selected)** | **`original`** | **`199,364` (`384`)** | **`22.1309`** | **`0` (n/a)** | **`0.30`** | **`0.871906`** | **`0.978501`** | **`1.000000`** | **`0.785714`** | **`0.880000`** | **`44` (`0.1030%`)** | **`0`** | **`12`** | **`44`** | **`42,666`** |
| Random Forest | `deduplicated` | `198,648` (`366`) | `21.0382` | `0` (n/a) | `0.35` | `0.870876` | `0.977836` | `1.000000` | `0.785714` | `0.880000` | `44` (`0.1030%`) | `0` | `12` | `44` | `42,666` |

*\*Note on Logistic Regression threshold grid:* Threshold optimization was performed strictly on validation data only (`27`-point grid from `0.01` to `0.995`). The selected Logistic Regression threshold (`0.995`) reached the **upper boundary** of the configured threshold grid; therefore it is the **best threshold among the evaluated grid values, not necessarily the global optimum** (F1 was still rising at `0.995` because `class_weight="balanced"` shifts raw scores upward; see Section 5). The selected Random Forest threshold (`0.30`) remains based on the existing validation-only procedure, and the final test metrics remain unchanged. No test-set tuning was performed.

### Reference Comparison at Default Threshold `0.50` (Validation Only)

| Model | Variant | Precision | Recall | F1 | Pred. Pos | FP | FN |
|---|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | `original` | `0.053007` | `0.928571` | `0.100289` | `981` | `929` | `4` |
| Logistic Regression | `deduplicated` | `0.050831` | `0.928571` | `0.096386` | `1,023` | `971` | `4` |
| Random Forest | `original` | `1.000000` | `0.714286` | `0.833333` | `40` | `0` | `16` |
| Random Forest | `deduplicated` | `1.000000` | `0.732143` | `0.845361` | `41` | `0` | `15` |

### Selection Rationale
- **Winner:** `random_forest` trained on the **`original`** training split (`199,364` rows, duplicates retained).
- Random Forest outperformed Logistic Regression on the primary imbalanced metric **validation AP** (`0.871906` vs `0.839355`, `+0.032551`) and on **validation F1** (`0.880000` vs `0.691729`, `+0.188271`), while generating substantially fewer false positives (`0` vs `31`) at ~`0.103%` alert volume.
- Note that Logistic Regression achieved slightly higher **secondary** ROC-AUC (`0.982762` vs `0.978501`), reflecting strong ranking across the full negative population, but produced far more high-score false positives in the extreme top tail where analyst triage occurs.

---

## 3. Duplicate-Handling Experiment (Approved Day 2 Policy)

| Metric | Value |
|---|---:|
| Training split rows (`original`) | `199,364` (`384` fraud) |
| Training split rows (`deduplicated`, feature columns only, `keep="first"`) | `198,648` (`366` fraud) |
| Duplicate rows removed from training copy | `716` (`18` fraud, `698` legitimate) |
| Training rows participating in feature-duplicate groups | `1,256` |
| Conflicting-label duplicate groups (training split & full dataset) | `0` |
| `Class` used to decide which duplicate to retain? | **`False`** |
| Validation / test modified or deduplicated? | **`False`** |

### Validation Delta (`deduplicated` minus `original`)

| Model | AP (`orig` → `dedup`) | Δ AP | F1 (`orig` → `dedup`) | Δ F1 | ROC-AUC (`orig` → `dedup`) | Δ ROC-AUC | FP (`orig` → `dedup`) | FN (`orig` → `dedup`) |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression | `0.839355` → `0.839228` | `-0.000127` | `0.691729` → `0.686567` | `-0.005162` | `0.982762` → `0.982758` | `-0.000004` | `31` → `32` | `10` → `10` |
| Random Forest | `0.871906` → `0.870876` | `-0.001030` | `0.880000` → `0.880000` | `0.000000` | `0.978501` → `0.977836` | `-0.000665` | `0` → `0` | `12` → `12` |

**Finding:** On both models, deduplicating the training split slightly decreased validation Average Precision (`-0.000127` for LR, `-0.001030` for RF). Accordingly, the approved primary **`original`** training split was retained for the final model.

---

## 4. Threshold Trade-Off (Selected Model — Validation Only)

Selected criterion: **maximize validation F1-score** (ties favor higher recall, then fewer false positives, then a higher threshold). Selected threshold: **`0.30`** (tied with `0.25` at `F1 = 0.88`, `P = 1.0`, `R = 0.785714`, `FP = 0`, `FN = 12`; tie-break chose `0.30`).

| Threshold | Precision | Recall | F1 | Predicted Positives | Alert Rate (%) | FP | FN | TP |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.05` | `0.396825` | `0.892857` | `0.549451` | `126` | `0.2949%` | `76` | `6` | `50` |
| `0.10` | `0.796610` | `0.839286` | `0.817391` | `59` | `0.1381%` | `12` | `9` | `47` |
| `0.15` | `0.851852` | `0.821429` | `0.836364` | `54` | `0.1264%` | `8` | `10` | `46` |
| `0.20` *(Recall ≥ 0.80 ref)* | `0.957447` | `0.803571` | `0.873786` | `47` | `0.1100%` | `2` | `11` | `45` |
| `0.25` | `1.000000` | `0.785714` | `0.880000` | `44` | `0.1030%` | `0` | `12` | `44` |
| **`0.30` (Selected)** | **`1.000000`** | **`0.785714`** | **`0.880000`** | **`44`** | **`0.1030%`** | **`0`** | **`12`** | **`44`** |
| `0.40` | `1.000000` | `0.750000` | `0.857143` | `42` | `0.0983%` | `0` | `14` | `42` |
| `0.50` | `1.000000` | `0.714286` | `0.833333` | `40` | `0.0936%` | `0` | `16` | `40` |
| `0.60` | `1.000000` | `0.678571` | `0.808511` | `38` | `0.0889%` | `0` | `18` | `38` |

**Trade-off summary:** Moving from `0.50` to `0.30` recovered `4` additional frauds on validation (`FN: 16 → 12`) with zero added false positives. Lowering further to `0.20` captures `1` more fraud (`45/56`) at the cost of `2` false positives. All threshold decisions were frozen **before** inspecting the test set.

---

## 5. Calibration Assessment (Uncalibrated Scores)

Raw `predict_proba` outputs are **NOT calibrated fraud probabilities** because both models use inverse-frequency class weighting (`balanced` / `balanced_subsample`).

| Model (Split) | Brier Score | Log Loss | ECE (10 bins) | Mean Score | Observed Fraud Rate | Mean Score / Prevalence |
|---|---:|---:|---:|---:|---:|---:|
| LR `original` (Validation) | `0.019587` | `0.087627` | `0.061911` | `0.063221` | `0.001311` | **`48.23×`** |
| LR `deduplicated` (Validation) | `0.020422` | `0.090577` | `0.063709` | `0.065020` | `0.001311` | **`49.60×`** |
| RF `original` (Validation) | `0.000356` | `0.002695` | `0.000884` | `0.001667` | `0.001311` | `1.27×` |
| RF `deduplicated` (Validation) | `0.000339` | `0.002645` | `0.000858` | `0.001716` | `0.001311` | `1.31×` |
| **RF `original` (Test)** | **`0.000408`** | **`0.003980`** | **`0.000674`** | **`0.001517`** | **`0.001217`** | **`1.25×`** |

### Critical Calibration Caveat (Low ECE Can Mislead)
- **Logistic Regression** dramatically over-predicts risk scores: its mean score is `48.23×` the base rate, and in the `[0.9, 1.0]` bin (`184` rows) the mean score is `0.973138` vs an actual observed fraud rate of `0.271739` (`abs_gap = 0.701399`).
- **Random Forest** appears well-calibrated by aggregate ECE (`0.000884` val / `0.000674` test) *only* because `99.86%` of rows lie in `[0.0, 0.1)`. In the **active score bins** where alerts happen, Random Forest is **under-confident** — e.g., on validation, every transaction scored `≥ 0.30` is fraud (`observed = 1.0000`, so `[0.3, 0.4)` has mean score `0.367151` vs `1.000000`, `abs_gap = 0.632849`). On test, `[0.6, 0.9)` contains `33` transactions and all `33` are fraud (`1.000000`), while `[0.1, 0.4)` contains `20` transactions and `0` are fraud.
- **Implication:** Always label these outputs as **uncalibrated model scores**. Proper post-hoc calibration (e.g., isotonic/Platt scaling fitted strictly on a held-out calibration split) is out of Day 3 scope.

---

## 6. Single Untouched Test Evaluation (`42,721` rows, `52` fraud, `0.121720%`)

Evaluated **once** using `supervised_v1.0.0_random_forest_original.joblib` with the frozen validation threshold **`0.30`**:

| Metric | Validation (`42,722`, thr `0.30`) | Test (`42,721`, thr `0.30`) | Test Reference (thr `0.50` — read-only) |
|---|---:|---:|---:|
| Average Precision (PR-AUC) | `0.871906` | **`0.778132`** | `0.778132` |
| ROC-AUC (secondary) | `0.978501` | **`0.936066`** | `0.936066` |
| Precision | `1.000000` | **`0.847826`** | `0.972973` |
| Recall | `0.785714` | **`0.750000`** | `0.692308` |
| F1-score | `0.880000` | **`0.795918`** | `0.808989` |
| Predicted positives (alert rate) | `44` (`0.1030%`) | **`46` (`0.1077%`)** | `37` (`0.0866%`) |
| Confusion matrix (`TN / FP / FN / TP`) | `42,666 / 0 / 12 / 44` | **`42,662 / 7 / 13 / 39`** | `42,668 / 1 / 16 / 36` |
| Accuracy *(context only — not primary)* | `0.999719` | `0.999532` | `0.999602` |

*(The `0.50` column is reported purely for transparency — it was **not** used to change the selected threshold `0.30`.)*

### Read-Only Non-Time Duplicate Diagnostic Slice (Not Used for Selection)
Per the Day 2 cross-partition duplicate audit, `896` test rows (`0` fraud) share identical non-time features (`V1`–`V28`, `Amount`) with at least one training row. Excluding those `896` rows (`41,825` test rows retained, `52` fraud) yields:
- **AP:** `0.778135` (vs `0.778132` untouched)
- **ROC-AUC:** `0.935961` (vs `0.936066` untouched)
- **Precision / Recall / F1:** `0.847826` / `0.750000` / `0.795918` (unchanged: `FP = 7`, `FN = 13`, `TP = 39`)

This confirms the selected model's test performance is not inflated by repeated non-time legitimate vectors across partitions.

---

## 7. Honest Limitations & Generalization Gap

1. **Temporal generalization gap:** Validation AP (`0.871906`) → test AP (`0.778132`, `-0.093774`), and precision (`1.000` → `0.847826`) dropped on the later elapsed-time window (`42.0–48.0h`), illustrating real temporal drift and small positive counts (`56` val / `52` test frauds). Each missed fraud shifts recall by nearly `~1.9%`.
2. **Logistic Regression threshold ceiling:** Threshold optimization ran on validation data only over a fixed `27`-point grid ending at `0.995`. Logistic Regression selected `0.995` (the upper grid boundary), so it is the best threshold among the evaluated grid values rather than necessarily the global optimum. The selected Random Forest model and threshold (`0.30`) and final test metrics remain unchanged; no test-set tuning was performed. A finer upper-tail grid (e.g., `0.995`–`0.9999`) or explicit calibration split would better characterize LR's peak F1 in future work.
3. **Uncalibrated scores:** Raw outputs must **never** be presented as true fraud probabilities.
4. **Static single-dataset benchmark:** ULB covers 2 elapsed days (September 2013) with anonymized PCA features; results cannot be extrapolated to live production payment traffic, different card schemes, or real-world chargeback outcomes.
5. **No anomaly detector or triage blending yet:** `IsolationForest`, composite triage scoring, and explainability reason codes are scheduled for **Day 4**.
