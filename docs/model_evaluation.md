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
5. **Day 4 status:** `IsolationForest`, composite triage scoring, and explainability reason codes were implemented on Day 4 — see Section 8 below.

---

## 8. Day 4 — Isolation Forest & Combined Transaction-Risk Engine

> **Terminology & POC Assumption Notice:** Neither the uncalibrated Random Forest score nor the Isolation Forest anomaly index is a calibrated fraud probability. The combined `risk_score` (`0–100`) is a **triage index**, not a fraud probability. The `0.70 / 0.30` weighting is an initial **POC assumption** and was not tuned on test labels. All outputs are human-review investigation recommendations only.

### 8.1 Preserved Day 3 Baseline & Isolation Forest Configuration

- **Preserved Day 3 artifact (untouched byte-for-byte):** `supervised_v1.0.0_random_forest_original.joblib` (SHA-256 `1c6f59c1dbcf7ea2da8f609d537d23e47aca4fc8cf27f66b8f6160b825f3e9cc`, frozen validation threshold `0.30`).
- **Day 4 model version:** `day4-isolation-forest-1.0.0` / `day4-risk-engine-1.0.0`.
- **Training population:** Legitimate training transactions **only** (`Class == 0`): **`198,980`** rows (`384` fraud rows strictly excluded from training, normalizer fitting, and feature reference stats).
- **Pipeline:** `Pipeline([("isolation_forest", IsolationForest(n_estimators=200, max_samples=256, contamination="auto", random_state=42, n_jobs=-1))])` (no scaler required for axis-aligned tree splits).
- **Raw anomaly score:** `-IsolationForest.score_samples(X)` (higher = more anomalous; independent of `contamination` / `offset_`).
- **Fit duration / warnings:** `0.3251` s / `0` warnings.
- **Canonical features:** Same 30 ordered ULB features (`Time`, `V1`–`V28`, `Amount`); `Class` and `original_row_id` strictly excluded.

### 8.2 Normalization Methodology & Reference Distributions (0–100 Scale)

| Signal | Method | Reference Population | Formula |
|---|---|---|---|
| `supervised_score` | Linear rescaling | None (direct rescaling of Day 3 `[0, 1]` uncalibrated score) | `clip(raw_rf_score * 100.0, 0.0, 100.0)` |
| `anomaly_score` | Percentile min-max scaling (`p1`–`p99`), clipped | `train_legitimate_only` (`198,980` rows; zero validation/test data) | `clip(100.0 * (raw - 0.353593) / (0.572411 - 0.353593), 0.0, 100.0)` |

Reference distributions on `train_legitimate_only` (`198,980` rows):
- **Raw anomaly score (`-score_samples`):** `min=0.347598`, `p01=0.353593`, `p05=0.358986`, `p25=0.377247`, `p50=0.398769`, `p75=0.424877`, `p95=0.488110`, `p99=0.572411`, `p99.5=0.601918`, `p99.9=0.657603`, `max=0.749131`, `mean=0.407411`, `std=0.043353`.
- **Rescaled supervised score (`0–100`):** `min=0.0`, `p50=0.0`, `p75=0.0`, `p95=0.495454`, `p99=1.471780`, `p99.5=1.990229`, `p99.9=5.922438`, `max=89.416908`, `mean=0.073392`, `std=0.840988`.

### 8.3 Combined Triage Score, Risk Bands & Recommendations

- **Formula (POC assumption):** `risk_score = 0.70 * supervised_score + 0.30 * anomaly_score`
- **Configurable POC risk bands:**
  - **Low (`[0, 30.0)`):** No immediate escalation; retain in standard monitoring queue (human-review recommendation only).
  - **Medium (`[30.0, 60.0)`):** Queue for secondary human analyst review; inspect observed features and signal drivers before taking any operational decision.
  - **High (`[60.0, 100]`):** Prioritize for prompt human analyst investigation; do not auto-block or auto-decline payments.
- **Note on `config.py`:** Existing Day 1 settings in `src/creditguard/config.py` carry legacy 3-model default weights (`0.50 / 0.30 / 0.20`); Day 4 intentionally leaves `config.py` untouched because Day 4 uses only the preserved Day 3 RF + Day 4 Isolation Forest (`0.70 / 0.30`) and does not modify API/config wiring.

### 8.4 Explainable Reason Codes (Zero Fabricated PCA Semantics)

Every reason code derives strictly from observed features, `train_legitimate_only` reference distributions, and model outputs — no real-world meanings are assigned to `V1`–`V28`:
- **Model signals:** `SUPERVISED_HIGH_SCORE` (`>= 60`), `SUPERVISED_ABOVE_THRESHOLD` (`raw_rf >= 0.30`), `SUPERVISED_ELEVATED_SCORE` (`>= 15`), `ANOMALY_HIGH_SCORE` (`>= 85`), `ANOMALY_ELEVATED_SCORE` (`65–84.9`).
- **Signal alignment:** `SIGNAL_DISAGREEMENT_ANOMALY_ONLY` (`anomaly >= 80` and `raw_rf < 0.30`), `SIGNAL_DISAGREEMENT_SUPERVISED_ONLY` (`raw_rf >= 0.30` and `anomaly < 50`).
- **Feature distributions:** `AMOUNT_HIGH_TAIL` (`Amount > train_legit p99`, no currency assumed), `AMOUNT_ZERO` (`Amount == 0.0`), `PCA_OUTLIER_COMPONENTS` (top 3 `V*` components with `|z| >= 4.0` vs `train_legitimate_only`).
- **Baseline:** `BASELINE_NO_ELEVATED_SIGNALS`.
- Chronological time drift is tracked separately as boolean metadata `outside_train_time_range` (true for all val/test rows because `min(val.Time) > max(train.Time)`).

### 8.5 Isolation Forest Standalone Results (Validation & Read-Only Test)

| Split | Rows (Fraud) | Legit Median (Mean) | Fraud Median (Mean) | Clipped AP / ROC-AUC (`0–100`) | Raw Unclipped AP / ROC-AUC (`-score_samples`) |
|---|---:|---:|---:|---:|---:|
| Train all *(reference)* | `199,364` (`384`) | `20.65` (`24.42`) | `100.00` (`84.96`) | `0.075221` / `0.947569` | — |
| **Validation** | **`42,722` (`56`)** | **`26.15` (`30.64`)** | **`90.82` (`84.26`)** | **`0.026674` / `0.943578`** | **`0.024097` / `0.942922`** |
| **Test (read-only)** | **`42,721` (`52`)** | **`24.53` (`28.61`)** | **`92.84` (`79.47`)** | **`0.029523` / `0.935052`** | **`0.027764` / `0.934795`** |

*(Supplementary raw unclipped metrics are included because `p1`/`p99` clipping ties top-tail rows at `100.0`, slightly raising clipped AP/ROC-AUC relative to raw `-score_samples(X)`.)*

### 8.6 Combined Risk Engine Results (Separated Validation vs Read-Only Test)

| Metric | Validation (`42,722`, `56` fraud) | Test — Read-Only (`42,721`, `52` fraud) |
|---|---:|---:|
| Preserved Day 3 RF AP / ROC-AUC | `0.871906` / `0.978501` | `0.778132` / `0.936066` |
| Isolation Forest AP / ROC-AUC | `0.026674` / `0.943578` | `0.029523` / `0.935052` |
| **Combined `risk_score` AP / ROC-AUC** | **`0.838048` / `0.963909`** | **`0.761422` / `0.952601`** |
| Spearman ρ (RF vs ISO) | `0.287390` | `0.270933` |
| `Low` (`< 30.0`) rows / fraud (% total fraud) | `42,042` (`98.41%`) / `9` (`16.07%`) | `42,277` (`98.96%`) / `11` (`21.15%`) |
| `Medium` (`30.0–59.9999`) rows / fraud (% total fraud) | `640` (`1.50%`) / `7` (`12.50%`) | `409` (`0.96%`) / `6` (`11.54%`) |
| `High` (`>= 60.0`) rows / fraud (% total fraud) | `40` (`0.09%`) / `40` (`71.43%`, `0` FP) | `35` (`0.08%`) / `35` (`67.31%`, `0` FP) |
| Escalation `Medium+High` (`>= 30.0`) P / R / F1 / FP / FN | `0.069118` / `0.839286` / `0.127717` / `633` / `9` | `0.092342` / `0.788462` / `0.165323` / `403` / `11` |
| Escalation `High` only (`>= 60.0`) P / R / F1 / FP / FN | `1.000000` / `0.714286` / `0.833333` / `0` / `16` | `1.000000` / `0.673077` / `0.804598` / `0` / `17` |

### 8.7 Key Observations & Limitations

1. **Boundary clipping interaction at `risk_score = 30.0`:** Because `anomaly_score` clips the top 1% of legitimate training rows to `100.0`, any row with `supervised_score = 0.0` and `anomaly_score = 100.0` receives `0.30 * 100.0 = 30.0` exactly — landing on the inclusive lower bound of the `Medium` band. Both validation and test `p99` equal exactly `30.0`, explaining the higher `Medium` false-positive volume (`633` val / `403` test) while capturing additional frauds (`+3` val / `+2` test over RF-only at `0.30`).
2. **AP vs ROC-AUC trade-off:** Blending `0.30` of a low-AP unsupervised anomaly detector reduces combined AP relative to RF-only (`val: 0.871906 → 0.838048`; `test: 0.778132 → 0.761422`), while improving test ROC-AUC (`0.936066 → 0.952601`, `+0.016535`) and surfacing `SIGNAL_DISAGREEMENT_ANOMALY_ONLY` cases (`1,368` val / `974` test). The `0.70 / 0.30` weights are strictly an initial POC assumption; tuning weights on validation is future work.
3. **Chronological `Time` distribution shift (verified empirically, read-only):** `335 / 9,287` (`3.61%`, uniform expected `3.33%`) internal `IsolationForest` splits branch on `Time`. Because `100%` of validation and test rows satisfy `Time > max(train.Time)` (`outside_train_time_range = True`), every such split routes them to the rightmost leaf (creating a **step shift** across the `train → val` boundary, while within-split Spearman correlation with `Time` remains near zero: `-0.0228` val legit, `-0.0197` test legit). Replacing `Time` with `train_median_Time` on the saved model lowers legit median anomaly score from `26.15 → 21.78` on validation (`mean Δ = +4.35`, `98.73%` shifted up, `+88` extra rows clipped at `100.0`: `597` vs `509`) and `24.53 → 20.07` on test (`mean Δ = +4.38`, `99.21%` shifted up, `+55` extra rows clipped at `100.0`: `377` vs `322`). In a read-only in-memory probe trained without `Time` (`V1`–`V28` + `Amount`, not saved), legit medians stayed tightly aligned (`18.24` train / `20.70` val / `18.93` test) with higher standalone AP (val `0.033263`, test `0.040840`) and slightly lower ROC-AUC (val `0.943224`, test `0.931220`).
4. **Exact boundary crowding at `risk_score = 30.0`:** On validation, all `275` rows at exactly `30.0` are `supervised=0.0, anomaly=100.0` (`FP=275, TP=0`, `43.4%` of `Medium` FPs). On test, all `196` rows at exactly `30.0` are `supervised=0.0, anomaly=100.0` (`FP=195, TP=1`, `48.4%` of `Medium` FPs).
5. **Non-probability outputs:** `supervised_score`, `anomaly_score`, and `risk_score` are strictly triage indices (`is_calibrated_probability = false`).
