# CreditGuard — Day 4 Handoff Report (Isolation Forest & Combined Risk Engine)

- **Date:** 2027-01-01
- **Baseline verified:** `0d4ac84 docs: finalize Day 3 README and review handoff` (clean working tree before Day 4 work)
- **Scope completed:** Legitimate-only `IsolationForest` anomaly detector, 0–100 normalization of supervised RF and anomaly signals, configurable `0.70 / 0.30` combined transaction-risk triage engine, configurable `Low` / `Medium` / `High` risk bands with human-review-only recommendations, feature-grounded reason codes (zero fabricated PCA semantics), unit/leakage/artifact tests, local pipeline execution, JSON reports, and documentation updates.
- **Out-of-scope untouched:** **No** changes to Day 3 ML modules (`src/creditguard/ml/{__init__,artifacts,evaluation,features,models,pipeline}.py`), `src/creditguard/data/`, `src/creditguard/api/`, `src/creditguard/config.py`, `frontend/`, or SQLite. **No** commits or pushes performed.

---

## 1. Files Created & Modified

### Created (tracked once approved & committed)
- [`src/creditguard/ml/anomaly.py`](../../src/creditguard/ml/anomaly.py) — Legitimate-only training extraction (`extract_legitimate_training_features`), `IsolationForest` pipeline builder, negated `score_samples` scoring, `AnomalyNormalizer` (percentile min-max `p1`–`p99` clipped to `[0, 100]`), distribution summaries, and `FeatureReferenceStats` fitted strictly on legitimate training rows.
- [`src/creditguard/ml/risk_engine.py`](../../src/creditguard/ml/risk_engine.py) — `RiskWeights` (`0.70 / 0.30` POC default), `RiskBandConfig` (`30.0 / 60.0` default), linear RF `[0, 1] -> [0, 100]` rescaling, combined triage score computation, band assignment, human-review-only recommendations, feature-grounded reason codes, and `score_transactions_with_risk_engine`.
- [`src/creditguard/ml/risk_artifacts.py`](../../src/creditguard/ml/risk_artifacts.py) — Strict versioned `joblib` save/load validation for Day 4 risk artifacts (`save_risk_artifact`, `load_risk_artifact`, `score_with_risk_artifacts`), reusing Day 3's `_validate_feature_sequence`, `_validate_fitted_pipeline`, and `predict_with_artifact`.
- [`src/creditguard/ml/day4_pipeline.py`](../../src/creditguard/ml/day4_pipeline.py) — End-to-end Day 4 orchestration loading the preserved Day 3 RF artifact read-only, verifying its SHA-256 unchanged before and after, training `IsolationForest` on legitimate training rows only, scoring train/val/test, saving versioned artifact/manifest, and writing strict JSON reports (`allow_nan=False`).
- [`scripts/run_day4_risk_engine.py`](../../scripts/run_day4_risk_engine.py) — CLI entrypoint consuming `get_settings()`.
- [`tests/test_risk_engine.py`](../../tests/test_risk_engine.py) — Comprehensive synthetic unit/integration tests covering leakage, fraud-outlier invariance, determinism, normalization bounds/validation, weights/risk bands, human-review wording, explainable reason codes (including forbidden PCA semantics guard), invalid inputs, strict artifact validation/reload, and end-to-end pipeline preservation of Day 3 artifact.
- [`docs/handoffs/day-4-report.md`](day-4-report.md) — This handoff report.

### Modified
- [`docs/model_evaluation.md`](../model_evaluation.md) — Updated Section 7 bullet 5 and added Section 8 documenting Day 4 configuration, normalization, triage scoring, reason codes, separated validation/test metrics, and limitations (all Day 3 sections and metrics preserved verbatim).
- [`README.md`](../../README.md) — Updated current status to Day 4 Complete, added `scripts/run_day4_risk_engine.py` command, and updated the repository map.

### Generated Locally (Git-ignored)
- `models/risk_engine_v1.0.0_isolation_forest.joblib` (`1.7M`)
- `models/risk_engine_v1.0.0_manifest.json` (`7.9K`)
- `reports/day4_anomaly_summary.json` (`8.1K`)
- `reports/day4_risk_engine_summary.json` (`12K`)

### Preserved Day 3 Artifacts (Verified Identical SHA-256 Before & After)
- `models/supervised_v1.0.0_random_forest_original.joblib`: `1c6f59c1dbcf7ea2da8f609d537d23e47aca4fc8cf27f66b8f6160b825f3e9cc`
- `models/supervised_v1.0.0_manifest.json`: `2b05f90470821e1a7374bcec6034d28242b80c46415e5f9a1018f75141827699`
- `reports/day3_model_comparison.json`: `d265e2946dd613a75e5aafe5ea782001f271c1a2a4407af1cc2a7c41512b5f50`
- `reports/day3_evaluation_summary.json`: `2c3d28dd52f27b672540806c77ac8cd8e92914da944a10bdaf16ed41a08b720f`
- `reports/day3_duplicate_experiment.json`: `7937c736db8dd2a1e29da581a22ab97f935c43786d91740299f0cfc0dc01bc6e`

---

## 2. Isolation Forest Configuration & Training Population

- **Version:** `day4-isolation-forest-1.0.0`
- **Dataset:** `data/raw/creditcard.csv` (SHA-256 `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`), Day 2 Alt A chronological split (`199,364` train / `42,722` val / `42,721` test).
- **Training population:** `train_legitimate_only` — **`198,980`** legitimate training rows (`Class == 0`); **`384`** fraud rows (`Class == 1`) strictly excluded.
- **Pipeline:** `Pipeline([("isolation_forest", IsolationForest(n_estimators=200, max_samples=256, contamination="auto", max_features=1.0, bootstrap=False, random_state=42, n_jobs=-1))])`.
- **Scaler choice:** No scaler included, matching Day 3's `RandomForestClassifier` convention because axis-aligned tree splits are monotone-scale invariant per feature.
- **Raw anomaly score definition:** `-IsolationForest.score_samples(X)` (higher = more anomalous; independent of `contamination` / `offset_`).
- **Features:** Exact 30 ordered ULB features (`Time`, `V1`–`V28`, `Amount`); `Class` and `original_row_id` strictly excluded.
- **Fit duration / warnings:** `0.3251` s / `0` warnings.

---

## 3. Normalization Methodology & Reference Distributions

1. **Supervised RF signal (`supervised_score`, `uncalibrated_rf_score_0_100`):**
   - Formula: `clip(raw_rf_score * 100.0, 0.0, 100.0)`
   - Direct linear rescaling of the preserved Day 3 RF `[0, 1]` uncalibrated score (preserves exact rank ordering and maps the frozen `0.30` threshold to `30.0`). Uses zero validation/test statistics.
   - Reference distribution on `train_legitimate_only` (`198,980` rows): `min=0.0`, `p50=0.0`, `p75=0.0`, `p95=0.495454`, `p99=1.471780`, `p99.5=1.990229`, `p99.9=5.922438`, `max=89.416908`, `mean=0.073392`, `std=0.840988`.
2. **Isolation Forest signal (`anomaly_score`, `isolation_forest_anomaly_index_0_100`):**
   - Formula: `clip(100.0 * (raw - p01) / (p99 - p01), 0.0, 100.0)`
   - Reference distribution: `train_legitimate_only` (`198,980` rows; `p01=0.3535932857274128`, `p99=0.5724111274171992`). Zero validation/test data used.
   - Full raw `train_legitimate_only` summary: `min=0.347598`, `p01=0.353593`, `p05=0.358986`, `p25=0.377247`, `p50=0.398769`, `p75=0.424877`, `p95=0.488110`, `p99=0.572411`, `p99.5=0.601918`, `p99.9=0.657603`, `max=0.749131`, `mean=0.407411`, `std=0.043353`.

---

## 4. Combined Score Methodology, Risk Bands & Reason Codes

- **Formula (POC assumption; not calibrated probability):** `risk_score = 0.70 * supervised_score + 0.30 * anomaly_score` (`composite_triage_score_0_100`, `is_calibrated_probability = False`).
- **Risk bands (configurable via `RiskBandConfig`):**
  - **Low (`[0, 30.0)`):** `"No immediate escalation; retain in standard monitoring queue (human-review recommendation only)."`
  - **Medium (`[30.0, 60.0)`):** `"Queue for secondary human analyst review; inspect observed features and signal drivers before taking any operational decision."`
  - **High (`[60.0, 100]`):** `"Prioritize for prompt human analyst investigation; do not auto-block or auto-decline payments."`
- **Explainable reason codes:** Derived strictly from observed features, `train_legitimate_only` stats, and model outputs — `SUPERVISED_HIGH_SCORE`, `SUPERVISED_ABOVE_THRESHOLD`, `SUPERVISED_ELEVATED_SCORE`, `ANOMALY_HIGH_SCORE`, `ANOMALY_ELEVATED_SCORE`, `SIGNAL_DISAGREEMENT_ANOMALY_ONLY`, `SIGNAL_DISAGREEMENT_SUPERVISED_ONLY`, `AMOUNT_HIGH_TAIL`, `AMOUNT_ZERO`, `PCA_OUTLIER_COMPONENTS` (top 3 `V*` components with `|z| >= 4.0`, zero real-world meanings assigned), and `BASELINE_NO_ELEVATED_SIGNALS`. Chronological time extrapolation is tracked separately via boolean `outside_train_time_range`.

---

## 5. Validation & Test Results (Strictly Separated)

### Validation (`42,722` rows, `56` fraud, `0.131080%`)

- **Isolation Forest standalone:** Clipped `0–100` AP `0.026674`, ROC-AUC `0.943578` · raw unclipped (`-score_samples`) AP `0.024097`, ROC-AUC `0.942922` · legit median `26.15` (mean `30.64`) · fraud median `90.82` (mean `84.26`).
- **Preserved Day 3 RF (reference):** AP `0.871906`, ROC-AUC `0.978501`.
- **Combined `risk_score`:** AP **`0.838048`**, ROC-AUC **`0.963909`** · Spearman ρ(RF, ISO) = `0.287390`.
- **Risk bands:**
  - `Low` (`< 30.0`): `42,042` (`98.41%`) · `9` fraud (`16.07%` of total fraud; `0.0214%` fraud rate)
  - `Medium` (`30.0–59.9999`): `640` (`1.50%`) · `7` fraud (`12.50%` of total fraud; `1.0937%` fraud rate)
  - `High` (`>= 60.0`): `40` (`0.09%`) · **`40` fraud, `0` FP** (`71.43%` of total fraud; `100.00%` fraud rate)
- **Escalation slices (`composite_triage_score_0_100`):**
  - `Medium + High` (`>= 30.0`): `680` alerts (`1.59%`), `TP=47`, `FP=633`, `FN=9`, P `0.069118`, R `0.839286`, F1 `0.127717`.
  - `High` only (`>= 60.0`): `40` alerts (`0.09%`), `TP=40`, `FP=0`, `FN=16`, P `1.000000`, R `0.714286`, F1 `0.833333`.
- **Top reason-code counts (validation):** `BASELINE_NO_ELEVATED_SIGNALS` (`39,011`), `PCA_OUTLIER_COMPONENTS` (`2,629`), `ANOMALY_ELEVATED_SCORE` (`1,415`), `SIGNAL_DISAGREEMENT_ANOMALY_ONLY` (`1,368`), `ANOMALY_HIGH_SCORE` (`1,152`), `AMOUNT_HIGH_TAIL` (`482`), `AMOUNT_ZERO` (`257`), `SUPERVISED_HIGH_SCORE` (`38`), `SUPERVISED_ELEVATED_SCORE` (`10`), `SUPERVISED_ABOVE_THRESHOLD` (`6`).

### Test — Read-Only (`42,721` rows, `52` fraud, `0.121720%`)

- **Isolation Forest standalone:** Clipped `0–100` AP `0.029523`, ROC-AUC `0.935052` · raw unclipped (`-score_samples`) AP `0.027764`, ROC-AUC `0.934795` · legit median `24.53` (mean `28.61`) · fraud median `92.84` (mean `79.47`).
- **Preserved Day 3 RF (reference):** AP `0.778132`, ROC-AUC `0.936066`.
- **Combined `risk_score`:** AP **`0.761422`**, ROC-AUC **`0.952601`** (`+0.016535` vs RF-only) · Spearman ρ(RF, ISO) = `0.270933`.
- **Risk bands:**
  - `Low` (`< 30.0`): `42,277` (`98.96%`) · `11` fraud (`21.15%` of total fraud; `0.0260%` fraud rate)
  - `Medium` (`30.0–59.9999`): `409` (`0.96%`) · `6` fraud (`11.54%` of total fraud; `1.4670%` fraud rate)
  - `High` (`>= 60.0`): `35` (`0.08%`) · **`35` fraud, `0` FP** (`67.31%` of total fraud; `100.00%` fraud rate)
- **Escalation slices (`composite_triage_score_0_100`):**
  - `Medium + High` (`>= 30.0`): `444` alerts (`1.04%`), `TP=41`, `FP=403`, `FN=11`, P `0.092342`, R `0.788462`, F1 `0.165323`.
  - `High` only (`>= 60.0`): `35` alerts (`0.08%`), `TP=35`, `FP=0`, `FN=17`, P `1.000000`, R `0.673077`, F1 `0.804598`.
- **Top reason-code counts (test read-only):** `BASELINE_NO_ELEVATED_SIGNALS` (`39,743`), `PCA_OUTLIER_COMPONENTS` (`2,172`), `ANOMALY_ELEVATED_SCORE` (`1,168`), `SIGNAL_DISAGREEMENT_ANOMALY_ONLY` (`974`), `ANOMALY_HIGH_SCORE` (`798`), `AMOUNT_HIGH_TAIL` (`311`), `AMOUNT_ZERO` (`189`), `SUPERVISED_HIGH_SCORE` (`33`), `SUPERVISED_ABOVE_THRESHOLD` (`13`), `SUPERVISED_ELEVATED_SCORE` (`5`).

---

## 6. Verification: Tests, Coverage, Ruff, Reload & Leakage Checks

- **TDD red check:** `.venv/bin/pytest tests/test_risk_engine.py -v` → `ModuleNotFoundError: No module named 'creditguard.ml.anomaly'` (expected before implementation).
- **Full pytest + coverage:** `.venv/bin/pytest -q --cov=creditguard.ml --cov-report=term-missing` → **`93 passed, 6 warnings in 5.24s`**, total `creditguard.ml` coverage **`94%`** (`anomaly.py` `92%`, `day4_pipeline.py` `98%`, `risk_artifacts.py` `88%`, `risk_engine.py` `91%`, all Day 3 modules unchanged at `89%–100%`).
  - Warnings: 1 pre-existing `StarletteDeprecationWarning` (`fastapi/testclient.py`) and 5 benign `UserWarning` messages in synthetic unit tests where `max_samples=256` exceeded tiny fixture sizes (`93` / `114` rows).
- **Ruff:** `.venv/bin/ruff check .` → **`All checks passed!`**.
- **Day 4 pipeline & saved artifact reload smoke test:** `score_with_risk_artifacts` reloaded both real saved artifacts (`models/supervised_v1.0.0_random_forest_original.joblib` + `models/risk_engine_v1.0.0_isolation_forest.joblib`) and scored all `42,721` untouched test rows (`bands={'Low': 42277, 'Medium': 409, 'High': 35}`, zero NaNs, `is_calibrated_probability == False`).
- **Strict JSON & cross-report checks:** Parsed `risk_engine_v1.0.0_manifest.json`, `day4_anomaly_summary.json`, and `day4_risk_engine_summary.json` with `parse_constant` rejecting `NaN`/`Infinity`; verified matching `raw_low`/`raw_high`, `preserved_day3_artifact.sha256`, `is_calibrated_probability == False`, and `composite_triage_score_0_100` escalation slice labels.
- **Leakage & data-integrity checks:** `fraud_rows_excluded_from_fit = true`, `class_excluded_from_features = true`, `original_row_id_excluded_from_features = true`, `normalizer_fit_on_train_legitimate_only = true`, `feature_stats_fit_on_train_legitimate_only = true`, `test_used_for_fit_or_normalization = false`, `test_used_for_tuning_or_selection = false`, disjoint `original_row_id` sets across train/val/test, and all five Day 3 SHA-256 checksums identical before and after.

---

## 7. Limitations & Unresolved Issues

1. **Boundary clipping at `risk_score = 30.0`:** Because `anomaly_score` clips at `100.0` at the 99th percentile of legitimate training scores, any legitimate row with `supervised_score = 0.0` and `anomaly_score = 100.0` scores `30.0` exactly and enters `Medium` (both val and test `p99` equal `30.0`). This boosts recall (`+3` val / `+2` test frauds vs RF-only at `0.30`) at the expense of `633` val / `403` test `Medium` false positives. Adjusting percentile bounds or risk-band thresholds (strictly on validation) is future work.
2. **AP vs ROC-AUC trade-off:** Blending `0.30` of a low-AP unsupervised detector lowers combined AP relative to RF-only (`val: 0.871906 -> 0.838048`; `test: 0.778132 -> 0.761422`), while improving test ROC-AUC (`0.936066 -> 0.952601`). The `0.70 / 0.30` weighting is an un-tuned POC assumption.
3. **Legacy Day 1 weights in `src/creditguard/config.py`:** `Settings` still defines `weight_rf=0.50`, `weight_lr=0.30`, `weight_iso=0.20`; Day 4 intentionally leaves `config.py` unchanged to stay strictly within Day 4 scope. Reconcile in Day 5 when wiring FastAPI/SQLite.
4. **Chronological `Time` distribution shift (verified empirically, read-only):** `335 / 9,287` (`3.61%`, uniform expected `3.33%`) internal `IsolationForest` splits branch on `Time`. Because `100%` of validation and test rows satisfy `Time > max(train.Time)` (`outside_train_time_range = True`), all `Time` splits route them to the rightmost leaf (a step shift across `train → val`; within-split Spearman correlation with `Time` is `-0.0228` val legit / `-0.0197` test legit). Replacing `Time` with `train_median_Time` lowers legit median anomaly score from `26.15 → 21.78` on validation (`mean Δ = +4.35`, `98.73%` shifted up, `+88` extra rows clipped at `100.0`: `597` vs `509`) and `24.53 → 20.07` on test (`mean Δ = +4.38`, `99.21%` shifted up, `+55` extra rows clipped at `100.0`: `377` vs `322`). A read-only in-memory probe trained without `Time` (not saved) kept legit medians aligned (`18.24` train / `20.70` val / `18.93` test) with higher standalone AP (val `0.033263`, test `0.040840`) and slightly lower ROC-AUC (val `0.943224`, test `0.931220`).
5. **Exact boundary crowding at `risk_score = 30.0`:** Validation has `275` rows at exactly `30.0` (all `supervised=0.0, anomaly=100.0`, `FP=275, TP=0`, `43.4%` of `Medium` FPs); test has `196` rows at exactly `30.0` (all `supervised=0.0, anomaly=100.0`, `FP=195, TP=1`, `48.4%` of `Medium` FPs).
6. **Supplementary raw unclipped vs clipped ISO metrics:** `p1`/`p99` clipping ties top-tail rows at `100.0`, slightly raising clipped AP/ROC-AUC relative to raw `-score_samples(X)` (val: clipped `0.026674 / 0.943578` vs raw `0.024097 / 0.942922`; test: clipped `0.029523 / 0.935052` vs raw `0.027764 / 0.934795`).
7. **Non-probability scores:** None of `supervised_score`, `anomaly_score`, or `risk_score` are calibrated fraud probabilities.
8. **Commit/push status:** **Not committed and not pushed** — awaiting review and explicit approval before any Git operations.
