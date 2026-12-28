# CreditGuard – Architecture (Milestone 1)

## 1. Architectural principles

1. ML-first development: establish data quality and model value before investing in the full UI.
2. Offline training, online inference: model training and evaluation are separate from API scoring.
3. Modular boundaries: ingestion, validation, features, models, decision policy and presentation remain separable.
4. Dataset honesty: public ULB PCA data and synthetic payment-shaped data are distinct sources and are not silently merged.
5. Human review: prototype outputs are investigation recommendations, not payment authorization decisions.
6. Privacy by design: use tokens/synthetic identifiers; never ingest PAN/CVV/PIN/track data.

## 2. Logical architecture

```text
                  OFFLINE RESEARCH / TRAINING
 Public ULB CSV -----> ULB adapter -----> validation / EDA -----> feature pipeline
                                                   |                    |
 Synthetic events --> synthetic generator --------+                    v
                                                               train / validate
                                                                      |
                                                            model evaluation
                                                                      |
                                                            versioned artifacts
                                                                      |
                                                                      v
                     ONLINE / DEMONSTRATION PATH             inference package
 Event CSV / API ---> schema validation ---> feature builder ---> model scoring
                                                                      |
                                      +-------------------------------+
                                      v
                           anomaly + graph signals (later)
                                      |
                                      v
                              risk policy / reasons
                                      |
                           persisted prediction record
                                      |
                              API / analyst dashboard
```

## 3. Layers and responsibilities

- Data sources: ULB public benchmark, synthetic event generator, and only later an explicitly authorized partner feed.
- Adapters: source-specific parsers. Do not force ULB's V1–V28 columns into the merchant event schema.
- Data quality: schema, null, range, duplicate, timestamp and label checks.
- Feature engineering: deterministic, versioned transformations. Fit transformations on training data only.
- ML research: baseline supervised classifier, boosted classifier, anomaly detector and later graph features.
- Evaluation: time-aware split where feasible; PR-AUC, precision/recall, confusion matrix, calibration and operational alert budget.
- Risk policy: configurable thresholds and reason codes. No auto-decline in this prototype.
- API and storage (later): FastAPI, PostgreSQL, authentication, audit trail and tenant boundaries.
- UI (later): React analyst dashboard and investigation workflow.

## 4. Initial technology decisions

| Area | Choice | Rationale |
|---|---|---|
| Language | Python 3.11 | Broad scientific Python compatibility |
| Data | pandas, NumPy | Tabular data handling |
| ML | scikit-learn, XGBoost, imbalanced-learn | Baselines, boosted trees and training-only resampling |
| Explainability | SHAP (later) | Feature contribution explanations |
| Graph | NetworkX (later) | Prototype entity relationship analysis |
| API | FastAPI (later) | Typed REST API and OpenAPI docs |
| Database | PostgreSQL (later) | Relational transaction and review records |
| UI | React + TypeScript (later) | Analyst-facing dashboard |
| Packaging | Docker (later) | Repeatable deployment |
| Tests | pytest | Automated verification |

## 5. Data flows

### Public benchmark flow

ULB CSV -> source-specific validation -> chronological train/validation/test split -> train-only preprocessing/resampling -> model -> held-out evaluation.

The ULB dataset is anonymized and PCA-transformed. `Time`, `Amount`, `Class`, and `V1`–`V28` have benchmark-specific meanings. Do not infer customer, device, merchant, geographic or subscription attributes from these fields.

### Synthetic payment flow

Synthetic event generator -> canonical payment-event schema -> feature engineering (velocity, amount deviation, time patterns, entity links) -> model and graph experiments. Synthetic data is useful for functional demonstrations and controlled scenarios; it is not evidence of production fraud-detection performance.

### Future partner flow

Authorized export/API -> approved adapter and mapping -> isolated environment -> validation and evaluation under agreed governance. Do not connect to a partner production system or request sensitive data without written authorization.

## 6. Proposed canonical payment event (not a Beast schema)

Required: `event_id`, `transaction_id`, `event_timestamp`, `amount`, `currency`, `merchant_token`, `payment_status`.

Optional and only when lawfully available: `customer_token`, `device_token`, `processor_token`, `payment_method_type`, `country_code`, `channel`, `attempt_number`, `chargeback_label`, `fraud_label`.

Never include PAN, CVV, PIN, track data, raw credentials or unnecessary personal data. Tokens must be non-reversible in the CreditGuard environment or generated synthetically.

## 7. Model output contract (proposed)

- `transaction_id`
- `fraud_probability` (only when produced by a calibrated supervised model)
- `anomaly_score` (separate score; not a probability unless calibrated as such)
- `risk_band` (policy-derived, versioned thresholds)
- `reason_codes` (supported by actual features/model analysis)
- `model_version`, `feature_version`, `scored_at`
- `review_recommended` (not an automated payment decision)

## 8. Deployment topology (later)

React client -> authenticated FastAPI service -> inference package -> PostgreSQL. Model artifacts are versioned and loaded at service startup. Training is a separate job. Secrets are injected at runtime. Logs exclude sensitive payload fields. Health/readiness endpoints and monitoring are required before public deployment.

## 9. Main risks and mitigations

| Risk | Mitigation |
|---|---|
| Severe class imbalance | PR-AUC, precision/recall, threshold analysis; resample training folds only |
| Data leakage | Time-aware holdout, fit preprocessing only on train, audit features |
| Synthetic-to-real gap | Clearly label synthetic results; validate on authorized representative data |
| False positives | Human review, alert budget and threshold calibration |
| Feature mismatch | Separate ULB and payment-event adapters |
| Privacy/security | Tokenized/synthetic IDs, data minimization, access controls |
| Model drift | Later monitoring, delayed-label evaluation and retraining governance |
