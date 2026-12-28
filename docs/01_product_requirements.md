# CreditGuard – Product Requirements (Milestone 1)

## 1. Product summary

CreditGuard is an independent, modular transaction-risk intelligence prototype. It will explore whether supervised fraud classification, unsupervised anomaly detection, behavioural features and graph-based relationship analysis can produce useful, explainable investigation signals for fintech/payment operations.

It is not an official Beast Insights product, is not integrated with Beast, and must not be represented as having access to Beast systems or data.

## 2. Intended users

- Fraud/risk analyst investigating flagged activity.
- Payment operations analyst reviewing merchant or processor patterns.
- Technical evaluator assessing model quality and integration readiness.

## 3. Problem hypothesis

Payment-level monitoring and transaction-level investigation answer related but different questions. CreditGuard will test whether transaction and entity-level signals can help analysts prioritize suspicious activity and understand why it was flagged. This is a hypothesis to validate, not an assertion that any specific provider lacks the capability.

## 4. Goals

1. Build a reproducible ML research pipeline using public and synthetic data.
2. Compare a supervised classifier with unsupervised anomaly detection.
3. Add behaviour-based features and graph relationships in later milestones.
4. Return calibrated, explainable risk signals with model/version metadata.
5. Expose scoring through a documented API in later milestones.
6. Evaluate incremental value against a simple baseline at a controlled alert volume.
7. Produce a deployable demonstration with explicit limitations.

## 5. Non-goals

- Processing or authorizing live card payments.
- Automatically blocking, declining, or freezing real transactions.
- Storing cardholder PAN, CVV, PIN, track data, or authentication secrets.
- Claiming regulatory certification or production banking readiness.
- Claiming integration with Beast or any payment processor without written approval.
- Treating anomaly = fraud.
- Using synthetic labels as proof of real-world model performance.

## 6. Functional requirements

| ID | Requirement | Planned milestone |
|---|---|---|
| FR-01 | Load and validate the public ULB dataset without changing its meaning | M2 |
| FR-02 | Generate documented synthetic payment events with reproducible seeds | M2 |
| FR-03 | Train and compare baseline and boosted supervised models | M3 |
| FR-04 | Train and evaluate anomaly detection separately from classification | M4 |
| FR-05 | Create customer/merchant/device relationship graph from synthetic/tokenized IDs | M5 |
| FR-06 | Produce risk score, risk band, reason codes and model version | M6 |
| FR-07 | Persist transactions, predictions and review outcomes | M7 |
| FR-08 | Provide documented single-event and batch scoring APIs | M7 |
| FR-09 | Provide dashboard for alerts, trends and investigations | M8 |
| FR-10 | Support Docker-based deployment and health checks | M9 |

## 7. Non-functional requirements

- Reproducibility: fixed random seeds and versioned experiment configuration.
- Data safety: no sensitive payment authentication data; local raw data ignored by Git.
- Separation: training code must not run in the API request path.
- Leakage prevention: split before resampling; time-aware holdout where timestamps permit.
- Explainability: explanations must be traceable to model/features/rules, not invented prose.
- Observability: log request IDs, latency, model version and errors; do not log sensitive payloads.
- Reliability: invalid inputs fail safely with clear validation errors.
- Security: least privilege, secrets via environment/configuration, authenticated access before any shared deployment.

## 8. Success criteria

Milestone 1 is complete when the repository installs cleanly, package smoke check passes, tests pass, architecture/data contracts are documented, Git ignores local data/secrets/model artifacts, and scope/non-goals are agreed.

Later ML success will be judged using precision, recall, PR-AUC, false-positive rate at a chosen recall/alert budget, calibration, inference latency and incremental value over a baseline. No metric target is declared achieved before measurement on a held-out dataset.

## 9. Assumptions and open questions

- Initial development uses public ULB data and synthetic payment events.
- Any partner data access requires explicit written permission, approved purpose, security controls and retention/deletion rules.
- ULB's PCA features V1–V28 cannot be interpreted as customer, merchant, location or device attributes.
- Currency, geography, merchant categories and payment outcomes in synthetic data are illustrative only.
