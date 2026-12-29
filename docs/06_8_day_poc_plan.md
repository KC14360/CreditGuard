# CreditGuard — Approved 8-Day POC Plan

This plan supersedes the timeline in [`05_12_week_plan.md`](05_12_week_plan.md) for the 8-day locally demonstrable proof of concept.

| Day | Milestone | Key Deliverables | Exit Check |
|---|---|---|---|
| **1** | Foundation & Skeleton | Git init, MIT code license + `DATA_NOTICE.md`, `AGENTS.md`, trimmed `pyproject.toml`, `.venv`, config, ULB loader/validator/splitter, FastAPI + React/Vite skeletons, health endpoints, initial tests | `pytest`, `ruff check .`, `npm run lint`, `npm test`, `npm run build` |
| **2** | Dataset Validation & EDA | Load/validate `data/raw/creditcard.csv`, duplicate & cross-partition audit, EDA summary, chronological 70/15/15 split & timestamp-boundary analysis, data dictionary & quality reports | `pytest`, `ruff check .`, `scripts/run_day2_eda.py` verified |
| **3** | Logistic Regression & Random Forest | Train-only scaling pipelines, baseline Logistic Regression & Random Forest classifiers, validation-only threshold tuning, leakage tests, evaluation metrics | Zero-leakage tests pass; PR-AUC/precision/recall measured on val & untouched test |
| **4** | Isolation Forest & Combined Risk Engine | Train-only `IsolationForest` anomaly index, composite triage score blending (RF/LR/ISO, non-probability labels), feature-grounded reason codes, offline scoring pipeline | Model/triage tests pass; anomaly index and triage score labeled honestly |
| **5** | FastAPI & SQLite | SQLite schema (`model_runs`, `transactions`, `risk_assessments`, `review_notes`, WAL mode, parameterized queries), `seed_database.py` (**test split only: `42,721` rows**), FastAPI endpoints (`/overview`, `/transactions`, `/transactions/{id}`, `/review`, `/score`, `/evaluation`), safe error handling, request-ID logging | Repository + API `TestClient` suites + OpenAPI `/docs` pass |
| **6** | Frontend Integration | Connect Overview, Transactions Explorer, Transaction Detail, and Model Evaluation views to live FastAPI endpoints with explicit error states (no silent mock fallbacks), review workflow, persistent POC disclaimer | Lint, Vitest, build pass; click-path verified end-to-end against live backend |
| **7** | QA & Security | End-to-end QA, security/privacy review (no PAN/CVV/PII, parameterized SQL, safe errors, CORS), edge-case & regression tests, documentation consistency audit | Full backend + frontend QA & security checks pass |
| **8** | Release & Demo | Final `README.md`/docs sync with real measured metrics, Git hygiene check (no data/DB/models/secrets/reports tracked), clean-start demo rehearsal | Ready for live demo & public GitHub repo (approval before push) |

## Explicitly Deferred (Post-POC)

- Synthetic payment-event generator and graph/entity intelligence (`NetworkX`).
- PostgreSQL, Docker Compose, authentication/RBAC, multi-tenancy.
- XGBoost, SHAP, drift monitoring, and online retraining pipelines.
- Live payment gateway integration or automated block/approve decisioning.
