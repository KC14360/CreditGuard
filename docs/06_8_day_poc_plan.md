# CreditGuard — Approved 8-Day POC Plan

This plan supersedes the timeline in [`05_12_week_plan.md`](05_12_week_plan.md) for the 8-day locally demonstrable proof of concept.

| Day | Milestone | Key Deliverables | Exit Check |
|---|---|---|---|
| **1** | Foundation & Skeleton | Git init, MIT code license + `DATA_NOTICE.md`, `AGENTS.md`, trimmed `pyproject.toml`, `.venv`, config, ULB loader/validator/splitter, FastAPI + React/Vite skeletons, health endpoints, initial tests | `pytest`, `ruff check .`, `npm run lint`, `npm test`, `npm run build` |
| **2** | Offline ML Pipeline | Train-only scaling pipelines, Logistic Regression, Random Forest, Isolation Forest, composite scoring, feature-grounded reason codes, evaluation suite (`train_pipeline.py`) | Leakage tests pass; real metrics generated once `data/raw/creditcard.csv` is present |
| **3** | SQLite Persistence | Schema (`model_runs`, `transactions`, `risk_assessments`, `review_notes`), WAL-mode parameterized repository, `seed_database.py` (test split only) | Repository tests pass; pagination/filtering verified |
| **4** | Backend API | `/api/v1/overview`, `/transactions`, `/transactions/{id}`, `/review`, `/score`, `/evaluation`, safe exception handling, request-ID logging | API `TestClient` suite + OpenAPI `/docs` pass |
| **5** | Frontend Core & Overview | Layout, persistent POC disclaimer banner, typed API client, Dashboard Overview page (KPIs, risk band chart, score histogram, high-risk list) | Lint, Vitest, build pass; live API integration |
| **6** | Investigation Workflow | Transactions Explorer (search/filter/sort/pagination) + Transaction Detail page (score breakdown, non-probability labels, reason codes, PCA z-scores, review notes) | Click-path verified end-to-end against live backend |
| **7** | Evaluation UI & QA | Model Evaluation page (model comparison table, Recharts PR curve, confusion matrix, false-positive analysis, documented weights & split summary) | Full backend + frontend QA suites pass |
| **8** | Release Readiness | Updated `README.md`/docs with real measured metrics, Git hygiene check (no data/DB/models/secrets tracked), clean-start demo rehearsal | Ready for live demo & public GitHub repo |

## Explicitly Deferred (Post-POC)

- Synthetic payment-event generator and graph/entity intelligence (`NetworkX`).
- PostgreSQL, Docker Compose, authentication/RBAC, multi-tenancy.
- XGBoost, SHAP, drift monitoring, and online retraining pipelines.
- Live payment gateway integration or automated block/approve decisioning.
