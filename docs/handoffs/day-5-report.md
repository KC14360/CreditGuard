# CreditGuard — Day 5 Handoff Report (FastAPI + SQLite)

- **Date:** 2027-01-01
- **Baseline verified:** `4e96c2d31a16c00df7a628c642660237d3c12f97` (`feat(ml): implement Day 4 anomaly detection and combined risk engine`, clean working tree)
- **Scope completed:** SQLite WAL persistence (`transactions` and `risk_assessments`), startup loading and validation of both Day 3 RF and Day 4 Isolation Forest artifacts once during FastAPI lifespan, strict 30-feature Pydantic v2 schema validation, all 7 requested `/api/v1` endpoints, reconciled `0.70 RF / 0.30 Isolation Forest` configuration, pagination, request IDs, sanitized errors, comprehensive unit/integration tests, real-artifact smoke test, and documentation updates.
- **Out-of-scope untouched:** **No** changes to Day 3/4 ML code (`src/creditguard/ml/*`), models, thresholds, saved artifacts, `frontend/`, or PostgreSQL/external services. **No** retraining performed. **No** commits or pushes performed.

---

## 1. Files Created & Modified

### Created
- [`src/creditguard/db/__init__.py`](../../src/creditguard/db/__init__.py) — Public DB exports.
- [`src/creditguard/db/database.py`](../../src/creditguard/db/database.py) — WAL-mode SQLite connection manager (`foreign_keys=ON`, `busy_timeout=5000`, commit/rollback, sanitized `DatabaseError`) and idempotent `initialize_database()` schema/index setup.
- [`src/creditguard/db/repository.py`](../../src/creditguard/db/repository.py) — Parameterized `TransactionRepository` (`save_scored_transaction`, atomic `save_scored_batch`, paginated/filtered `list_transactions`, `get_transaction_detail`, and `get_dashboard_summary`).
- [`src/creditguard/api/services.py`](../../src/creditguard/api/services.py) — `LoadedRiskEngineService` and `load_risk_engine_service()` loading Day 3 + Day 4 artifacts once and delegating scoring directly to Day 4's `score_with_risk_artifacts()` (zero duplicated ML logic).
- [`src/creditguard/api/routes/model.py`](../../src/creditguard/api/routes/model.py) — `GET /api/v1/model/info`.
- [`src/creditguard/api/routes/transactions.py`](../../src/creditguard/api/routes/transactions.py) — `POST /api/v1/transactions/score`, `POST /api/v1/transactions/score/batch`, `GET /api/v1/transactions`, and `GET /api/v1/transactions/{transaction_id}`.
- [`src/creditguard/api/routes/dashboard.py`](../../src/creditguard/api/routes/dashboard.py) — `GET /api/v1/dashboard/summary`.
- [`tests/test_api_day5.py`](../../tests/test_api_day5.py) — Comprehensive Day 5 API, startup, persistence, atomic rollback, validation, pagination, dashboard, and error-handling test suite.
- [`docs/handoffs/day-5-report.md`](day-5-report.md) — This handoff report.

### Modified
- [`src/creditguard/config.py`](../../src/creditguard/config.py) — Replaced legacy 3-model weights (`0.50 RF / 0.30 LR / 0.20 ISO`) with `weight_rf=0.70`, `weight_iso=0.30` (removed `weight_lr`); added `medium_risk_threshold=30.0`, `high_risk_threshold=60.0`, artifact filename fields, and resolved path properties; validated weight sum and threshold ordering.
- [`.env.example`](../../.env.example) — Reconciled `CREDITGUARD_WEIGHT_RF=0.70`, `CREDITGUARD_WEIGHT_ISO=0.30`, removed `CREDITGUARD_WEIGHT_LR`, and added risk-band threshold defaults.
- [`src/creditguard/api/schemas.py`](../../src/creditguard/api/schemas.py) — Added strict 30-feature `TransactionFeatures` (`extra="forbid"`, rejects booleans, strings, `None`, `NaN`, `Infinity`, negative `Time`/`Amount`) plus request/response schemas and `ValidationIssue`.
- [`src/creditguard/api/routes/health.py`](../../src/creditguard/api/routes/health.py) — Preserves `"ok"` before lifespan; reports `"degraded"` if lifespan completed with DB or model startup failure.
- [`src/creditguard/api/main.py`](../../src/creditguard/api/main.py) — Added FastAPI `lifespan` initializing SQLite and loading both ML artifacts once; mounted `model`, `transactions`, and `dashboard` routers; added sanitized `RequestValidationError` (`422`), `HTTPException` (`404`/etc.), `ModelUnavailableError` (`503`), and `DatabaseError` (`503`) handlers with `X-Request-ID`.
- [`tests/test_config.py`](../../tests/test_config.py) — Updated tests for reconciled `0.70 / 0.30` config weights, absence of `weight_lr`, and threshold ordering validation.
- [`README.md`](../../README.md) — Updated status to Day 5 Complete, documented live endpoints, and updated the repository map.

---

## 2. SQLite Schema & Persistence Guarantees

- **Database engine:** Python stdlib `sqlite3`, WAL mode (`PRAGMA journal_mode = WAL`), `PRAGMA foreign_keys = ON`, `PRAGMA busy_timeout = 5000`, parameterized `?` queries only.
- **`transactions`:** `id` (PK), `external_ref`, `source`, `feature_time` (`CHECK >= 0`), `amount` (`CHECK >= 0`), `features_json` (all 30 ordered ULB features), `created_at` (ISO-8601 UTC).
- **`risk_assessments`:** `id` (PK), `transaction_id` (FK → `transactions.id ON DELETE CASCADE`), `raw_rf_score`, `supervised_score`, `raw_anomaly_score`, `anomaly_score`, `risk_score`, `risk_band` (`CHECK IN ('Low','Medium','High')`), `human_review_recommendation`, `outside_train_time_range` (`0/1`), `reason_codes_json`, `supervised_model_version`, `anomaly_model_version`, `risk_engine_version`, `supervised_weight`, `anomaly_weight`, `medium_threshold`, `high_threshold`, `is_calibrated_probability` (`CHECK = 0`), `score_type`, `scored_at` (ISO-8601 UTC), `request_id`.
- **Indexes:** `transaction_id`, `risk_band`, `scored_at DESC`, `risk_score DESC`.
- **Atomicity:** Single and batch inserts execute inside a single SQLite transaction; any failure rolls back the entire batch (verified by regression test).

---

## 3. Implemented API Endpoints

| Method | Path | Purpose | Status Codes |
|---|---|---|---|
| `GET` | `/api/v1/health` | Service readiness, artifact & DB status | `200` (`ok` or `degraded`) |
| `GET` | `/api/v1/model/info` | Loaded Day 3/4 versions, weights, bands, normalizer summary | `200`, `503` |
| `POST` | `/api/v1/transactions/score` | Validate, score (Day 4 engine), and persist 1 transaction | `201`, `422`, `503` |
| `POST` | `/api/v1/transactions/score/batch` | Validate, score, and atomically persist 1–500 transactions | `201`, `422`, `503` |
| `GET` | `/api/v1/transactions` | Paginated list (`limit` 1–100, `offset` >= 0, optional `risk_band`) | `200`, `422`, `503` |
| `GET` | `/api/v1/transactions/{transaction_id}` | Transaction detail including all 30 persisted features | `200`, `404`, `422`, `503` |
| `GET` | `/api/v1/dashboard/summary` | Aggregated counts, band breakdown, score stats, top reason codes | `200`, `503` |

---

## 4. Verification Results

- **`.venv/bin/pytest -q`:** **`100 passed, 6 warnings in 3.66s`** *(1 pre-existing `StarletteDeprecationWarning` from `fastapi/testclient.py`; 5 benign `UserWarning`s from tiny synthetic `IsolationForest` test fixtures where `max_samples=256 > n_samples`)*.
- **`.venv/bin/ruff check .`:** **`All checks passed!`**.
- **`git diff --check`:** clean (exit code `0`).
- **Real-artifact startup smoke test (temporary SQLite DB in `TemporaryDirectory`, `data/` and `models/` untouched):**
  - Loaded `models/supervised_v1.0.0_random_forest_original.joblib` and `models/risk_engine_v1.0.0_isolation_forest.joblib` once during lifespan.
  - Verified `GET /api/v1/health` (`status="ok"`, `active_model_loaded=True`), `GET /api/v1/model/info` (`weights: 0.70 / 0.30`), `POST /api/v1/transactions/score` (`201`, `band=Low`, `risk_score=0.986899`, `is_calibrated_probability=False`), `GET /api/v1/transactions` (`total=1`), and `GET /api/v1/dashboard/summary` (`total_transactions=1`).
  - Verified OpenAPI paths: `['/', '/api/v1/dashboard/summary', '/api/v1/health', '/api/v1/model/info', '/api/v1/transactions', '/api/v1/transactions/score', '/api/v1/transactions/score/batch', '/api/v1/transactions/{transaction_id}']`.

---

## 5. Limitations & Notes for Day 6

1. **No test-split DB seeding script run in this milestone:** The Day 5 prompt focused on live API + SQLite scoring/persistence (`POST /score`, `POST /score/batch`) rather than bulk-seeding `data/creditguard.db` with the `42,721`-row test split. If Day 6 demo UX wants pre-populated rows from the untouched test split, add a dedicated explicit seeding script strictly for the chronological test split (`42,721` rows) without touching train or validation.
2. **Legacy config note resolved:** `weight_lr` has been removed from `Settings` and `.env.example`; LR is not included in the combined score.
3. **No authentication / rate limiting:** Out of scope for local 8-day POC; bind to `127.0.0.1` only.
4. **No frontend changes:** Frontend remains untouched and ready to integrate on Day 6.
5. **Commit/push status:** **Not committed and not pushed** — stopped awaiting review and approval before Git operations.
