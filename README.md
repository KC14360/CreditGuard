# CreditGuard

Independent ML-powered transaction risk intelligence proof of concept (8-day POC build).

CreditGuard is **not** an official product of Beast Insights, has no affiliation with or access to Beast systems or data, and does **not** process, approve, decline, or block real payments. All outputs are human-review investigation recommendations.

## Current Status (Day 5 Complete)

- **Day 1 — Complete:** Repository foundation, project rules, dependency trim, ULB loader/validator/chronological splitter, FastAPI health backend skeleton, React + TypeScript + Vite frontend skeleton, and initial unit tests.
- **Day 2 — Complete:** Dataset ingestion, strict schema/data-quality validation, exploratory data analysis (`scripts/run_day2_eda.py`), cross-partition duplicate audit, and verified Alt A chronological 70/15/15 split (`data/raw/creditcard.csv`, `284,807` rows, `492` fraud, `0.1727%` prevalence; `199,364` train / `42,722` validation / `42,721` test). See [`docs/data_dictionary.md`](docs/data_dictionary.md), [`docs/data_quality_report.md`](docs/data_quality_report.md), [`docs/dataset_manifest.md`](docs/dataset_manifest.md), [`docs/handoffs/day-2-report.md`](docs/handoffs/day-2-report.md), and [`docs/handoffs/day-2-review-corrections.md`](docs/handoffs/day-2-review-corrections.md).
- **Day 3 — Complete:** Supervised fraud classification (`scripts/train_pipeline.py`) comparing **Logistic Regression** (`StandardScaler` + `class_weight="balanced"`) and **Random Forest** (`class_weight="balanced_subsample"`) across **original vs deduplicated** training splits (feature columns only, zero `Class` peeking) with **validation-only** model and threshold selection.
  - **Selected model:** Random Forest (`original` training split, `199,364` rows), validation-selected threshold **`0.30`**.
  - **Final untouched test metrics (`42,721` rows, `52` fraud, single evaluation):** Test AP **`0.778132`**, Test F1 **`0.795918`** (ROC-AUC `0.936066`, Precision `0.847826`, Recall `0.750000`, `46` predicted positives, `FP=7`, `FN=13`).
  - **Terminology note:** Outputs are **uncalibrated model scores, not fraud probabilities**, and are human-review triage recommendations only.
  - See [`docs/model_evaluation.md`](docs/model_evaluation.md), [`docs/handoffs/day-3-report.md`](docs/handoffs/day-3-report.md), and [`docs/handoffs/day-3-final-review.md`](docs/handoffs/day-3-final-review.md).
- **Day 4 — Complete:** Legitimate-only `IsolationForest` anomaly detector (`198,980` legitimate training rows; `384` fraud rows excluded) and combined transaction-risk engine (`scripts/run_day4_risk_engine.py`), preserving the Day 3 RF artifact byte-for-byte.
  - **Normalization & POC formula:** Linear rescaling of Day 3 RF `[0, 1] -> [0, 100]` and percentile min-max scaling (`p1`–`p99` of legitimate training scores, clipped) for `-score_samples(X)`. Combined triage score: `risk_score = 0.70 * supervised_score + 0.30 * anomaly_score` (POC assumption; **not** a calibrated fraud probability).
  - **Bands (`Low < 30`, `Medium 30–59.9999`, `High >= 60`) & explainability:** Feature-grounded reason codes with zero fabricated real-world PCA semantics and human-review-only recommendations.
  - **Key measured metrics:** Validation combined AP **`0.838048`** / ROC-AUC **`0.963909`** (ISO AP `0.026674`; `Low=42,042 / Medium=640 / High=40`, `High` `40/40` fraud). Read-only test combined AP **`0.761422`** / ROC-AUC **`0.952601`** (ISO AP `0.029523`; `Low=42,277 / Medium=409 / High=35`, `High` `35/35` fraud).
  - See [`docs/model_evaluation.md`](docs/model_evaluation.md) (Section 8) and [`docs/handoffs/day-4-report.md`](docs/handoffs/day-4-report.md).
- **Day 5 — Complete:** FastAPI + SQLite (WAL mode, parameterized SQL only) integration reusing preserved Day 3 RF and Day 4 Isolation Forest artifacts loaded once during app startup.
  - **Config reconciled:** Legacy 3-model weights (`0.50 / 0.30 / 0.20`) replaced with Day 4's two-signal weights (`weight_rf=0.70`, `weight_iso=0.30`; `weight_lr` removed — LR is not added to the combined score) plus configurable `medium_risk_threshold=30.0` and `high_risk_threshold=60.0`.
  - **Live API endpoints (`/api/v1`):** `GET /health`, `GET /model/info`, `POST /transactions/score`, `POST /transactions/score/batch`, `GET /transactions` (paginated + `risk_band` filter), `GET /transactions/{transaction_id}`, and `GET /dashboard/summary`.
  - **Validation & safety:** Strict 30-feature Pydantic v2 schema (`extra="forbid"`, rejects missing/extra/prohibited/bool/string/`None`/`NaN`/`Infinity`/negative `Time` or `Amount`), atomic batch SQLite rollback, `X-Request-ID` tracing, and sanitized `422`/`404`/`500`/`503` error payloads.
  - See [`docs/handoffs/day-5-report.md`](docs/handoffs/day-5-report.md).
- **Day 6–8 — Upcoming:** Day 6 Frontend integration → Day 7 QA & security → Day 8 Release & demo ([`docs/06_8_day_poc_plan.md`](docs/06_8_day_poc_plan.md)).

## Prerequisites

- **Python:** `3.11` or `3.12` (verified on `3.11.0`)
- **Node.js:** `20+` and `npm` (verified on `v20.20.2` / `10.8.2`)
- **Git**

## Setup (macOS / Linux)

### 1. Backend environment

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e ".[dev]"
cp .env.example .env   # optional; defaults match .env.example
```

### 2. Frontend environment

```bash
cd frontend
npm install
cp .env.example .env   # optional; defaults to http://127.0.0.1:8000/api/v1
cd ..
```

### 3. ULB Dataset (Local Only — Never Commit)

Download the public ULB Credit Card Fraud Detection dataset (`creditcard.csv`) directly from an authorized source and place it at:

```text
data/raw/creditcard.csv
```

See [`DATA_NOTICE.md`](DATA_NOTICE.md) and [`docs/dataset_manifest.md`](docs/dataset_manifest.md) for provenance, schema details, and separate dataset licensing. Raw datasets are **not** covered by CreditGuard's MIT code license and are Git-ignored.

## Running Locally

### Run Day 2 EDA & Split Verification

```bash
.venv/bin/python scripts/run_day2_eda.py
```

Writes local Git-ignored JSON reports under `reports/` (`data_validation.json`, `eda_summary.json`, `split_summary.json`).

### Run Day 3 Supervised Training Pipeline

```bash
.venv/bin/python scripts/train_pipeline.py
```

Trains Logistic Regression and Random Forest on original and deduplicated training splits, selects the winning model and threshold on validation only, evaluates once on the untouched test split, saves the versioned `joblib` artifact and manifest under Git-ignored `models/`, and writes JSON reports under Git-ignored `reports/` (`day3_model_comparison.json`, `day3_evaluation_summary.json`, `day3_duplicate_experiment.json`).

### Run Day 4 Isolation Forest & Combined Risk Engine

```bash
.venv/bin/python scripts/run_day4_risk_engine.py
```

Loads the preserved Day 3 RF artifact read-only, fits `IsolationForest` strictly on legitimate training rows (`198,980`), normalizes both signals to `0–100`, computes the `0.70 / 0.30` triage score, assigns `Low`/`Medium`/`High` bands with human-review recommendations and feature-grounded reason codes, saves the versioned artifact/manifest under Git-ignored `models/`, and writes `reports/day4_anomaly_summary.json` and `reports/day4_risk_engine_summary.json`.

### Start the backend API

```bash
source .venv/bin/activate
uvicorn creditguard.api.main:app --reload --host 127.0.0.1 --port 8000
```

- Health check: `http://127.0.0.1:8000/api/v1/health`
- Model metadata: `http://127.0.0.1:8000/api/v1/model/info`
- Single / batch scoring: `POST /api/v1/transactions/score`, `POST /api/v1/transactions/score/batch`
- Persisted transactions: `GET /api/v1/transactions`, `GET /api/v1/transactions/{transaction_id}`
- Dashboard summary: `GET /api/v1/dashboard/summary`
- Interactive OpenAPI docs: `http://127.0.0.1:8000/docs`

### Start the frontend dashboard

In a second terminal:

```bash
cd frontend
npm run dev
```

- Dashboard URL: `http://localhost:5173`

## Verification Commands

```bash
# Backend
.venv/bin/python scripts/check_environment.py
.venv/bin/python -m creditguard
.venv/bin/pytest -v
.venv/bin/ruff check .

# Frontend
npm --prefix frontend run lint
npm --prefix frontend test
npm --prefix frontend run build
```

## Repository Map

- `AGENTS.md`: Non-negotiable engineering, ML honesty, privacy, and verification rules.
- `LICENSE`: MIT License for **original CreditGuard code only**.
- `DATA_NOTICE.md`: Separate attribution and licensing notice for the ULB dataset.
- `docs/`: Product requirements, architecture, data contract, ADRs (`ADR-001`–`ADR-006`), [`docs/dataset_manifest.md`](docs/dataset_manifest.md), and [`docs/06_8_day_poc_plan.md`](docs/06_8_day_poc_plan.md).
- `scripts/`:
  - `check_environment.py`: Python / dependency environment check.
  - `run_day2_eda.py`: Day 2 validation, EDA, and chronological split summary runner.
  - `train_pipeline.py`: Day 3 supervised fraud classification training and evaluation runner.
  - `run_day4_risk_engine.py`: Day 4 legitimate-only Isolation Forest and combined risk-engine runner.
- `src/creditguard/`:
  - `config.py`: Typed `pydantic-settings` environment configuration (reconciled `0.70` RF / `0.30` Isolation Forest weights, risk-band thresholds, artifact filenames, split ratios).
  - `db/`: SQLite WAL connection management and idempotent schema (`database.py`) plus parameterized atomic repository (`repository.py`) for `transactions` and `risk_assessments`.
  - `data/`: ULB CSV loader, schema/quality validator, EDA, duplicate audit, and leakage-safe chronological splitter (`70/15/15`, Alt A).
  - `ml/`: Day 3 supervised pipelines/artifacts/evaluation plus Day 4 legitimate-only `IsolationForest` (`anomaly.py`), combined triage scoring/bands/reason codes (`risk_engine.py`), risk artifact persistence (`risk_artifacts.py`), and orchestration (`day4_pipeline.py`).
  - `api/`: FastAPI app factory with lifespan startup loading (`main.py`), Day 3/4 artifact service (`services.py`), strict 30-feature Pydantic v2 schemas (`schemas.py`), and routes (`health.py`, `model.py`, `transactions.py`, `dashboard.py`).
- `frontend/`: React + TypeScript + Vite + Tailwind CSS + Recharts skeleton (with ESLint and Vitest).
- `tests/`: Automated Python tests (data validation fixtures are explicitly synthetic unit-test inputs only).
- `data/`, `models/`, `reports/`: Git-ignored local workspaces for datasets, model artifacts, and generated reports.

## Key ML & Governance Rules

1. Never store, accept, log, or commit PAN, CVV, PIN, track data, passwords, raw credentials, or unnecessary PII.
2. Never interpret anonymized ULB PCA columns (`V1`–`V28`) as merchant, customer, location, or device attributes.
3. Anomaly scores (Isolation Forest) are **not** fraud probabilities; composite scores are **triage indices**, not probabilities.
4. Keep `Class` strictly as ground-truth evaluation metadata—never as a model input.
5. **SQLite demo DB seeding policy (Day 5 — FastAPI and SQLite):** Seed **only** the untouched chronological **test split** (`42,721` rows on the verified `284,807`-row ULB dataset under Alt A strict timestamp separation). Never insert train or validation rows into the demo database or tune thresholds/weights on the test split.
6. Never commit datasets (`*.csv`), databases (`*.db`, `*.sqlite*`), model binaries (`*.joblib`, `*.pkl`), secrets (`.env`), or generated reports.
