# CreditGuard

Independent ML-powered transaction risk intelligence proof of concept (8-day POC build).

CreditGuard is **not** an official product of Beast Insights, has no affiliation with or access to Beast systems or data, and does **not** process, approve, decline, or block real payments. All outputs are human-review investigation recommendations.

## Current Status (Day 2 Complete)

Day 1 established the repository foundation, project rules, dependency trim, ULB dataset loader/validator/chronological splitter, FastAPI backend skeleton with health endpoint, React + TypeScript + Vite frontend skeleton, and initial unit tests.

Day 2 completes dataset ingestion, strict schema/data-quality validation, exploratory data analysis (`scripts/run_day2_eda.py`), and verified chronological 70/15/15 splitting against the local public ULB dataset (`data/raw/creditcard.csv`, `284,807` rows, `492` fraud records, `0.1727%` prevalence). See [`docs/data_dictionary.md`](docs/data_dictionary.md), [`docs/data_quality_report.md`](docs/data_quality_report.md), [`docs/dataset_manifest.md`](docs/dataset_manifest.md), and [`docs/handoffs/day-2-report.md`](docs/handoffs/day-2-report.md).

**No fraud model has been trained yet.** Agreed schedule ([`docs/06_8_day_poc_plan.md`](docs/06_8_day_poc_plan.md)): Day 2 dataset validation & EDA (done) → Day 3 Logistic Regression & Random Forest → Day 4 Isolation Forest & combined risk engine → Day 5 FastAPI & SQLite → Day 6 Frontend integration → Day 7 QA & security → Day 8 Release & demo.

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

### Start the backend API

```bash
source .venv/bin/activate
uvicorn creditguard.api.main:app --reload --host 127.0.0.1 --port 8000
```

- Health check: `http://127.0.0.1:8000/api/v1/health`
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
- `src/creditguard/`:
  - `config.py`: Typed `pydantic-settings` environment configuration.
  - `data/`: ULB CSV loader, schema/quality validator, and leakage-safe chronological splitter (`70/15/15`).
  - `api/`: FastAPI app factory, safe error handling, request-ID logging, and `/api/v1/health`.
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
