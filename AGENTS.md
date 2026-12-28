# AGENTS.md — CreditGuard Project Rules

CreditGuard is an independent ML-powered transaction risk intelligence POC (8-day build). It is **not** affiliated with Beast Insights and has no authorized connection to Beast systems or live payment gateways.

## Non-Negotiable Rules

1. **No fabricated data or metrics:** Never invent dataset fields, business facts, real-world meanings for ULB PCA columns (`V1`–`V28`), synthetic results presented as real performance evidence, or unmeasured metrics.
2. **Honest risk terminology:**
   - Anomaly scores (e.g., Isolation Forest) are **not** fraud probabilities.
   - Composite risk scores blend supervised probabilities with an anomaly index and must be labeled as **triage scores**, not probabilities.
   - Do not treat every declined transaction or chargeback as confirmed fraud.
3. **Human-review only:** Never automatically block, approve, or decline payments. All outputs are investigation recommendations.
4. **No sensitive payment data:** Never request, store, log, accept in API schemas, or commit PAN, CVV, PIN, track data, passwords, raw credentials, or unnecessary PII.
5. **Git & artifact hygiene:** Never commit datasets (`*.csv`), databases (`*.db`, `*.sqlite*`), model binaries (`*.joblib`, `*.pkl`), secrets (`.env`), generated reports, or `node_modules/`.
6. **Safe API errors:** Never expose internal Python tracebacks or sensitive payloads in API responses.
7. **No silent mock fallbacks:** The frontend must query the real backend API and surface clear error states if unavailable. Any test/demo fixtures must be explicitly labeled.
8. **Stay in scope:** Keep all work inside the CreditGuard repository.

## ML & Evaluation Discipline

- Expected local ULB dataset path: `data/raw/creditcard.csv` (see `DATA_NOTICE.md` and `docs/dataset_manifest.md`).
- **Time-aware chronological split:** Sort by `Time` before splitting (70% train / 15% val / 15% test).
- **Zero leakage:** Fit scalers, imputers, and `IsolationForest` on train only. Tune thresholds/weights on validation only. Never tune on the test split.
- **SQLite demo database rule:** Seed **only** the untouched chronological **test split** (~42,721 rows on the full 284,807-row ULB dataset). Never insert train or validation rows into the demo investigation DB. Keep `Class` strictly as ground-truth evaluation metadata—never as a model input.
- **Explainability:** Reason codes must derive strictly from observed features, train-set distributions, and model outputs.

## Architecture & Tech Stack

- **Backend:** Python 3.11/3.12, FastAPI, Pydantic v2 (`pydantic-settings`), Pandas, NumPy, Scikit-learn, Joblib, SQLite (WAL mode, parameterized queries only).
- **Frontend:** React, TypeScript, Vite, Tailwind CSS, Recharts, ESLint, Vitest.
- **Quality:** `pytest`, `ruff`, `eslint`, `vitest`, `vite build`.

## Verification Rules

- Run relevant checks after each milestone and report **only** checks actually executed.
- Do not install unnecessary dependencies or overengineer beyond the 8-day MVP scope.
- Keep `README.md` and `docs/` synchronized with implementation.
