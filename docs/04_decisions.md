# Architecture Decision Records

## ADR-001: Independent product identity

**Decision:** Build CreditGuard as an independent prototype. Beast Insights is a potential evaluation audience, not the owner, sponsor, customer, or integration partner unless a formal agreement exists.

**Reason:** Keeps the product reusable and avoids implying affiliation or access.

## ADR-002: ML engine before application

**Decision:** Build data pipelines and evaluate models before the full API/dashboard.

**Reason:** Reduces the risk of polishing a UI around an unvalidated model.

## ADR-003: Separate benchmark and synthetic schemas

**Decision:** Keep ULB PCA benchmark data separate from synthetic payment-event data with explicit adapters.

**Reason:** Prevents false semantic mappings and makes limitations clear.

## ADR-004: Human-review recommendations only

**Decision:** Initial outputs recommend investigation; they do not authorize, decline or block payments.

**Reason:** Model validation, operational controls and governance are not yet established.

## ADR-005: Python 3.11

**Decision:** Target Python 3.11 (also allow 3.12).

**Reason:** Mature compatibility across common ML packages and macOS development environments.

## ADR-006: 8-Day POC Scope, SQLite, and Test-Split-Only Seeding

**Decision:** For the 8-day locally demonstrable POC, use SQLite (WAL mode, parameterized queries) instead of PostgreSQL, trim optional/heavy dependencies (`xgboost`, `imbalanced-learn`, `matplotlib`, `seaborn`), keep the ML scope strictly on the public ULB dataset (`LogisticRegression`, `RandomForestClassifier`, `IsolationForest`), and build the UI with React + TypeScript + Vite + Tailwind CSS + Recharts. Seed the demo SQLite database with **only** the untouched chronological test split (~42,721 rows on the full dataset).

**Reason:** Minimizes setup friction, eliminates unnecessary native dependencies on macOS arm64, ensures zero leakage between training/validation and the demo investigation database, and focuses effort on a verified end-to-end product.
