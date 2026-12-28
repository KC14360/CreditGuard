import {
  ArrowRight,
  BarChart3,
  Clock,
  Cpu,
  Database,
  FileSearch,
  Layers,
  ShieldCheck,
} from "lucide-react";
import type { HealthResponse } from "../api/health";
import type { NavSection } from "../types/navigation";
import {
  EmptyPanel,
  MetricCell,
  SectionHeader,
  SkeletonBlock,
  StatusDot,
} from "../components/ui/DataPrimitives";

interface OverviewViewProps {
  health: HealthResponse | null;
  healthLoading: boolean;
  healthError: string | null;
  onNavigate: (section: NavSection) => void;
}

const QUEUE_COLUMNS = [
  "Transaction ID",
  "Amount",
  "Risk Score",
  "Risk Band",
  "Model Signal",
  "Investigation Status",
];

export function OverviewView({
  health,
  healthLoading,
  healthError,
  onNavigate,
}: OverviewViewProps) {
  const datasetReady = Boolean(health?.dataset_present);
  const dbReady = Boolean(health?.database_present);
  const modelReady = Boolean(health?.active_model_loaded);

  return (
    <div className="divide-y divide-cg-border">
      {/* Page title strip */}
      <div className="flex flex-wrap items-center justify-between gap-3 bg-cg-surface px-4 py-3 sm:px-5">
        <div>
          <h1 className="text-[15px] font-semibold tracking-tight text-cg-text">
            Risk Operations Overview
          </h1>
          <p className="mt-0.5 text-[11px] text-cg-text-secondary">
            Chronological test-split monitoring, triage distribution, and analyst queue state.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => onNavigate("investigations")}
            className="inline-flex items-center gap-1.5 rounded-[2px] bg-cg-primary px-2.5 py-1 text-[11px] font-medium text-white transition-colors hover:bg-cg-primary-hover"
          >
            <FileSearch className="h-3.5 w-3.5" />
            Open Investigation View
          </button>
          <button
            type="button"
            onClick={() => onNavigate("model-intelligence")}
            className="inline-flex items-center gap-1.5 rounded-[2px] border border-cg-border-strong bg-cg-surface-subtle px-2.5 py-1 text-[11px] font-medium text-cg-text transition-colors hover:bg-cg-surface-muted"
          >
            Model Intelligence
            <ArrowRight className="h-3 w-3 text-cg-text-secondary" />
          </button>
        </div>
      </div>

      {/* A. Risk summary horizontal ledger strip */}
      <section aria-label="Risk summary">
        <div className="grid grid-cols-2 divide-x divide-y divide-cg-border bg-cg-surface md:grid-cols-4 md:divide-y-0">
          <MetricCell
            label="Total Transactions"
            value="—"
            caption={dbReady ? "Awaiting overview API" : "Test split not seeded yet"}
            tone="sage"
            loading={healthLoading}
          />
          <MetricCell
            label="High-Risk"
            value="—"
            caption="Triage score ≥ 70 (review queue)"
            tone="high"
            loading={healthLoading}
          />
          <MetricCell
            label="Medium-Risk"
            value="—"
            caption="Triage score 30–69 (elevated)"
            tone="medium"
            loading={healthLoading}
          />
          <MetricCell
            label="Low-Risk"
            value="—"
            caption="Triage score < 30 (baseline)"
            tone="low"
            loading={healthLoading}
          />
        </div>
      </section>

      {/* Main asymmetric grid: Activity + Queue (left) / Model & Runtime rail (right) */}
      <div className="grid grid-cols-1 divide-y divide-cg-border xl:grid-cols-12 xl:divide-x xl:divide-y-0">
        <div className="divide-y divide-cg-border xl:col-span-8">
          {/* B. Compact Risk activity band with non-numeric structural placeholders */}
          <section aria-label="Risk activity">
            <SectionHeader
              title="Risk Activity"
              subtitle="Layout placeholders only — panels populate strictly from scored test-split records once available."
            />
            <div className="grid grid-cols-1 divide-y divide-cg-border md:grid-cols-3 md:divide-x md:divide-y-0">
              <div className="flex flex-col bg-cg-surface">
                <div className="flex items-center justify-between border-b border-cg-border px-3.5 py-2">
                  <span className="flex items-center gap-1.5 text-[10px] font-semibold uppercase tracking-wider text-cg-text-secondary">
                    <Clock className="h-3 w-3 text-cg-primary" />
                    Activity Over Time
                  </span>
                  <span className="font-mono text-[9px] text-cg-text-muted">ULB Time (s)</span>
                </div>
                <div className="cg-empty-grid flex flex-col justify-between gap-2 px-3.5 py-3">
                  {/* Non-numeric wireframe baseline placeholder */}
                  <svg
                    viewBox="0 0 180 34"
                    className="h-8 w-full"
                    aria-hidden="true"
                  >
                    <line
                      x1="0"
                      y1="28"
                      x2="180"
                      y2="28"
                      stroke="#C2C5B9"
                      strokeWidth="1"
                    />
                    <line
                      x1="0"
                      y1="14"
                      x2="180"
                      y2="14"
                      stroke="#D9DAD1"
                      strokeWidth="1"
                      strokeDasharray="3 3"
                    />
                  </svg>
                  <div>
                    <p className="text-[11px] font-semibold text-cg-text">No time-series data</p>
                    <p className="mt-0.5 text-[10px] leading-snug text-cg-text-secondary">
                      Awaiting seeded test-split volume by elapsed seconds.
                    </p>
                  </div>
                </div>
              </div>

              <div className="flex flex-col bg-cg-surface">
                <div className="flex items-center justify-between border-b border-cg-border px-3.5 py-2">
                  <span className="flex items-center gap-1.5 text-[10px] font-semibold uppercase tracking-wider text-cg-text-secondary">
                    <BarChart3 className="h-3 w-3 text-cg-risk-medium" />
                    Risk Distribution
                  </span>
                  <span className="font-mono text-[9px] text-cg-text-muted">0–100 Triage</span>
                </div>
                <div className="cg-empty-grid flex flex-col justify-between gap-2 px-3.5 py-3">
                  <svg
                    viewBox="0 0 180 34"
                    className="h-8 w-full"
                    aria-hidden="true"
                  >
                    <line x1="0" y1="28" x2="180" y2="28" stroke="#C2C5B9" strokeWidth="1" />
                    {[12, 34, 56, 78, 100, 122, 144].map((x) => (
                      <rect
                        key={x}
                        x={x}
                        y="22"
                        width="14"
                        height="6"
                        fill="#E9E9E1"
                        stroke="#C2C5B9"
                        strokeWidth="0.75"
                      />
                    ))}
                  </svg>
                  <div>
                    <p className="text-[11px] font-semibold text-cg-text">No score buckets</p>
                    <p className="mt-0.5 text-[10px] leading-snug text-cg-text-secondary">
                      Requires trained LR, RF, and Isolation Forest runs.
                    </p>
                  </div>
                </div>
              </div>

              <div className="flex flex-col bg-cg-surface">
                <div className="flex items-center justify-between border-b border-cg-border px-3.5 py-2">
                  <span className="flex items-center gap-1.5 text-[10px] font-semibold uppercase tracking-wider text-cg-text-secondary">
                    <Layers className="h-3 w-3 text-cg-text-secondary" />
                    Label Distribution
                  </span>
                  <span className="font-mono text-[9px] text-cg-text-muted">Ground Truth</span>
                </div>
                <div className="cg-empty-grid flex flex-col justify-between gap-2 px-3.5 py-3">
                  <div className="flex h-8 flex-col justify-center gap-1.5" aria-hidden="true">
                    <div className="h-2.5 w-full rounded-[1px] border border-dashed border-cg-border-strong bg-cg-surface-muted/70" />
                    <div className="flex items-center justify-between font-mono text-[9px] text-cg-text-muted">
                      <span>Class 0: —</span>
                      <span>Class 1: —</span>
                    </div>
                  </div>
                  <div>
                    <p className="text-[11px] font-semibold text-cg-text">
                      Ground truth unavailable
                    </p>
                    <p className="mt-0.5 text-[10px] leading-snug text-cg-text-secondary">
                      Evaluation metadata only — never a model input.
                    </p>
                  </div>
                </div>
              </div>
            </div>
          </section>

          {/* C. Investigation queue table */}
          <section aria-label="Investigation queue">
            <SectionHeader
              title="Investigation Queue"
              subtitle="Highest-priority flagged transactions awaiting human review (test split only)."
              action={
                <button
                  type="button"
                  onClick={() => onNavigate("transactions")}
                  className="font-mono text-[10px] font-semibold uppercase tracking-wider text-cg-primary hover:text-cg-primary-hover"
                >
                  Open Ledger →
                </button>
              }
            />
            <div className="overflow-x-auto bg-cg-surface">
              <table className="w-full border-collapse text-left">
                <thead>
                  <tr className="border-b border-cg-border bg-cg-surface-muted">
                    {QUEUE_COLUMNS.map((col) => (
                      <th
                        key={col}
                        scope="col"
                        className="whitespace-nowrap px-4 py-2 font-mono text-[10px] font-semibold uppercase tracking-wider text-cg-text-secondary"
                      >
                        {col}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <td colSpan={QUEUE_COLUMNS.length} className="p-0">
                      <EmptyPanel
                        icon={<Database className="h-4 w-4" />}
                        title="Investigation queue is empty"
                        description="No scored transactions have been ingested yet. Once data/raw/creditcard.csv is validated, trained, and the chronological test split is seeded into SQLite, prioritized cases appear here."
                        meta="Pending: /api/v1/transactions (Day 3–4)"
                      />
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>
          </section>
        </div>

        {/* D. Right-hand Model & Runtime Status rail */}
        <aside className="divide-y divide-cg-border bg-cg-surface xl:col-span-4" aria-label="Model status">
          <section>
            <SectionHeader
              title="Model Status"
              subtitle="Live readiness reported by GET /api/v1/health."
              action={
                <span className="flex items-center gap-1.5 font-mono text-[10px] font-semibold text-cg-text-secondary">
                  <StatusDot tone={healthLoading ? "neutral" : healthError ? "high" : "low"} />
                  {healthLoading ? "SYNC" : healthError ? "OFFLINE" : "LIVE"}
                </span>
              }
            />

            {healthLoading ? (
              <div className="space-y-3 p-4">
                <SkeletonBlock className="h-5 w-3/4" />
                <SkeletonBlock className="h-5 w-1/2" />
                <SkeletonBlock className="h-5 w-2/3" />
                <SkeletonBlock className="h-5 w-4/5" />
              </div>
            ) : (
              <dl className="divide-y divide-cg-border text-[12px]">
                <StatusRow
                  label="Active Model"
                  value={modelReady ? "Ensemble Triage Pipeline" : "Not trained yet"}
                  tone={modelReady ? "sage" : "neutral"}
                />
                <StatusRow
                  label="API / Service Version"
                  value={health ? `v${health.version}` : "Unavailable"}
                  mono
                  tone={health ? "low" : "high"}
                />
                <StatusRow label="Last Evaluation" value="No run recorded" mono tone="neutral" />
                <StatusRow
                  label="Dataset Validation"
                  value={
                    healthError
                      ? "Cannot verify (API offline)"
                      : datasetReady
                        ? "File present (pending check)"
                        : "Missing creditcard.csv"
                  }
                  tone={healthError ? "high" : datasetReady ? "low" : "medium"}
                />
                <StatusRow
                  label="SQLite Demo Store"
                  value={
                    healthError
                      ? "Cannot verify (API offline)"
                      : dbReady
                        ? "Initialized"
                        : "Unseeded (Day 3)"
                  }
                  tone={healthError ? "high" : dbReady ? "low" : "neutral"}
                />
                <StatusRow
                  label="Expected Dataset Path"
                  value={health?.dataset_path ?? "data/raw/creditcard.csv"}
                  mono
                />
              </dl>
            )}
          </section>

          <section>
            <SectionHeader title="Configured Triage Policy" subtitle="Defaults from repository config" />
            <div className="space-y-3 p-4 text-[11px]">
              <div>
                <div className="mb-1.5 flex items-center justify-between font-mono text-[10px]">
                  <span className="text-cg-text-secondary">Composite Weight Allocation</span>
                  <span className="font-semibold text-cg-text">Sum = 1.00</span>
                </div>
                <div className="flex h-2.5 w-full overflow-hidden rounded-[1px] border border-cg-border bg-cg-surface-muted">
                  <div className="h-full w-1/2 bg-cg-chart-rf" title="Random Forest: 0.50" />
                  <div className="h-full w-[30%] bg-cg-chart-lr" title="Logistic Regression: 0.30" />
                  <div className="h-full w-[20%] bg-cg-chart-iso" title="Isolation Forest: 0.20" />
                </div>
                <div className="mt-2 grid grid-cols-3 gap-2 font-mono text-[10px] text-cg-text-secondary">
                  <div>
                    <span className="inline-block h-1.5 w-1.5 bg-cg-chart-rf" /> RF{" "}
                    <span className="font-semibold text-cg-text">0.50</span>
                  </div>
                  <div>
                    <span className="inline-block h-1.5 w-1.5 bg-cg-chart-lr" /> LR{" "}
                    <span className="font-semibold text-cg-text">0.30</span>
                  </div>
                  <div>
                    <span className="inline-block h-1.5 w-1.5 bg-cg-chart-iso" /> ISO{" "}
                    <span className="font-semibold text-cg-text">0.20</span>
                  </div>
                </div>
              </div>

              <div className="flex items-start gap-2 rounded-[2px] border border-cg-risk-low-border bg-cg-primary-soft p-2.5 text-[10px] leading-relaxed text-cg-text-secondary">
                <Cpu className="mt-0.5 h-3.5 w-3.5 shrink-0 text-cg-primary" />
                <span>
                  Isolation Forest produces an uncalibrated{" "}
                  <strong className="text-cg-text">anomaly index</strong>, not a fraud probability.
                  Combined outputs are <strong className="text-cg-text">triage scores</strong>.
                </span>
              </div>
            </div>
          </section>

          <section>
            <SectionHeader title="Governance Checkpoints" />
            <ul className="space-y-2 p-4 text-[11px] text-cg-text-secondary">
              <li className="flex items-start gap-2">
                <ShieldCheck className="mt-0.5 h-3.5 w-3.5 shrink-0 text-cg-risk-low" />
                <span>Chronological split: 70% train / 15% val / 15% untouched test.</span>
              </li>
              <li className="flex items-start gap-2">
                <ShieldCheck className="mt-0.5 h-3.5 w-3.5 shrink-0 text-cg-risk-low" />
                <span>Demo SQLite seeds test split only; zero train/val leakage.</span>
              </li>
              <li className="flex items-start gap-2">
                <ShieldCheck className="mt-0.5 h-3.5 w-3.5 shrink-0 text-cg-risk-low" />
                <span>No PAN, CVV, PIN, or track data permitted in schemas or logs.</span>
              </li>
            </ul>
          </section>
        </aside>
      </div>
    </div>
  );
}

function StatusRow({
  label,
  value,
  mono,
  tone,
}: {
  label: string;
  value: string;
  mono?: boolean;
  tone?: "neutral" | "sage" | "low" | "medium" | "high";
}) {
  return (
    <div className="flex items-center justify-between gap-3 px-4 py-2.5">
      <dt className="text-[11px] text-cg-text-secondary">{label}</dt>
      <dd
        className={`flex items-center gap-1.5 text-right text-[11px] text-cg-text ${
          mono ? "font-mono text-[10px]" : "font-medium"
        }`}
      >
        {tone && <StatusDot tone={tone} />}
        <span className="max-w-[180px] truncate" title={value}>
          {value}
        </span>
      </dd>
    </div>
  );
}
