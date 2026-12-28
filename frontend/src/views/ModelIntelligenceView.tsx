import { Cpu, GitCompare, ShieldCheck } from "lucide-react";
import type { HealthResponse } from "../api/health";
import { EmptyPanel, MetricCell, SectionHeader } from "../components/ui/DataPrimitives";

interface ModelIntelligenceViewProps {
  health: HealthResponse | null;
  healthLoading: boolean;
}

const MODEL_CANDIDATES = [
  {
    model: "Logistic Regression",
    role: "Supervised baseline",
    outputType: "Probability estimate",
    defaultWeight: "0.30",
  },
  {
    model: "Random Forest",
    role: "Supervised candidate",
    outputType: "Probability estimate",
    defaultWeight: "0.50",
  },
  {
    model: "Isolation Forest",
    role: "Unsupervised anomaly detector",
    outputType: "Anomaly index (not prob.)",
    defaultWeight: "0.20",
  },
  {
    model: "Composite Triage Policy",
    role: "Weighted blend",
    outputType: "Triage score (0–100)",
    defaultWeight: "1.00",
  },
];

export function ModelIntelligenceView({ health, healthLoading }: ModelIntelligenceViewProps) {
  return (
    <div className="divide-y divide-cg-border">
      <div className="flex flex-wrap items-center justify-between gap-3 bg-cg-surface px-4 py-3 sm:px-5">
        <div>
          <h1 className="text-[15px] font-semibold tracking-tight text-cg-text">
            Model Intelligence & Evaluation
          </h1>
          <p className="mt-0.5 text-[11px] text-cg-text-muted">
            Leakage-safe benchmark results from the untouched chronological test split. All metrics
            originate exclusively from the backend evaluation API.
          </p>
        </div>
        <span className="inline-flex items-center gap-1.5 rounded-[2px] border border-cg-border-strong bg-cg-surface-muted px-2.5 py-1 font-mono text-[10px] text-cg-text-secondary">
          <Cpu className="h-3 w-3 text-cg-primary" />
          {health?.active_model_loaded ? `Active v${health.version}` : "No evaluation run loaded"}
        </span>
      </div>

      {/* Primary metrics strip */}
      <section aria-label="Evaluation metrics summary">
        <div className="grid grid-cols-2 divide-x divide-y divide-cg-border bg-cg-surface md:grid-cols-4 md:divide-y-0">
          <MetricCell
            label="Precision"
            value="—"
            caption="Flagged true frauds / total flagged"
            tone="sage"
            loading={healthLoading}
          />
          <MetricCell
            label="Recall"
            value="—"
            caption="Detected frauds / total actual frauds"
            tone="low"
            loading={healthLoading}
          />
          <MetricCell
            label="F1 Score"
            value="—"
            caption="Harmonic mean at validation threshold"
            tone="medium"
            loading={healthLoading}
          />
          <MetricCell
            label="PR-AUC"
            value="—"
            caption="Primary metric under class imbalance"
            tone="sage"
            loading={healthLoading}
          />
        </div>
      </section>

      {/* Model comparison + Confusion matrix */}
      <div className="grid grid-cols-1 divide-y divide-cg-border xl:grid-cols-12 xl:divide-x xl:divide-y-0">
        <section className="bg-cg-surface xl:col-span-7">
          <SectionHeader
            title="Model Comparison"
            subtitle="Configured architecture roster; numeric columns remain blank until Day 2 training completes."
          />
          <div className="overflow-x-auto">
            <table className="w-full border-collapse text-left">
              <thead>
                <tr className="border-b border-cg-border bg-cg-surface-muted/70">
                  <th className="px-4 py-2 font-mono text-[10px] font-medium uppercase tracking-wider text-cg-text-secondary">
                    Model
                  </th>
                  <th className="px-4 py-2 font-mono text-[10px] font-medium uppercase tracking-wider text-cg-text-secondary">
                    Role / Output
                  </th>
                  <th className="px-4 py-2 font-mono text-[10px] font-medium uppercase tracking-wider text-cg-text-secondary">
                    Weight
                  </th>
                  <th className="px-4 py-2 font-mono text-[10px] font-medium uppercase tracking-wider text-cg-text-secondary">
                    PR-AUC
                  </th>
                  <th className="px-4 py-2 font-mono text-[10px] font-medium uppercase tracking-wider text-cg-text-secondary">
                    Precision
                  </th>
                  <th className="px-4 py-2 font-mono text-[10px] font-medium uppercase tracking-wider text-cg-text-secondary">
                    Recall
                  </th>
                  <th className="px-4 py-2 font-mono text-[10px] font-medium uppercase tracking-wider text-cg-text-secondary">
                    F1
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y divide-cg-border text-[11px]">
                {MODEL_CANDIDATES.map((item) => (
                  <tr key={item.model} className="hover:bg-cg-surface-subtle">
                    <td className="whitespace-nowrap px-4 py-2.5 font-medium text-cg-text">
                      {item.model}
                    </td>
                    <td className="px-4 py-2.5">
                      <span className="block text-cg-text-secondary">{item.role}</span>
                      <span className="font-mono text-[10px] text-cg-text-muted">
                        {item.outputType}
                      </span>
                    </td>
                    <td className="tabular-nums px-4 py-2.5 font-mono text-cg-text">
                      {item.defaultWeight}
                    </td>
                    <td className="tabular-nums px-4 py-2.5 font-mono text-cg-text-muted">—</td>
                    <td className="tabular-nums px-4 py-2.5 font-mono text-cg-text-muted">—</td>
                    <td className="tabular-nums px-4 py-2.5 font-mono text-cg-text-muted">—</td>
                    <td className="tabular-nums px-4 py-2.5 font-mono text-cg-text-muted">—</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="border-t border-cg-border bg-cg-surface-subtle px-4 py-2.5 text-[10px] text-cg-text-muted">
            Pending endpoint:{" "}
            <code className="font-mono text-cg-text-secondary">GET /api/v1/evaluation</code>
          </div>
        </section>

        {/* Confusion matrix structure */}
        <section className="bg-cg-surface xl:col-span-5">
          <SectionHeader
            title="Confusion Matrix (Test Split)"
            subtitle="Computed strictly at the validation-selected operating threshold."
          />
          <div className="p-4">
            <div className="grid grid-cols-3 gap-px border border-cg-border bg-cg-border text-center font-mono text-[10px]">
              <div className="bg-cg-surface-muted p-2 text-cg-text-muted">Actual \ Pred</div>
              <div className="bg-cg-surface-muted p-2 uppercase text-cg-text-secondary">
                Pred: Legit (0)
              </div>
              <div className="bg-cg-surface-muted p-2 uppercase text-cg-text-secondary">
                Pred: Flag (1)
              </div>

              <div className="flex items-center justify-center bg-cg-surface-muted p-3 uppercase text-cg-text-secondary">
                Actual: 0
              </div>
              <div className="bg-cg-risk-low-bg/45 p-4">
                <p className="text-[10px] text-cg-text-secondary">TN</p>
                <p className="tabular-nums mt-1 text-base font-semibold text-cg-risk-low">—</p>
              </div>
              <div className="bg-cg-risk-medium-bg/55 p-4">
                <p className="text-[10px] text-cg-text-secondary">FP</p>
                <p className="tabular-nums mt-1 text-base font-semibold text-cg-risk-medium">—</p>
              </div>

              <div className="flex items-center justify-center bg-cg-surface-muted p-3 uppercase text-cg-text-secondary">
                Actual: 1
              </div>
              <div className="bg-cg-risk-high-bg/55 p-4">
                <p className="text-[10px] text-cg-text-secondary">FN</p>
                <p className="tabular-nums mt-1 text-base font-semibold text-cg-risk-high">—</p>
              </div>
              <div className="bg-cg-primary-soft/65 p-4">
                <p className="text-[10px] text-cg-text-secondary">TP</p>
                <p className="tabular-nums mt-1 text-base font-semibold text-cg-primary">—</p>
              </div>
            </div>
            <p className="mt-3 text-[10px] leading-relaxed text-cg-text-muted">
              False-positive counts, alert volume per 1,000 transactions, and FP amount
              distributions render here once the backend returns a real evaluation artifact.
            </p>
          </div>
        </section>
      </div>

      {/* Threshold policy + Evaluation methodology */}
      <div className="grid grid-cols-1 divide-y divide-cg-border lg:grid-cols-12 lg:divide-x lg:divide-y-0">
        <section className="bg-cg-surface lg:col-span-6">
          <SectionHeader
            title="Threshold & Risk-Band Information"
            subtitle="Investigation priority tiers (never automated payment blocks)."
          />
          <div className="divide-y divide-cg-border text-[11px]">
            <PolicyRow
              band="HIGH"
              range="70 – 100"
              action="Prioritized manual review queue"
              badgeClass="border-cg-risk-high-border bg-cg-risk-high-bg text-cg-risk-high"
            />
            <PolicyRow
              band="MEDIUM"
              range="30 – 69"
              action="Elevated monitoring / secondary check"
              badgeClass="border-cg-risk-medium-border bg-cg-risk-medium-bg text-cg-risk-medium"
            />
            <PolicyRow
              band="LOW"
              range="0 – 29"
              action="Baseline queue (no auto-approval)"
              badgeClass="border-cg-risk-low-border bg-cg-risk-low-bg text-cg-risk-low"
            />
          </div>
          <EmptyPanel
            compact
            icon={<GitCompare className="h-4 w-4" />}
            title="Operating threshold not selected yet"
            description="Supervised thresholds are tuned on the validation split only—never on the untouched test split."
          />
        </section>

        <section className="bg-cg-surface lg:col-span-6">
          <SectionHeader
            title="Evaluation Methodology"
            subtitle="Leakage-prevention protocol enforced across training and reporting."
          />
          <ol className="space-y-3 p-4 text-[11px] text-cg-text-secondary">
            <li className="flex items-start gap-2.5">
              <span className="font-mono text-[10px] font-semibold text-cg-primary">01</span>
              <span>
                <strong className="text-cg-text">Deterministic chronological sort:</strong> sort by
                elapsed <code className="font-mono text-cg-text">Time</code> (mergesort) before
                splitting 70% train / 15% validation / 15% test.
              </span>
            </li>
            <li className="flex items-start gap-2.5">
              <span className="font-mono text-[10px] font-semibold text-cg-primary">02</span>
              <span>
                <strong className="text-cg-text">Train-only fitting:</strong> scalers, baselines,
                classifiers, and Isolation Forest fit strictly on the training partition.
              </span>
            </li>
            <li className="flex items-start gap-2.5">
              <span className="font-mono text-[10px] font-semibold text-cg-primary">03</span>
              <span>
                <strong className="text-cg-text">Validation-only tuning:</strong> operating
                thresholds and model comparisons are chosen on validation data only.
              </span>
            </li>
            <li className="flex items-start gap-2.5">
              <span className="font-mono text-[10px] font-semibold text-cg-primary">04</span>
              <span>
                <strong className="text-cg-text">Untouched test evaluation:</strong> final metrics,
                confusion matrix, and SQLite demo records come exclusively from the held-out test
                split.
              </span>
            </li>
          </ol>
          <div className="flex items-center gap-2 border-t border-cg-border bg-cg-risk-low-bg/45 px-4 py-2.5 text-[10px] font-medium text-cg-risk-low">
            <ShieldCheck className="h-3.5 w-3.5 shrink-0" />
            <span>Zero fabricated metrics policy enforced across UI and backend.</span>
          </div>
        </section>
      </div>
    </div>
  );
}

function PolicyRow({
  band,
  range,
  action,
  badgeClass,
}: {
  band: string;
  range: string;
  action: string;
  badgeClass: string;
}) {
  return (
    <div className="flex items-center justify-between gap-3 px-4 py-2.5">
      <span
        className={`rounded-[2px] border px-1.5 py-0.5 font-mono text-[10px] font-medium tracking-wider ${badgeClass}`}
      >
        {band}
      </span>
      <span className="tabular-nums font-mono text-[10px] text-cg-text-secondary">
        Score {range}
      </span>
      <span className="text-right text-[11px] text-cg-text-secondary">{action}</span>
    </div>
  );
}
