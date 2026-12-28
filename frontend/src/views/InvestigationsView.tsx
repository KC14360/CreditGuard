import { useState } from "react";
import {
  AlertCircle,
  ClipboardList,
  Clock,
  Eye,
  FileSearch,
  Scale,
  ShieldAlert,
  UserCheck,
} from "lucide-react";
import {
  EmptyPanel,
  RiskBandBadge,
  SectionHeader,
  StatusDot,
} from "../components/ui/DataPrimitives";

type DispositionChoice = "needs_review" | "escalated" | "cleared_legitimate";

export function InvestigationsView() {
  const [disposition, setDisposition] = useState<DispositionChoice>("needs_review");

  return (
    <div className="divide-y divide-cg-border">
      {/* Page header */}
      <div className="flex flex-wrap items-center justify-between gap-3 bg-cg-surface px-4 py-3 sm:px-5">
        <div>
          <h1 className="text-[15px] font-semibold tracking-tight text-cg-text">
            Transaction Investigation Dossier
          </h1>
          <p className="mt-0.5 text-[11px] text-cg-text-muted">
            Analyst workspace for decomposing model signals, feature-grounded reason codes, and
            human review recommendations.
          </p>
        </div>
        <span className="inline-flex items-center gap-1.5 rounded-[2px] border border-cg-border-strong bg-cg-surface-muted px-2.5 py-1 font-mono text-[10px] text-cg-text-secondary">
          <Eye className="h-3 w-3 text-cg-primary" />
          No case loaded · Awaiting /api/v1/transactions/&#123;id&#125;
        </span>
      </div>

      {/* Split pane: Left case selector rail + Right investigation dossier */}
      <div className="grid grid-cols-1 divide-y divide-cg-border lg:grid-cols-12 lg:divide-x lg:divide-y-0">
        {/* Case selector rail */}
        <aside className="bg-cg-surface-subtle lg:col-span-3" aria-label="Case queue">
          <SectionHeader title="Case Queue" subtitle="Select a flagged record to inspect" />
          <EmptyPanel
            compact
            icon={<FileSearch className="h-4 w-4" />}
            title="No active cases"
            description="Scored high- and medium-risk test-split transactions populate this queue once SQLite seeding is complete."
            meta="Order: Triage score DESC"
          />
        </aside>

        {/* Flagship Investigation Dossier */}
        <div className="divide-y divide-cg-border bg-cg-bg lg:col-span-9">
          {/* Primary identity & score strip */}
          <div className="grid grid-cols-2 divide-x divide-y divide-cg-border bg-cg-surface sm:grid-cols-5 sm:divide-y-0">
            <DossierField label="Transaction ID" value="—" mono />
            <DossierField label="Amount (Benchmark)" value="—" mono caption="No assumed currency" />
            <DossierField
              label="Dataset Timestamp"
              value="—"
              mono
              caption="Elapsed seconds (Time)"
              icon={<Clock className="h-3 w-3 text-cg-text-muted" />}
            />
            <DossierField
              label="Composite Risk Score"
              value="— / 100"
              mono
              caption="Triage index, not prob."
            />
            <div className="flex flex-col justify-center px-4 py-3">
              <span className="text-[10px] font-medium uppercase tracking-[0.08em] text-cg-text-muted">
                Risk Band
              </span>
              <div className="mt-1.5">
                <RiskBandBadge band="unscored" />
              </div>
            </div>
          </div>

          {/* Signal decomposition + Ground truth metadata */}
          <div className="grid grid-cols-1 divide-y divide-cg-border md:grid-cols-12 md:divide-x md:divide-y-0">
            {/* Supervised vs Unsupervised breakdown */}
            <section className="bg-cg-surface md:col-span-7">
              <SectionHeader
                title="Model Signal Decomposition"
                subtitle="Supervised fraud probability estimates displayed separately from the unsupervised anomaly index."
              />
              <div className="divide-y divide-cg-border">
                <SignalBarRow
                  name="Random Forest (Candidate)"
                  kind="Supervised probability"
                  weight="0.50"
                  accent="bg-cg-chart-rf"
                />
                <SignalBarRow
                  name="Logistic Regression (Baseline)"
                  kind="Supervised probability"
                  weight="0.30"
                  accent="bg-cg-chart-lr"
                />
                <SignalBarRow
                  name="Isolation Forest (Anomaly)"
                  kind="Normalized anomaly index — NOT a probability"
                  weight="0.20"
                  accent="bg-cg-chart-iso"
                />
              </div>
              <div className="border-t border-cg-border bg-cg-surface-muted/60 px-4 py-2 font-mono text-[10px] text-cg-text-secondary">
                Formula: composite = 100 × (0.50 × P_rf + 0.30 × P_lr + 0.20 × anomaly_index)
              </div>
            </section>

            {/* Ground truth separation panel */}
            <section className="bg-cg-surface md:col-span-5">
              <SectionHeader
                title="Ground-Truth Metadata"
                subtitle="Strictly isolated from model inputs during scoring."
              />
              <div className="space-y-3 p-4">
                <div className="flex items-center justify-between border border-cg-border bg-cg-surface-subtle px-3 py-2.5">
                  <span className="text-[11px] text-cg-text-secondary">ULB Class Label</span>
                  <span className="font-mono text-[11px] text-cg-text">— (Pending record)</span>
                </div>
                <div className="flex items-center justify-between border border-cg-border bg-cg-surface-subtle px-3 py-2.5">
                  <span className="text-[11px] text-cg-text-secondary">Partition</span>
                  <span className="font-mono text-[11px] text-cg-text">test (untouched)</span>
                </div>
                <div className="flex items-start gap-2 text-[10px] leading-relaxed text-cg-text-muted">
                  <Scale className="mt-0.5 h-3.5 w-3.5 shrink-0 text-cg-text-secondary" />
                  <span>
                    Declines and chargebacks are not always confirmed fraud. Benchmark labels exist
                    solely for retrospective evaluation and error analysis.
                  </span>
                </div>
              </div>
            </section>
          </div>

          {/* Model-supported reason codes */}
          <section className="bg-cg-surface">
            <SectionHeader
              title="Model-Supported Reason Codes"
              subtitle="Deterministic explanations grounded strictly in observed ULB features and training-set distributions."
            />
            <div className="divide-y divide-cg-border">
              <div className="grid grid-cols-1 gap-2 px-4 py-2.5 text-[11px] text-cg-text-secondary sm:grid-cols-12">
                <span className="font-mono text-[10px] font-medium text-cg-text sm:col-span-3">
                  AMOUNT_PERCENTILE
                </span>
                <span className="sm:col-span-6">
                  Benchmarks observed transaction amount against training-split percentiles (p95 /
                  p99 / minimal amount).
                </span>
                <span className="font-mono text-[10px] text-cg-text-muted sm:col-span-3 sm:text-right">
                  Awaiting case
                </span>
              </div>
              <div className="grid grid-cols-1 gap-2 px-4 py-2.5 text-[11px] text-cg-text-secondary sm:grid-cols-12">
                <span className="font-mono text-[10px] font-medium text-cg-text sm:col-span-3">
                  PCA_OUTLIER:&lt;Vn&gt;
                </span>
                <span className="sm:col-span-6">
                  Flags anonymized PCA components with elevated z-scores or local Logistic
                  Regression contribution. Real-world semantics are unavailable and never invented.
                </span>
                <span className="font-mono text-[10px] text-cg-text-muted sm:col-span-3 sm:text-right">
                  Awaiting case
                </span>
              </div>
              <div className="grid grid-cols-1 gap-2 px-4 py-2.5 text-[11px] text-cg-text-secondary sm:grid-cols-12">
                <span className="font-mono text-[10px] font-medium text-cg-text sm:col-span-3">
                  HIGH_ANOMALY_INDEX
                </span>
                <span className="sm:col-span-6">
                  Triggered when the unsupervised Isolation Forest index exceeds its validation
                  reference threshold.
                </span>
                <span className="font-mono text-[10px] text-cg-text-muted sm:col-span-3 sm:text-right">
                  Awaiting case
                </span>
              </div>
            </div>
          </section>

          {/* Human investigation recommendation */}
          <section className="bg-cg-surface">
            <SectionHeader
              title="Human Investigation Recommendation"
              subtitle="Analyst disposition workflow (disabled until a real case is selected)."
              action={
                <span className="flex items-center gap-1.5 font-mono text-[10px] text-cg-text-secondary">
                  <UserCheck className="h-3.5 w-3.5 text-cg-primary" />
                  Human-in-the-loop required
                </span>
              }
            />
            <div className="grid grid-cols-1 gap-4 p-4 md:grid-cols-12">
              <div className="space-y-2 md:col-span-5">
                <p className="text-[10px] font-medium uppercase tracking-wider text-cg-text-muted">
                  Disposition Category (Preview)
                </p>
                <div className="space-y-1.5">
                  {(
                    [
                      {
                        id: "needs_review",
                        label: "Needs Analyst Review",
                        tone: "medium" as const,
                      },
                      {
                        id: "escalated",
                        label: "Escalate for Further Check",
                        tone: "high" as const,
                      },
                      {
                        id: "cleared_legitimate",
                        label: "Mark No Further Action",
                        tone: "low" as const,
                      },
                    ] as const
                  ).map((option) => (
                    <button
                      key={option.id}
                      type="button"
                      onClick={() => setDisposition(option.id)}
                      className={`flex w-full items-center gap-2 rounded-[2px] border px-3 py-2 text-left text-[11px] transition-colors ${
                        disposition === option.id
                          ? "border-cg-primary bg-cg-primary-soft font-medium text-cg-text"
                          : "border-cg-border bg-cg-surface-subtle text-cg-text-secondary hover:border-cg-border-strong hover:bg-cg-surface-muted"
                      }`}
                    >
                      <StatusDot tone={option.tone} />
                      {option.label}
                    </button>
                  ))}
                </div>
              </div>

              <div className="flex flex-col justify-between gap-3 md:col-span-7">
                <div>
                  <label
                    htmlFor="analyst-note-preview"
                    className="mb-1.5 flex items-center gap-1.5 text-[10px] font-medium uppercase tracking-wider text-cg-text-muted"
                  >
                    <ClipboardList className="h-3 w-3" />
                    Investigation Note
                  </label>
                  <textarea
                    id="analyst-note-preview"
                    disabled
                    rows={3}
                    placeholder="Select a seeded transaction to record an analyst review note (never include PAN, CVV, PIN, or personal credentials)."
                    className="w-full cursor-not-allowed rounded-[2px] border border-cg-border bg-cg-bg p-2.5 text-[11px] text-cg-text-muted placeholder-cg-text-muted"
                  />
                </div>
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="flex items-center gap-1.5 text-[10px] text-cg-text-secondary">
                    <ShieldAlert className="h-3.5 w-3.5 text-cg-risk-medium" />
                    Saving a note never blocks, declines, or approves a payment.
                  </span>
                  <button
                    type="button"
                    disabled
                    className="inline-flex cursor-not-allowed items-center gap-1.5 rounded-[2px] border border-cg-border bg-cg-surface-muted px-3 py-1.5 font-mono text-[10px] uppercase tracking-wider text-cg-text-muted"
                  >
                    <AlertCircle className="h-3 w-3" />
                    Submit Unavailable
                  </button>
                </div>
              </div>
            </div>
          </section>
        </div>
      </div>
    </div>
  );
}

function DossierField({
  label,
  value,
  mono,
  caption,
  icon,
}: {
  label: string;
  value: string;
  mono?: boolean;
  caption?: string;
  icon?: React.ReactNode;
}) {
  return (
    <div className="px-4 py-3">
      <div className="flex items-center gap-1 text-[10px] font-medium uppercase tracking-[0.08em] text-cg-text-muted">
        {icon}
        <span>{label}</span>
      </div>
      <div
        className={`tabular-nums mt-1.5 text-[14px] font-semibold text-cg-text ${
          mono ? "font-mono" : ""
        }`}
      >
        {value}
      </div>
      {caption && <p className="mt-0.5 text-[10px] text-cg-text-muted">{caption}</p>}
    </div>
  );
}

function SignalBarRow({
  name,
  kind,
  weight,
  accent,
}: {
  name: string;
  kind: string;
  weight: string;
  accent: string;
}) {
  return (
    <div className="px-4 py-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <p className="text-[12px] font-medium text-cg-text">{name}</p>
          <p className="text-[10px] text-cg-text-muted">{kind}</p>
        </div>
        <div className="flex items-center gap-3 font-mono text-[11px]">
          <span className="text-cg-text-muted">w = {weight}</span>
          <span className="tabular-nums text-cg-text">—</span>
        </div>
      </div>
      <div className="mt-2 h-1.5 w-full overflow-hidden rounded-[1px] bg-cg-surface-muted">
        <div className={`h-full w-0 ${accent}`} />
      </div>
    </div>
  );
}
