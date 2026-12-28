import { AlertTriangle, BookOpen, Lock, ShieldCheck } from "lucide-react";
import { SectionHeader } from "../components/ui/DataPrimitives";

export function MethodologyView() {
  return (
    <div className="divide-y divide-cg-border">
      <div className="bg-cg-surface px-4 py-3 sm:px-5">
        <h1 className="text-[15px] font-semibold tracking-tight text-cg-text">
          Methodology & Governance
        </h1>
        <p className="mt-0.5 text-[11px] text-cg-text-muted">
          Honest dataset semantics, risk terminology, privacy boundaries, and evaluation discipline
          for CreditGuard.
        </p>
      </div>

      <div className="grid grid-cols-1 divide-y divide-cg-border lg:grid-cols-12 lg:divide-x lg:divide-y-0">
        {/* Data contract & PCA disclaimer */}
        <section className="bg-cg-surface lg:col-span-7">
          <SectionHeader
            title="ULB Benchmark Data Contract"
            subtitle="Expected local path: data/raw/creditcard.csv (Git-ignored, separate license)."
          />
          <div className="overflow-x-auto">
            <table className="w-full border-collapse text-left text-[11px]">
              <thead>
                <tr className="border-b border-cg-border bg-cg-surface-muted/70">
                  <th className="px-4 py-2 font-mono text-[10px] font-medium uppercase tracking-wider text-cg-text-secondary">
                    Field(s)
                  </th>
                  <th className="px-4 py-2 font-mono text-[10px] font-medium uppercase tracking-wider text-cg-text-secondary">
                    Definition
                  </th>
                  <th className="px-4 py-2 font-mono text-[10px] font-medium uppercase tracking-wider text-cg-text-secondary">
                    Modeling Role
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y divide-cg-border">
                <tr>
                  <td className="whitespace-nowrap px-4 py-2.5 font-mono font-medium text-cg-text">
                    Time
                  </td>
                  <td className="px-4 py-2.5 text-cg-text-secondary">
                    Elapsed seconds from the first transaction (not a calendar timestamp).
                  </td>
                  <td className="px-4 py-2.5 text-cg-text-secondary">
                    Chronological split key &amp; feature
                  </td>
                </tr>
                <tr>
                  <td className="whitespace-nowrap px-4 py-2.5 font-mono font-medium text-cg-text">
                    V1–V28
                  </td>
                  <td className="px-4 py-2.5 text-cg-text-secondary">
                    Anonymized PCA components. Real-world attributes (merchant, device, city) are
                    unavailable.
                  </td>
                  <td className="px-4 py-2.5 text-cg-text-secondary">Numeric model inputs only</td>
                </tr>
                <tr>
                  <td className="whitespace-nowrap px-4 py-2.5 font-mono font-medium text-cg-text">
                    Amount
                  </td>
                  <td className="px-4 py-2.5 text-cg-text-secondary">
                    Benchmark transaction amount (no assumed currency beyond source docs).
                  </td>
                  <td className="px-4 py-2.5 text-cg-text-secondary">
                    Feature &amp; percentile reason code
                  </td>
                </tr>
                <tr>
                  <td className="whitespace-nowrap px-4 py-2.5 font-mono font-medium text-cg-text">
                    Class
                  </td>
                  <td className="px-4 py-2.5 text-cg-text-secondary">
                    Binary benchmark label (1 = fraud, 0 = non-fraud).
                  </td>
                  <td className="px-4 py-2.5 font-medium text-cg-risk-medium">
                    Ground-truth eval ONLY
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
          <div className="flex items-start gap-2 border-t border-cg-risk-medium-border bg-cg-risk-medium-bg/70 px-4 py-3 text-[11px] text-cg-risk-medium">
            <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
            <span>
              CreditGuard&apos;s MIT license covers original code only. The public ULB dataset is
              not redistributed in this repository and carries its own attribution and terms (see{" "}
              <code className="font-mono">DATA_NOTICE.md</code>).
            </span>
          </div>
        </section>

        {/* Risk terminology */}
        <section className="bg-cg-surface lg:col-span-5">
          <SectionHeader
            title="Honest Risk Terminology"
            subtitle="Strict semantic separation in API payloads and UI labels."
          />
          <div className="divide-y divide-cg-border text-[11px]">
            <TermRow
              term="Supervised Probability"
              meaning="Output of Logistic Regression or Random Forest estimating class-1 likelihood relative to training prevalence."
            />
            <TermRow
              term="Anomaly Index"
              meaning="Normalized Isolation Forest outlier score. It is NOT a fraud probability."
            />
            <TermRow
              term="Composite Triage Score"
              meaning="Weighted blend (0.50 RF + 0.30 LR + 0.20 ISO) scaled 0–100 to prioritize analyst review—not a probability."
            />
            <TermRow
              term="Investigation Status"
              meaning="Advisory human disposition. Declines and chargebacks are not automatically confirmed fraud."
            />
          </div>
        </section>
      </div>

      {/* Chronological split pipeline */}
      <section className="bg-cg-surface">
        <SectionHeader
          title="Chronological Split & Seeding Architecture"
          subtitle="Strict zero-leakage partition flow enforced by creditguard.data.splitter."
        />
        <div className="p-4 sm:p-5">
          <div className="grid grid-cols-1 gap-2 md:grid-cols-12">
            <div className="rounded-[2px] border border-cg-border-strong bg-cg-surface-subtle p-3 md:col-span-7">
              <div className="flex items-center justify-between font-mono text-[10px]">
                <span className="font-semibold text-cg-primary">TRAIN · 70%</span>
                <span className="text-cg-text-muted">Excluded from Demo DB</span>
              </div>
              <p className="mt-1.5 text-[11px] text-cg-text-secondary">
                Fits scalers, Logistic Regression, Random Forest, Isolation Forest, and percentile
                baselines for reason codes.
              </p>
            </div>
            <div className="rounded-[2px] border border-cg-risk-medium-border bg-cg-risk-medium-bg/50 p-3 md:col-span-2">
              <div className="font-mono text-[10px] font-semibold text-cg-risk-medium">
                VAL · 15%
              </div>
              <p className="mt-1.5 text-[11px] text-cg-text-secondary">
                Threshold tuning &amp; model selection only.
              </p>
            </div>
            <div className="rounded-[2px] border border-cg-risk-low-border bg-cg-risk-low-bg/70 p-3 md:col-span-3">
              <div className="font-mono text-[10px] font-semibold text-cg-risk-low">TEST · 15%</div>
              <p className="mt-1.5 text-[11px] text-cg-text">
                Untouched evaluation &amp; the only split seeded into SQLite (~42,721 rows on full
                ULB).
              </p>
            </div>
          </div>
        </div>
      </section>

      {/* Non-goals & prohibited data */}
      <div className="grid grid-cols-1 divide-y divide-cg-border md:grid-cols-2 md:divide-x md:divide-y-0">
        <section className="bg-cg-surface p-4 sm:p-5">
          <h2 className="flex items-center gap-2 text-[11px] font-semibold uppercase tracking-[0.09em] text-cg-text">
            <Lock className="h-3.5 w-3.5 text-cg-risk-high" />
            Prohibited Data Fields
          </h2>
          <p className="mt-2 text-[11px] leading-relaxed text-cg-text-secondary">
            The ULB loader rejects datasets containing sensitive payment or personal identifiers,
            including <code className="font-mono text-cg-text">PAN</code>,{" "}
            <code className="font-mono text-cg-text">CVV/CVC</code>,{" "}
            <code className="font-mono text-cg-text">PIN</code>,{" "}
            <code className="font-mono text-cg-text">track_data</code>, passwords, secrets, or raw
            account numbers. No payment credentials are requested, stored, or logged.
          </p>
        </section>

        <section className="bg-cg-surface p-4 sm:p-5">
          <h2 className="flex items-center gap-2 text-[11px] font-semibold uppercase tracking-[0.09em] text-cg-text">
            <BookOpen className="h-3.5 w-3.5 text-cg-primary" />
            Independent POC Boundary
          </h2>
          <ul className="mt-2 space-y-1.5 text-[11px] text-cg-text-secondary">
            <li className="flex items-start gap-2">
              <ShieldCheck className="mt-0.5 h-3.5 w-3.5 shrink-0 text-cg-risk-low" />
              <span>Not affiliated with Beast Insights; zero live gateway integration.</span>
            </li>
            <li className="flex items-start gap-2">
              <ShieldCheck className="mt-0.5 h-3.5 w-3.5 shrink-0 text-cg-risk-low" />
              <span>Never automatically blocks, approves, or declines real transactions.</span>
            </li>
          </ul>
        </section>
      </div>
    </div>
  );
}

function TermRow({ term, meaning }: { term: string; meaning: string }) {
  return (
    <div className="px-4 py-3">
      <p className="font-mono text-[10px] font-semibold uppercase tracking-wider text-cg-primary">
        {term}
      </p>
      <p className="mt-1 leading-relaxed text-cg-text-secondary">{meaning}</p>
    </div>
  );
}
