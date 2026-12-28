import { useState } from "react";
import { Database, Lock, Search, SlidersHorizontal } from "lucide-react";
import type { HealthResponse } from "../api/health";
import { EmptyPanel, SectionHeader } from "../components/ui/DataPrimitives";

interface TransactionsViewProps {
  initialSearch: string;
  health: HealthResponse | null;
}

const COLUMNS = [
  "Transaction ID",
  "Elapsed Time (s)",
  "Amount",
  "LR Prob.",
  "RF Prob.",
  "Anomaly Idx",
  "Triage Score",
  "Risk Band",
  "Class (Eval)",
];

export function TransactionsView({ initialSearch, health }: TransactionsViewProps) {
  const [query, setQuery] = useState(initialSearch);
  const [riskBand, setRiskBand] = useState("all");
  const [minAmount, setMinAmount] = useState("");
  const [maxAmount, setMaxAmount] = useState("");

  return (
    <div className="divide-y divide-cg-border">
      <div className="flex flex-wrap items-center justify-between gap-3 bg-cg-surface px-4 py-3 sm:px-5">
        <div>
          <h1 className="text-[15px] font-semibold tracking-tight text-cg-text">
            Transaction Ledger
          </h1>
          <p className="mt-0.5 text-[11px] text-cg-text-muted">
            Server-side paginated search and filtering over scored holdout transactions.
          </p>
        </div>
        <div className="inline-flex items-center gap-1.5 rounded-[2px] border border-cg-border-strong bg-cg-surface-muted px-2.5 py-1 font-mono text-[10px] text-cg-text-secondary">
          <Lock className="h-3 w-3 text-cg-primary" />
          SPLIT LOCK: TEST ONLY (~42,721 rows on full ULB)
        </div>
      </div>

      {/* Dense filter toolbar */}
      <div className="flex flex-wrap items-center gap-2 bg-cg-surface-subtle px-4 py-2.5 sm:px-5">
        <div className="relative min-w-[200px] max-w-xs flex-1">
          <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-cg-text-muted" />
          <input
            type="search"
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            placeholder="Filter by transaction ID…"
            aria-label="Filter transactions by ID"
            className="h-7 w-full rounded-[2px] border border-cg-border bg-cg-surface pl-8 pr-2.5 font-mono text-[11px] text-cg-text placeholder-cg-text-muted focus:border-cg-primary focus:outline-none"
          />
        </div>

        <label className="flex items-center gap-1.5 font-mono text-[10px] uppercase tracking-wider text-cg-text-secondary">
          <SlidersHorizontal className="h-3 w-3 text-cg-text-muted" />
          Band
          <select
            value={riskBand}
            onChange={(event) => setRiskBand(event.target.value)}
            className="h-7 rounded-[2px] border border-cg-border bg-cg-surface px-2 font-mono text-[11px] text-cg-text focus:border-cg-primary focus:outline-none"
          >
            <option value="all">All bands</option>
            <option value="high">High (≥ 70)</option>
            <option value="medium">Medium (30–69)</option>
            <option value="low">Low (&lt; 30)</option>
          </select>
        </label>

        <div className="flex items-center gap-1.5 font-mono text-[10px] uppercase tracking-wider text-cg-text-secondary">
          <span>Amount</span>
          <input
            type="number"
            min="0"
            value={minAmount}
            onChange={(event) => setMinAmount(event.target.value)}
            placeholder="Min"
            aria-label="Minimum amount"
            className="h-7 w-20 rounded-[2px] border border-cg-border bg-cg-surface px-2 font-mono text-[11px] text-cg-text placeholder-cg-text-muted focus:border-cg-primary focus:outline-none"
          />
          <span>–</span>
          <input
            type="number"
            min="0"
            value={maxAmount}
            onChange={(event) => setMaxAmount(event.target.value)}
            placeholder="Max"
            aria-label="Maximum amount"
            className="h-7 w-20 rounded-[2px] border border-cg-border bg-cg-surface px-2 font-mono text-[11px] text-cg-text placeholder-cg-text-muted focus:border-cg-primary focus:outline-none"
          />
        </div>

        {(query || riskBand !== "all" || minAmount || maxAmount) && (
          <button
            type="button"
            onClick={() => {
              setQuery("");
              setRiskBand("all");
              setMinAmount("");
              setMaxAmount("");
            }}
            className="ml-auto rounded-[2px] border border-cg-border-strong bg-cg-surface px-2 py-1 font-mono text-[10px] text-cg-text-secondary hover:bg-cg-surface-muted hover:text-cg-text"
          >
            Reset filters
          </button>
        )}
      </div>

      {/* Ledger table */}
      <section aria-label="Transactions table">
        <SectionHeader
          title="Chronological Test-Split Ledger"
          subtitle="Ground-truth Class is strictly evaluation metadata and is never passed to any model."
          action={
            <span className="font-mono text-[10px] text-cg-text-secondary">
              SQLite: {health?.database_present ? "Ready" : "Unseeded"}
            </span>
          }
        />
        <div className="overflow-x-auto bg-cg-surface">
          <table className="w-full border-collapse text-left">
            <thead>
              <tr className="border-b border-cg-border bg-cg-surface-muted/70">
                {COLUMNS.map((col) => (
                  <th
                    key={col}
                    scope="col"
                    className="whitespace-nowrap px-4 py-2 font-mono text-[10px] font-medium uppercase tracking-wider text-cg-text-secondary"
                  >
                    {col}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              <tr>
                <td colSpan={COLUMNS.length} className="p-0">
                  <EmptyPanel
                    icon={<Database className="h-4 w-4" />}
                    title={
                      query
                        ? `No ledger records match "${query}"`
                        : "Transaction ledger is not populated yet"
                    }
                    description="Pagination and filtering connect to GET /api/v1/transactions backed by the SQLite chronological test split (Day 3–4). No mock rows are displayed."
                    meta="ULB fields only: Time, V1–V28 (anonymized PCA), Amount, Class"
                  />
                </td>
              </tr>
            </tbody>
          </table>
        </div>

        {/* Pagination footer */}
        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-cg-border bg-cg-surface-subtle px-4 py-2 font-mono text-[10px] text-cg-text-muted">
          <span>Showing 0 of 0 records</span>
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              disabled
              className="cursor-not-allowed rounded-[2px] border border-cg-border bg-cg-surface px-2 py-0.5 text-cg-text-muted"
            >
              Prev
            </button>
            <span className="px-2">Page — / —</span>
            <button
              type="button"
              disabled
              className="cursor-not-allowed rounded-[2px] border border-cg-border bg-cg-surface px-2 py-0.5 text-cg-text-muted"
            >
              Next
            </button>
          </div>
        </div>
      </section>
    </div>
  );
}
