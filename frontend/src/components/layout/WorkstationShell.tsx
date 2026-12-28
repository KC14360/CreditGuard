import { useState, type FormEvent, type ReactNode } from "react";
import {
  Activity,
  AlertTriangle,
  BookOpen,
  Cpu,
  Database,
  FileSearch,
  LayoutDashboard,
  ListFilter,
  Menu,
  RefreshCw,
  Search,
  ShieldAlert,
  X,
} from "lucide-react";
import type { HealthResponse } from "../../api/health";
import { NAV_ITEMS, type NavSection } from "../../types/navigation";
import { StatusDot } from "../ui/DataPrimitives";

const NAV_ICONS: Record<NavSection, ReactNode> = {
  overview: <LayoutDashboard className="h-4 w-4" />,
  transactions: <ListFilter className="h-4 w-4" />,
  investigations: <FileSearch className="h-4 w-4" />,
  "model-intelligence": <Cpu className="h-4 w-4" />,
  methodology: <BookOpen className="h-4 w-4" />,
};

interface WorkstationShellProps {
  activeSection: NavSection;
  onSelectSection: (section: NavSection) => void;
  globalSearch: string;
  onGlobalSearchChange: (value: string) => void;
  onGlobalSearchSubmit: (value: string) => void;
  health: HealthResponse | null;
  healthLoading: boolean;
  healthError: string | null;
  onRetryHealth: () => void;
  children: ReactNode;
}

export function WorkstationShell({
  activeSection,
  onSelectSection,
  globalSearch,
  onGlobalSearchChange,
  onGlobalSearchSubmit,
  health,
  healthLoading,
  healthError,
  onRetryHealth,
  children,
}: WorkstationShellProps) {
  const [mobileNavOpen, setMobileNavOpen] = useState(false);

  const handleSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    onGlobalSearchSubmit(globalSearch.trim());
  };

  const handleSelect = (section: NavSection) => {
    onSelectSection(section);
    setMobileNavOpen(false);
  };

  const datasetStatus = healthLoading
    ? { label: "Checking", tone: "neutral" as const }
    : healthError
      ? { label: "Unknown", tone: "high" as const }
      : health?.dataset_present
        ? { label: "ULB Present", tone: "low" as const }
        : { label: "ULB Missing", tone: "medium" as const };

  const modelStatus = healthLoading
    ? { label: "Checking", tone: "neutral" as const }
    : healthError
      ? { label: "Offline", tone: "high" as const }
      : health?.active_model_loaded
        ? { label: `v${health.version}`, tone: "sage" as const }
        : { label: "No Model", tone: "neutral" as const };

  const envLabel = health?.environment ? `POC · ${health.environment.toUpperCase()}` : "POC · LOCAL";

  return (
    <div className="flex min-h-screen bg-cg-bg text-cg-text">
      {mobileNavOpen && (
        <button
          type="button"
          aria-label="Close navigation menu"
          onClick={() => setMobileNavOpen(false)}
          className="fixed inset-0 z-30 bg-cg-text/45 lg:hidden"
        />
      )}

      {/* Dark olive navigation rail */}
      <aside
        aria-label="Primary navigation"
        className={`fixed inset-y-0 left-0 z-40 flex w-[224px] shrink-0 flex-col border-r border-cg-sidebar-border bg-cg-sidebar text-cg-sidebar-text transition-transform duration-150 lg:static lg:translate-x-0 ${
          mobileNavOpen ? "translate-x-0" : "-translate-x-full"
        }`}
      >
        <div className="flex h-12 items-center justify-between border-b border-cg-sidebar-border px-4">
          <div className="flex items-center gap-2.5">
            <div className="flex h-6 w-6 items-center justify-center rounded-[2px] border border-cg-sidebar-text/25 bg-cg-sidebar-active text-white">
              <ShieldAlert className="h-3.5 w-3.5" />
            </div>
            <div className="leading-none">
              <span className="block text-[13px] font-semibold tracking-tight text-white">
                CreditGuard
              </span>
              <span className="mt-0.5 block font-mono text-[9px] uppercase tracking-[0.14em] text-cg-sidebar-muted">
                Risk Terminal
              </span>
            </div>
          </div>
          <button
            type="button"
            onClick={() => setMobileNavOpen(false)}
            aria-label="Close navigation"
            className="rounded-[2px] p-1 text-cg-sidebar-muted hover:bg-cg-sidebar-hover hover:text-white lg:hidden"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <nav className="flex-1 overflow-y-auto px-2 py-3">
          <p className="mb-1.5 px-2.5 font-mono text-[9px] font-semibold uppercase tracking-[0.14em] text-cg-sidebar-muted">
            Workstation
          </p>
          <ul className="space-y-0.5">
            {NAV_ITEMS.map((item) => {
              const active = item.id === activeSection;
              return (
                <li key={item.id}>
                  <button
                    type="button"
                    onClick={() => handleSelect(item.id)}
                    aria-current={active ? "page" : undefined}
                    className={`group relative flex w-full items-center gap-2.5 rounded-[2px] px-2.5 py-2 text-left text-[12px] transition-colors ${
                      active
                        ? "bg-cg-sidebar-active font-medium text-white"
                        : "text-cg-sidebar-text/85 hover:bg-cg-sidebar-hover hover:text-white"
                    }`}
                  >
                    {active && (
                      <span
                        className="absolute inset-y-1.5 left-0 w-[2px] bg-[#E5ECE4]"
                        aria-hidden="true"
                      />
                    )}
                    <span
                      className={
                        active
                          ? "text-white"
                          : "text-cg-sidebar-muted group-hover:text-cg-sidebar-text"
                      }
                    >
                      {NAV_ICONS[item.id]}
                    </span>
                    <span className="truncate">{item.label}</span>
                  </button>
                </li>
              );
            })}
          </ul>

          <div className="mt-6 border-t border-cg-sidebar-border pt-4">
            <p className="mb-2 px-2.5 font-mono text-[9px] font-semibold uppercase tracking-[0.14em] text-cg-sidebar-muted">
              Runtime
            </p>
            <div className="space-y-2 px-2.5 text-[11px]">
              <div className="flex items-center justify-between gap-2">
                <span className="flex items-center gap-1.5 text-cg-sidebar-muted">
                  <Activity className="h-3 w-3" />
                  API
                </span>
                <span className="flex items-center gap-1.5 font-mono text-[10px] font-medium text-white">
                  <span
                    className={`inline-block h-1.5 w-1.5 rounded-full ${
                      healthLoading
                        ? "bg-cg-sidebar-muted"
                        : healthError
                          ? "bg-[#E29A91]"
                          : "bg-[#9DC4A3]"
                    }`}
                  />
                  {healthLoading ? "WAIT" : healthError ? "OFFLINE" : "OK"}
                </span>
              </div>
              <div className="flex items-center justify-between gap-2">
                <span className="flex items-center gap-1.5 text-cg-sidebar-muted">
                  <Database className="h-3 w-3" />
                  SQLite
                </span>
                <span className="flex items-center gap-1.5 font-mono text-[10px] font-medium text-white">
                  <span
                    className={`inline-block h-1.5 w-1.5 rounded-full ${
                      healthLoading
                        ? "bg-cg-sidebar-muted"
                        : healthError
                          ? "bg-[#E29A91]"
                          : health?.database_present
                            ? "bg-[#9DC4A3]"
                            : "bg-cg-sidebar-muted"
                    }`}
                  />
                  {health?.database_present ? "SEEDED" : "UNSEEDED"}
                </span>
              </div>
            </div>
          </div>
        </nav>

        <div className="border-t border-cg-sidebar-border px-4 py-3 text-[10px] leading-relaxed text-cg-sidebar-muted">
          <p className="font-semibold text-cg-sidebar-text">Independent POC</p>
          <p className="mt-0.5">Not affiliated with Beast Insights. Human-review triage only.</p>
        </div>
      </aside>

      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-20 flex h-12 shrink-0 items-center gap-3 border-b border-cg-border bg-cg-surface px-3 sm:px-4">
          <button
            type="button"
            onClick={() => setMobileNavOpen(true)}
            aria-label="Open navigation menu"
            className="rounded-[2px] border border-cg-border bg-cg-surface-subtle p-1.5 text-cg-text-secondary hover:bg-cg-surface-muted hover:text-cg-text lg:hidden"
          >
            <Menu className="h-4 w-4" />
          </button>

          <form onSubmit={handleSubmit} className="relative min-w-0 max-w-md flex-1" role="search">
            <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-cg-text-muted" />
            <input
              type="search"
              value={globalSearch}
              onChange={(event) => onGlobalSearchChange(event.target.value)}
              placeholder="Search transaction ID…"
              aria-label="Global transaction search"
              className="h-7 w-full rounded-[2px] border border-cg-border-strong bg-cg-surface-subtle pl-8 pr-3 font-mono text-[11px] text-cg-text placeholder-cg-text-muted focus:border-cg-primary focus:bg-cg-surface focus:outline-none"
            />
          </form>

          <div className="ml-auto hidden items-center gap-2 md:flex">
            <div className="flex items-center gap-1.5 rounded-[2px] border border-cg-border bg-cg-surface-subtle px-2 py-1 font-mono text-[10px]">
              <span className="text-cg-text-secondary">DATA:</span>
              <StatusDot tone={datasetStatus.tone} />
              <span className="font-medium text-cg-text">{datasetStatus.label}</span>
            </div>

            <div className="flex items-center gap-1.5 rounded-[2px] border border-cg-border bg-cg-surface-subtle px-2 py-1 font-mono text-[10px]">
              <span className="text-cg-text-secondary">MODEL:</span>
              <StatusDot tone={modelStatus.tone} />
              <span className="font-medium text-cg-text">{modelStatus.label}</span>
            </div>

            <div className="rounded-[2px] border border-cg-border-strong bg-cg-surface-muted px-2 py-1 font-mono text-[10px] font-medium tracking-wider text-cg-text-secondary">
              {envLabel}
            </div>
          </div>

          <button
            type="button"
            onClick={onRetryHealth}
            title="Refresh backend health status"
            aria-label="Refresh backend health status"
            className="flex h-7 w-7 shrink-0 items-center justify-center rounded-[2px] border border-cg-border-strong bg-cg-surface-subtle text-cg-text-secondary transition-colors hover:bg-cg-surface-muted hover:text-cg-text"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${healthLoading ? "animate-spin" : ""}`} />
          </button>
        </header>

        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-cg-border bg-cg-surface-muted px-4 py-1.5 text-[10px] text-cg-text-secondary">
          <span className="flex items-center gap-1.5">
            <StatusDot tone="medium" />
            <span>
              Advisory risk intelligence only — CreditGuard never automatically approves, declines,
              or blocks payments.
            </span>
          </span>
          <span className="font-mono text-cg-text-secondary">
            Scope: ULB Public Benchmark · Test-Split-Only Demo DB
          </span>
        </div>

        {healthError && (
          <div
            role="alert"
            className="flex flex-wrap items-center justify-between gap-3 border-b border-cg-risk-high-border bg-cg-risk-high-bg px-4 py-2 text-[11px] text-cg-risk-high"
          >
            <div className="flex items-center gap-2">
              <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-cg-risk-high" />
              <span className="font-semibold">Backend API unavailable:</span>
              <span>{healthError}</span>
            </div>
            <div className="flex items-center gap-2">
              <code className="hidden rounded-[2px] border border-cg-risk-high-border bg-cg-surface px-2 py-0.5 font-mono text-[10px] text-cg-risk-high sm:inline">
                uvicorn creditguard.api.main:app --reload
              </code>
              <button
                type="button"
                onClick={onRetryHealth}
                className="rounded-[2px] border border-cg-risk-high/45 bg-cg-surface px-2 py-0.5 font-mono text-[10px] font-medium text-cg-risk-high hover:bg-cg-risk-high-bg"
              >
                Retry
              </button>
            </div>
          </div>
        )}

        <main className="flex-1 overflow-x-hidden bg-cg-bg">{children}</main>
      </div>
    </div>
  );
}
