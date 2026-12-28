import type { ReactNode } from "react";

export type SignalTone = "neutral" | "sage" | "low" | "medium" | "high";

const DOT_CLASSES: Record<SignalTone, string> = {
  neutral: "bg-cg-text-muted",
  sage: "bg-cg-primary",
  low: "bg-cg-risk-low",
  medium: "bg-cg-risk-medium",
  high: "bg-cg-risk-high",
};

export function StatusDot({ tone, label }: { tone: SignalTone; label?: string }) {
  return (
    <span
      className={`inline-block h-1.5 w-1.5 shrink-0 rounded-full ${DOT_CLASSES[tone]}`}
      aria-label={label}
      role={label ? "img" : undefined}
    />
  );
}

export type RiskBandValue = "high" | "medium" | "low" | "unscored";

const BAND_STYLES: Record<RiskBandValue, string> = {
  high: "border-cg-risk-high-border bg-cg-risk-high-bg text-cg-risk-high",
  medium: "border-cg-risk-medium-border bg-cg-risk-medium-bg text-cg-risk-medium",
  low: "border-cg-risk-low-border bg-cg-risk-low-bg text-cg-risk-low",
  unscored: "border-cg-border-strong bg-cg-surface-muted text-cg-text-secondary",
};

export function RiskBandBadge({ band }: { band: RiskBandValue }) {
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-[2px] border px-1.5 py-0.5 font-mono text-[10px] font-medium uppercase tracking-wider ${BAND_STYLES[band]}`}
    >
      <StatusDot
        tone={
          band === "high"
            ? "high"
            : band === "medium"
              ? "medium"
              : band === "low"
                ? "low"
                : "neutral"
        }
      />
      {band}
    </span>
  );
}

interface SectionHeaderProps {
  title: string;
  subtitle?: string;
  action?: ReactNode;
}

export function SectionHeader({ title, subtitle, action }: SectionHeaderProps) {
  return (
    <div className="flex flex-wrap items-center justify-between gap-2 border-b border-cg-border bg-cg-surface-subtle px-4 py-2.5">
      <div className="min-w-0">
        <h2 className="text-[11px] font-semibold uppercase tracking-[0.09em] text-cg-text">
          {title}
        </h2>
        {subtitle && <p className="mt-0.5 text-[11px] text-cg-text-secondary">{subtitle}</p>}
      </div>
      {action && <div className="shrink-0">{action}</div>}
    </div>
  );
}

interface MetricCellProps {
  label: string;
  value: string;
  caption: string;
  tone?: SignalTone;
  loading?: boolean;
}

export function MetricCell({ label, value, caption, tone = "neutral", loading }: MetricCellProps) {
  const valueColor =
    tone === "high"
      ? "text-cg-risk-high"
      : tone === "medium"
        ? "text-cg-risk-medium"
        : tone === "low"
          ? "text-cg-risk-low"
          : tone === "sage"
            ? "text-cg-primary"
            : "text-cg-text";

  return (
    <div className="flex flex-col justify-between bg-cg-surface px-4 py-3.5">
      <div className="flex items-center gap-1.5">
        <StatusDot tone={tone} />
        <span className="text-[10px] font-semibold uppercase tracking-[0.08em] text-cg-text-secondary">
          {label}
        </span>
      </div>
      {loading ? (
        <div className="cg-skeleton mt-2 h-6 w-20 rounded-[2px]" />
      ) : (
        <div
          className={`tabular-nums mt-1.5 font-mono text-xl font-semibold leading-none ${valueColor}`}
        >
          {value}
        </div>
      )}
      <p className="mt-1.5 text-[11px] text-cg-text-muted">{caption}</p>
    </div>
  );
}

interface EmptyPanelProps {
  icon?: ReactNode;
  title: string;
  description: string;
  meta?: string;
  action?: ReactNode;
  compact?: boolean;
}

export function EmptyPanel({ icon, title, description, meta, action, compact }: EmptyPanelProps) {
  return (
    <div
      className={`flex flex-col items-center justify-center text-center ${
        compact ? "px-4 py-5" : "px-6 py-8"
      }`}
    >
      {icon && (
        <div className="mb-2 flex h-8 w-8 items-center justify-center rounded-[2px] border border-cg-border-strong bg-cg-surface-muted text-cg-text-secondary">
          {icon}
        </div>
      )}
      <p className="text-[12px] font-semibold text-cg-text">{title}</p>
      <p className="mt-1 max-w-md text-[11px] leading-relaxed text-cg-text-secondary">
        {description}
      </p>
      {meta && (
        <p className="mt-2 rounded-[2px] border border-cg-border-strong bg-cg-surface-muted px-2 py-0.5 font-mono text-[10px] text-cg-text-secondary">
          {meta}
        </p>
      )}
      {action && <div className="mt-3">{action}</div>}
    </div>
  );
}

export function SkeletonBlock({ className = "h-4 w-full" }: { className?: string }) {
  return <div className={`cg-skeleton rounded-[2px] ${className}`} aria-hidden="true" />;
}
