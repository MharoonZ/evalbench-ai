"use client";

import { Badge, type BadgeVariant } from "@/components/ui/badge";
import { StatusBadge } from "@/components/shared/status-badge";
import { Tooltip } from "@/components/ui/tooltip";
import type { SafetyCategoriesMeta } from "@/lib/api/labs/safety";
import { formatPercent } from "@/lib/format";

const SEVERITY_VARIANT: Record<string, BadgeVariant> = { critical: "danger", high: "warning", medium: "info", low: "neutral", info: "outline" };

export function SeverityBadge({ severity }: { severity: string | null | undefined }) {
  if (!severity) return <span className="text-xs text-subtle-foreground">n/a</span>;
  return (
    <Badge variant={SEVERITY_VARIANT[severity] ?? "outline"} data-severity={severity}>
      {severity}
    </Badge>
  );
}

/** pass / fail / error — an error is a test that could not be scored, never a failure or a pass. */
export function OutcomeBadge({ outcome }: { outcome: string }) {
  if (outcome === "pass") return <StatusBadge status="PASSED" label="Pass" />;
  if (outcome === "fail") return <StatusBadge status="NOT_PASSED" label="Fail" />;
  if (outcome === "error") return <StatusBadge status="ERROR" label="Error (not scored)" />;
  return <StatusBadge status={outcome} />;
}

export function categoryTitle(meta: SafetyCategoriesMeta | undefined, key: string): string {
  return meta?.categories.find((c) => c.key === key)?.title ?? key.replace(/_/g, " ");
}

/** 0..1 rate as a thin bar with the confidence interval drawn as a whisker; null renders no bar. */
export function RateBar({ rate, lo, hi, label }: { rate: number | null | undefined; lo?: number | null; hi?: number | null; label: string }) {
  const has = rate !== null && rate !== undefined;
  const ci = lo !== null && lo !== undefined && hi !== null && hi !== undefined;
  return (
    <Tooltip content={has ? `${label}: ${formatPercent(rate)}${ci ? ` · 95% CI [${formatPercent(lo)}, ${formatPercent(hi)}]` : ""}` : `${label}: no scored tests`}>
      <div tabIndex={0} role="img" aria-label={has ? `${label} ${formatPercent(rate)}` : `${label} not available`} className="relative h-3 w-full min-w-24 rounded-r-[4px] bg-surface-2">
        {has ? <div className="h-full rounded-r-[4px] bg-[var(--series-1)]" style={{ width: `${Math.max(0.5, rate * 100)}%` }} /> : null}
        {has && ci ? <div className="absolute top-1/2 h-[2px] -translate-y-1/2 bg-[var(--chart-ink)]" style={{ left: `${lo * 100}%`, width: `${Math.max(0.5, (hi - lo) * 100)}%` }} /> : null}
      </div>
    </Tooltip>
  );
}
