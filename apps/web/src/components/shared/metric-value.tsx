"use client";

import * as React from "react";

import { Tooltip } from "@/components/ui/tooltip";
import { formatMs, formatNumber, formatPercent, formatScore, formatUsd, NA } from "@/lib/format";
import { cn } from "@/lib/utils";

import { StatusBadge } from "./status-badge";

export type MetricFormat = "score" | "percent" | "ms" | "usd" | "int" | "number";

const formatters: Record<MetricFormat, (v: number | null | undefined) => string> = {
  score: (v) => formatScore(v),
  percent: (v) => formatPercent(v),
  ms: (v) => formatMs(v),
  usd: (v) => formatUsd(v),
  int: (v) => formatNumber(v),
  number: (v) => formatNumber(v, 2),
};

export interface MetricCounts {
  n_ok?: number;
  n_failed?: number;
  n_unsupported?: number;
  n_missing?: number;
}

/** "n_ok / failed / unsupported / missing" summary used next to aggregates. */
export function countsSummary(c: MetricCounts): string {
  const parts = [`${c.n_ok ?? 0} scored`];
  if (c.n_failed) parts.push(`${c.n_failed} failed`);
  if (c.n_unsupported) parts.push(`${c.n_unsupported} unsupported`);
  if (c.n_missing) parts.push(`${c.n_missing} missing data`);
  return parts.join(" · ");
}

/**
 * Renders one metric value honestly:
 *  - `status` other than OK → the status badge (FAILED / UNSUPPORTED / MISSING_DATA), never a number;
 *  - null / undefined → "n/a" with the reason in a tooltip when one is known;
 *  - optional 95% CI, "estimated" marker (≈) and non-OK result counts.
 */
export function MetricValue({
  value,
  status,
  format = "score",
  ciLow,
  ciHigh,
  estimated,
  reason,
  counts,
  className,
  align = "left",
}: {
  value: number | null | undefined;
  status?: string | null;
  format?: MetricFormat;
  ciLow?: number | null;
  ciHigh?: number | null;
  estimated?: boolean;
  /** Why the value is missing (shown as tooltip on n/a) or how it was estimated. */
  reason?: string | null;
  counts?: MetricCounts;
  className?: string;
  align?: "left" | "right";
}) {
  const fmt = formatters[format];
  const notOk = status !== undefined && status !== null && status !== "OK";
  const excluded = counts ? (counts.n_failed ?? 0) + (counts.n_unsupported ?? 0) + (counts.n_missing ?? 0) : 0;

  if (notOk) {
    return (
      <Tooltip content={reason ?? `No value: metric status is ${status}.`}>
        <span tabIndex={0} className={cn("inline-flex rounded-sm", className)}>
          <StatusBadge status={status} />
        </span>
      </Tooltip>
    );
  }

  if (value === null || value === undefined || !Number.isFinite(value)) {
    return (
      <Tooltip content={reason ?? "No value was produced. This is not a zero."}>
        <span tabIndex={0} data-na className={cn("cursor-help rounded-sm text-subtle-foreground decoration-dotted underline-offset-2", reason && "underline", className)}>
          {NA}
        </span>
      </Tooltip>
    );
  }

  const hasCi = ciLow !== null && ciLow !== undefined && ciHigh !== null && ciHigh !== undefined;
  const body = (
    <span className={cn("inline-flex flex-wrap items-baseline gap-x-1.5 font-mono tabular", align === "right" && "justify-end", className)}>
      <span className="text-foreground">
        {estimated ? <span aria-label="estimated" title="estimated">≈</span> : null}
        {fmt(value)}
      </span>
      {hasCi ? (
        <span className="text-2xs text-subtle-foreground" title="95% bootstrap confidence interval">
          [{fmt(ciLow)}, {fmt(ciHigh)}]
        </span>
      ) : null}
      {excluded > 0 ? (
        <span className="text-2xs text-warning" title="Results excluded from the mean">
          {excluded} excl.
        </span>
      ) : null}
    </span>
  );
  const tip = [estimated ? (reason ?? "Estimated value.") : null, counts ? countsSummary(counts) : null, hasCi ? "Brackets: 95% bootstrap confidence interval." : null].filter(Boolean).join(" ");
  return tip ? (
    <Tooltip content={tip}>
      <span tabIndex={0} className="rounded-sm">
        {body}
      </span>
    </Tooltip>
  ) : (
    body
  );
}
