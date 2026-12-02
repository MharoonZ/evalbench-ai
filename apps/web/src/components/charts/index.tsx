"use client";

import { ChartColumn, Table2 } from "lucide-react";
import * as React from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ErrorBar,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip as RTooltip,
  XAxis,
  YAxis,
} from "recharts";

import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Tooltip } from "@/components/ui/tooltip";
import { cn } from "@/lib/utils";

/**
 * Chart building blocks (Recharts). Rules they encode — see README "Charts":
 *  - categorical colours come from --series-1…8 in FIXED order and follow the entity (use `seriesColor`
 *    with a stable index, e.g. the model's position), never the rank;
 *  - one y-axis per chart; thin marks (bars ≤ 24px with a 4px rounded data end, 2px lines);
 *  - a legend whenever there are ≥ 2 series; text uses ink tokens, never the series colour;
 *  - every chart has a hover/focus tooltip AND a table view (ChartCard toggle) so values never depend on hover;
 *  - null values are gaps, never zeros.
 */

const SERIES_COUNT = 8;

/** CSS colour for categorical slot `index` (0-based). Slots past 8 fold into the neutral "other" ink. */
export function seriesColor(index: number): string {
  return index >= 0 && index < SERIES_COUNT ? `var(--series-${index + 1})` : "var(--chart-axis)";
}

/** Stable colour index per entity name, in first-seen order of `names`. */
export function colorIndexMap(names: string[]): Map<string, number> {
  const map = new Map<string, number>();
  for (const n of names) if (!map.has(n)) map.set(n, map.size);
  return map;
}

export interface ChartSeries {
  key: string;
  label: string;
  color: string;
  /** Data key holding a [minus, plus] error pair for confidence-interval whiskers. */
  errorKey?: string;
}

export function ChartLegend({ series, className, mark = "rect" }: { series: ChartSeries[]; className?: string; mark?: "rect" | "line" }) {
  if (series.length < 2) return null;
  return (
    <ul className={cn("flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted-foreground", className)} aria-label="Legend">
      {series.map((s) => (
        <li key={s.key} className="flex items-center gap-1.5">
          <span aria-hidden className={cn("inline-block shrink-0", mark === "line" ? "h-0.5 w-3.5 rounded-full" : "size-2.5 rounded-[2px]")} style={{ background: s.color }} />
          {s.label}
        </li>
      ))}
    </ul>
  );
}

type Formatter = (v: number | null | undefined) => string;

function TooltipBody({ active, payload, label, format, series, footnote }: { active?: boolean; payload?: ReadonlyArray<{ payload?: unknown }>; label?: unknown; format: Formatter; series: ChartSeries[]; footnote?: (row: Record<string, unknown>) => React.ReactNode }) {
  if (!active || !payload?.length) return null;
  const row = (payload[0]?.payload ?? {}) as Record<string, unknown>;
  return (
    <div className="min-w-36 rounded-md border border-border bg-surface px-2.5 py-2 text-xs shadow-pop">
      <p className="mb-1 font-medium text-foreground">{String(row.__label ?? label ?? "")}</p>
      <ul className="space-y-0.5">
        {series.map((s) => {
          const v = row[s.key] as number | null | undefined;
          const err = s.errorKey ? (row[`${s.key}__ci`] as [number, number] | undefined) : undefined;
          return (
            <li key={s.key} className="flex items-center gap-2">
              <span aria-hidden className="h-0.5 w-3 shrink-0 rounded-full" style={{ background: s.color }} />
              <span className="font-mono font-semibold text-foreground tabular">{format(v)}</span>
              {err ? (
                <span className="font-mono text-subtle-foreground tabular">
                  [{format(err[0])}, {format(err[1])}]
                </span>
              ) : null}
              <span className="text-muted-foreground">{s.label}</span>
            </li>
          );
        })}
      </ul>
      {footnote ? <div className="mt-1 border-t border-border pt-1 text-muted-foreground">{footnote(row)}</div> : null}
    </div>
  );
}

const axisTick = { fill: "var(--chart-ink-2)", fontSize: 11 };

/** Clean quarter ticks for the common normalized [0, 1] domain. */
function unitTicks(domain: [number, number] | undefined): number[] | undefined {
  return domain && domain[0] === 0 && domain[1] === 1 ? [0, 0.25, 0.5, 0.75, 1] : undefined;
}

function truncateTick(v: unknown, max = 26): string {
  const s = String(v ?? "");
  return s.length > max ? `${s.slice(0, max - 1)}…` : s;
}

export interface CategoryChartProps {
  /** One row per category. Series values live under `series[i].key`; null = no data (rendered as a gap). */
  data: Record<string, unknown>[];
  xKey: string;
  series: ChartSeries[];
  format: Formatter;
  /** Fixed y domain, e.g. [0, 1] for normalized scores. */
  domain?: [number, number];
  height?: number;
  tickFormat?: Formatter;
  footnote?: (row: Record<string, unknown>) => React.ReactNode;
  ariaLabel: string;
}

/** Grouped vertical bars per category, optional CI whiskers (`errorKey`). */
export function GroupedBarChart({ data, xKey, series, format, domain, height = 260, tickFormat, footnote, ariaLabel }: CategoryChartProps) {
  return (
    <div style={{ height }} role="img" aria-label={ariaLabel}>
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} margin={{ top: 12, right: 8, bottom: 0, left: 0 }} barGap={2} barCategoryGap="22%" accessibilityLayer>
          <CartesianGrid vertical={false} stroke="var(--chart-grid)" />
          <XAxis dataKey={xKey} tick={axisTick} tickLine={false} axisLine={{ stroke: "var(--chart-axis)" }} interval={0} tickFormatter={(v) => truncateTick(v)} height={28} />
          <YAxis tick={axisTick} tickLine={false} axisLine={false} width={44} domain={domain ?? [0, "auto"]} ticks={unitTicks(domain)} tickFormatter={(v: number) => (tickFormat ?? format)(v)} allowDecimals />
          <RTooltip cursor={{ fill: "var(--surface-2)", opacity: 0.6 }} isAnimationActive={false} content={(p) => <TooltipBody active={p.active} payload={p.payload} label={p.label} format={format} series={series} footnote={footnote} />} />
          {series.map((s) => (
            <Bar key={s.key} dataKey={s.key} name={s.label} fill={s.color} maxBarSize={24} radius={[4, 4, 0, 0]} isAnimationActive={false}>
              {s.errorKey ? <ErrorBar dataKey={s.errorKey} width={5} strokeWidth={1.25} stroke="var(--chart-ink)" direction="y" /> : null}
            </Bar>
          ))}
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

/** Lines over an ordered category axis (e.g. runs in chronological order). Nulls leave gaps. */
export function TrendLineChart({ data, xKey, series, format, domain, height = 240, tickFormat, footnote, ariaLabel }: CategoryChartProps) {
  return (
    <div style={{ height }} role="img" aria-label={ariaLabel}>
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={data} margin={{ top: 12, right: 16, bottom: 0, left: 0 }} accessibilityLayer>
          <CartesianGrid vertical={false} stroke="var(--chart-grid)" />
          <XAxis dataKey={xKey} tick={axisTick} tickLine={false} axisLine={{ stroke: "var(--chart-axis)" }} tickFormatter={(v) => truncateTick(v, 14)} height={28} padding={{ left: 16, right: 16 }} />
          <YAxis tick={axisTick} tickLine={false} axisLine={false} width={48} domain={domain ?? [0, "auto"]} ticks={unitTicks(domain)} tickFormatter={(v: number) => (tickFormat ?? format)(v)} />
          <RTooltip cursor={{ stroke: "var(--chart-axis)", strokeWidth: 1 }} isAnimationActive={false} content={(p) => <TooltipBody active={p.active} payload={p.payload} label={p.label} format={format} series={series} footnote={footnote} />} />
          {series.map((s) => (
            <Line
              key={s.key}
              type="linear"
              dataKey={s.key}
              name={s.label}
              stroke={s.color}
              strokeWidth={2}
              strokeLinecap="round"
              strokeLinejoin="round"
              dot={{ r: 4, fill: s.color, stroke: "var(--surface)", strokeWidth: 2 }}
              activeDot={{ r: 5, fill: s.color, stroke: "var(--surface)", strokeWidth: 2 }}
              connectNulls={false}
              isAnimationActive={false}
            />
          ))}
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

export interface ChartTable {
  columns: string[];
  rows: (string | number | null)[][];
}

/**
 * Card frame for a chart: title, description, legend and a chart ⇄ table toggle.
 * `table` is the accessible data view of exactly what the chart plots.
 */
export function ChartCard({
  title,
  description,
  series,
  legendMark,
  table,
  children,
  className,
  badges,
  footer,
}: {
  title: string;
  description?: React.ReactNode;
  series?: ChartSeries[];
  legendMark?: "rect" | "line";
  table?: ChartTable;
  children: React.ReactNode;
  className?: string;
  badges?: React.ReactNode;
  footer?: React.ReactNode;
}) {
  const [view, setView] = React.useState<"chart" | "table">("chart");
  return (
    <Card className={className}>
      <CardHeader>
        <div className="min-w-0 space-y-0.5">
          <div className="flex flex-wrap items-center gap-2">
            <CardTitle>{title}</CardTitle>
            {badges}
          </div>
          {description ? <CardDescription>{description}</CardDescription> : null}
        </div>
        {table ? (
          <Tooltip content={view === "chart" ? "Show as table" : "Show as chart"}>
            <Button variant="ghost" size="icon-sm" aria-label={view === "chart" ? `Show ${title} as a table` : `Show ${title} as a chart`} aria-pressed={view === "table"} onClick={() => setView((v) => (v === "chart" ? "table" : "chart"))}>
              {view === "chart" ? <Table2 /> : <ChartColumn />}
            </Button>
          </Tooltip>
        ) : null}
      </CardHeader>
      <CardContent className="space-y-3">
        {series && view === "chart" ? <ChartLegend series={series} mark={legendMark} /> : null}
        {view === "chart" || !table ? (
          children
        ) : (
          <div className="scrollbar-thin max-h-72 overflow-auto rounded-md border border-border">
            <table className="w-full border-collapse text-xs">
              <thead>
                <tr className="border-b border-border bg-surface-2/60">
                  {table.columns.map((c, i) => (
                    <th key={i} scope="col" className={cn("px-2.5 py-1.5 font-semibold text-muted-foreground", i === 0 ? "text-left" : "text-right")}>
                      {c}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {table.rows.map((r, ri) => (
                  <tr key={ri} className="border-b border-border last:border-0">
                    {r.map((cell, ci) => (
                      <td key={ci} className={cn("px-2.5 py-1.5", ci === 0 ? "text-left" : "text-right font-mono tabular", cell === null && "text-subtle-foreground")}>
                        {cell === null ? "n/a" : cell}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        {footer}
      </CardContent>
    </Card>
  );
}

export interface Segment {
  key: string;
  label: string;
  value: number;
  /** CSS colour. Use status tokens for states, series tokens for categories. */
  color: string;
}

/** Thin segmented bar for parts of a whole (e.g. run status breakdown) with a labelled legend carrying the counts. */
export function SegmentedBar({ segments, total, ariaLabel, className }: { segments: Segment[]; total?: number; ariaLabel: string; className?: string }) {
  const sum = total ?? segments.reduce((n, s) => n + s.value, 0);
  const shown = segments.filter((s) => s.value > 0);
  return (
    <div className={cn("space-y-2", className)}>
      <div role="img" aria-label={`${ariaLabel}: ${shown.map((s) => `${s.label} ${s.value}`).join(", ") || "no data"}`} className="flex h-2 w-full gap-0.5 overflow-hidden rounded-full bg-surface-3">
        {sum > 0
          ? shown.map((s) => (
              <Tooltip key={s.key} content={`${s.label}: ${s.value.toLocaleString("en-US")} (${((s.value / sum) * 100).toFixed(1)}%)`}>
                <span className="h-full first:rounded-l-full last:rounded-r-full" style={{ width: `${(s.value / sum) * 100}%`, background: s.color }} />
              </Tooltip>
            ))
          : null}
      </div>
      <ul className="flex flex-wrap gap-x-4 gap-y-1 text-xs">
        {segments.map((s) => (
          <li key={s.key} className="flex items-center gap-1.5 text-muted-foreground">
            <span aria-hidden className="size-2 rounded-[2px]" style={{ background: s.color }} />
            {s.label}
            <span className="font-mono font-medium text-foreground tabular">{s.value.toLocaleString("en-US")}</span>
          </li>
        ))}
      </ul>
    </div>
  );
}

/** Horizontal bar list for ranked single-series magnitudes; values printed at the bar tip. Null → "n/a", no bar. */
export function HBarList({
  items,
  format,
  max,
  color = "var(--series-1)",
  ariaLabel,
  className,
}: {
  items: { key: string; label: React.ReactNode; value: number | null | undefined; sub?: React.ReactNode; color?: string }[];
  format: Formatter;
  max?: number;
  color?: string;
  ariaLabel: string;
  className?: string;
}) {
  const top = max ?? Math.max(0, ...items.map((i) => i.value ?? 0));
  return (
    <ul aria-label={ariaLabel} className={cn("space-y-2.5", className)}>
      {items.map((it) => {
        const has = it.value !== null && it.value !== undefined && Number.isFinite(it.value);
        const pct = has && top > 0 ? Math.max(0.5, ((it.value as number) / top) * 100) : 0;
        return (
          <li key={it.key} className="grid grid-cols-[minmax(0,11rem)_minmax(0,1fr)_auto] items-center gap-3 text-xs">
            <div className="min-w-0">
              <div className="truncate text-foreground">{it.label}</div>
              {it.sub ? <div className="truncate text-2xs text-subtle-foreground">{it.sub}</div> : null}
            </div>
            <div className="h-3.5 rounded-r-[4px] bg-surface-2">{has ? <div className="h-full rounded-r-[4px]" style={{ width: `${pct}%`, background: it.color ?? color }} /> : null}</div>
            <span className={cn("w-16 text-right font-mono tabular", has ? "text-foreground" : "text-subtle-foreground")}>{format(it.value)}</span>
          </li>
        );
      })}
    </ul>
  );
}
