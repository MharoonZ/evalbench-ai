"use client";

import * as React from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip as RTooltip,
  XAxis,
  YAxis,
} from "recharts";

import { Tooltip } from "@/components/ui/tooltip";
import { cn } from "@/lib/utils";

import type { ChartSeries } from "./index";

/**
 * Chart wrappers used by the laboratory pages. They follow the rules of `charts/index.tsx`:
 * series tokens in fixed order, one y-axis, 2px lines, hairline grid, tooltip + table view (via ChartCard),
 * nulls are gaps. Axis titles are plain text around the plot so they wear ink tokens.
 */

type Formatter = (v: number | null | undefined) => string;
const axisTick = { fill: "var(--chart-ink-2)", fontSize: 11 };

function AxisFrame({ yLabel, xLabel, children }: { yLabel?: string; xLabel?: string; children: React.ReactNode }) {
  return (
    <div>
      {yLabel ? <p className="mb-1 text-2xs text-subtle-foreground">{yLabel}</p> : null}
      {children}
      {xLabel ? <p className="mt-1 text-center text-2xs text-subtle-foreground">{xLabel}</p> : null}
    </div>
  );
}

function TipBox({ title, rows, note }: { title: React.ReactNode; rows: { color?: string; label: string; value: string }[]; note?: React.ReactNode }) {
  return (
    <div className="min-w-32 rounded-md border border-border bg-surface px-2.5 py-2 text-xs shadow-pop">
      <p className="mb-1 font-medium text-foreground">{title}</p>
      <ul className="space-y-0.5">
        {rows.map((r, i) => (
          <li key={i} className="flex items-center gap-2">
            {r.color ? <span aria-hidden className="h-0.5 w-3 shrink-0 rounded-full" style={{ background: r.color }} /> : null}
            <span className="font-mono font-semibold text-foreground tabular">{r.value}</span>
            <span className="text-muted-foreground">{r.label}</span>
          </li>
        ))}
      </ul>
      {note ? <div className="mt-1 border-t border-border pt-1 text-muted-foreground">{note}</div> : null}
    </div>
  );
}

export interface XYLineChartProps {
  /** Rows sorted by `xKey` (numeric). Series values under `series[i].key`; null = gap. */
  data: Record<string, unknown>[];
  xKey: string;
  series: ChartSeries[];
  format: Formatter;
  xFormat?: Formatter;
  xLabel?: string;
  yLabel?: string;
  domain?: [number | "auto" | "dataMin" | "dataMax", number | "auto" | "dataMin" | "dataMax"];
  xDomain?: [number | "auto" | "dataMin" | "dataMax", number | "auto" | "dataMax" | "dataMin"];
  height?: number;
  /** Draw point markers (use for ≤ ~30 points). */
  dots?: boolean;
  /** Join points across rows where a series has no value (series sampled on different x grids). */
  connectNulls?: boolean;
  /** Dashed y = x reference (ROC chance line, perfect calibration). */
  diagonal?: boolean;
  /** Vertical reference lines, e.g. the best epoch. */
  markers?: { x: number; label: string }[];
  logX?: boolean;
  step?: boolean;
  /** Explicit x ticks (e.g. the swept values) instead of evenly spaced ones. */
  xTicks?: number[];
  ariaLabel: string;
}

/** Lines over a numeric x-axis (training curves, ROC/PR curves, metric vs swept parameter). */
export function XYLineChart({ data, xKey, series, format, xFormat, xLabel, yLabel, domain, xDomain, height = 240, dots, connectNulls, diagonal, markers, logX, step, xTicks, ariaLabel }: XYLineChartProps) {
  const xf = xFormat ?? ((v) => (v === null || v === undefined ? "n/a" : Number(v).toLocaleString("en-US", { maximumFractionDigits: 3 })));
  return (
    <AxisFrame xLabel={xLabel} yLabel={yLabel}>
      <div style={{ height }} role="img" aria-label={ariaLabel}>
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={data} margin={{ top: 8, right: 16, bottom: 0, left: 0 }} accessibilityLayer>
            <CartesianGrid vertical={false} stroke="var(--chart-grid)" />
            <XAxis dataKey={xKey} type="number" scale={logX ? "log" : "linear"} domain={xDomain ?? ["dataMin", "dataMax"]} tick={axisTick} tickLine={false} axisLine={{ stroke: "var(--chart-axis)" }} tickFormatter={(v: number) => xf(v)} height={24} allowDecimals ticks={xTicks} />
            <YAxis tick={axisTick} tickLine={false} axisLine={false} width={52} domain={domain ?? ["auto", "auto"]} tickFormatter={(v: number) => format(v)} />
            <RTooltip
              cursor={{ stroke: "var(--chart-axis)", strokeWidth: 1 }}
              isAnimationActive={false}
              content={(p) => {
                if (!p.active || !p.payload?.length) return null;
                const row = (p.payload[0]?.payload ?? {}) as Record<string, unknown>;
                const rows = series.filter((s) => row[s.key] !== null && row[s.key] !== undefined).map((s) => ({ color: s.color, label: s.label, value: format(row[s.key] as number) }));
                return <TipBox title={`${xLabel ?? xKey}: ${xf(row[xKey] as number)}`} rows={rows} />;
              }}
            />
            {diagonal ? <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} stroke="var(--chart-axis)" strokeDasharray="4 4" ifOverflow="hidden" /> : null}
            {markers?.map((m) => (
              <ReferenceLine key={`${m.label}-${m.x}`} x={m.x} stroke="var(--chart-ink-2)" strokeDasharray="3 3" label={{ value: m.label, position: "insideTopRight", fill: "var(--chart-ink-2)", fontSize: 10 }} />
            ))}
            {series.map((s) => (
              <Line
                key={s.key}
                type={step ? "stepAfter" : "linear"}
                dataKey={s.key}
                name={s.label}
                stroke={s.color}
                strokeWidth={2}
                strokeLinecap="round"
                strokeLinejoin="round"
                dot={dots ? { r: 3, fill: s.color, stroke: "var(--surface)", strokeWidth: 1.5 } : false}
                activeDot={{ r: 4, fill: s.color, stroke: "var(--surface)", strokeWidth: 2 }}
                connectNulls={!!connectNulls}
                isAnimationActive={false}
              />
            ))}
          </LineChart>
        </ResponsiveContainer>
      </div>
    </AxisFrame>
  );
}

export interface HistogramBin {
  lo: number;
  hi: number;
  count: number;
}

/** Contiguous bars for a binned distribution (single series; the card title names it). */
export function HistogramChart({ bins, format, xLabel, yLabel = "requests", color = "var(--series-1)", height = 220, ariaLabel }: { bins: HistogramBin[]; format: Formatter; xLabel?: string; yLabel?: string; color?: string; height?: number; ariaLabel: string }) {
  const data = bins.map((b) => ({ ...b, label: format(b.lo) }));
  return (
    <AxisFrame xLabel={xLabel} yLabel={yLabel}>
      <div style={{ height }} role="img" aria-label={ariaLabel}>
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={data} margin={{ top: 8, right: 8, bottom: 0, left: 0 }} barCategoryGap={2} accessibilityLayer>
            <CartesianGrid vertical={false} stroke="var(--chart-grid)" />
            <XAxis dataKey="label" tick={axisTick} tickLine={false} axisLine={{ stroke: "var(--chart-axis)" }} height={24} minTickGap={24} />
            <YAxis tick={axisTick} tickLine={false} axisLine={false} width={40} allowDecimals={false} />
            <RTooltip
              cursor={{ fill: "var(--surface-2)", opacity: 0.6 }}
              isAnimationActive={false}
              content={(p) => {
                if (!p.active || !p.payload?.length) return null;
                const b = p.payload[0]?.payload as HistogramBin;
                return <TipBox title={`${format(b.lo)} – ${format(b.hi)}`} rows={[{ color, label: yLabel, value: b.count.toLocaleString("en-US") }]} />;
              }}
            />
            <Bar dataKey="count" fill={color} radius={[3, 3, 0, 0]} isAnimationActive={false} />
          </BarChart>
        </ResponsiveContainer>
      </div>
    </AxisFrame>
  );
}

export interface ScatterGroup {
  key: string;
  label: string;
  color: string;
  points: { x: number; y: number; note?: string }[];
}

/** Scatter plot with categorical groups (2-D projections, residuals vs predicted). */
export function ScatterPlot({ groups, xLabel, yLabel, format, height = 280, zeroLine, ariaLabel }: { groups: ScatterGroup[]; xLabel?: string; yLabel?: string; format: Formatter; height?: number; zeroLine?: boolean; ariaLabel: string }) {
  return (
    <AxisFrame xLabel={xLabel} yLabel={yLabel}>
      <div style={{ height }} role="img" aria-label={ariaLabel}>
        <ResponsiveContainer width="100%" height="100%">
          <ScatterChart margin={{ top: 8, right: 16, bottom: 0, left: 0 }} accessibilityLayer>
            <CartesianGrid stroke="var(--chart-grid)" />
            <XAxis dataKey="x" type="number" domain={["auto", "auto"]} tick={axisTick} tickLine={false} axisLine={{ stroke: "var(--chart-axis)" }} tickFormatter={(v: number) => format(v)} height={24} />
            <YAxis dataKey="y" type="number" domain={["auto", "auto"]} tick={axisTick} tickLine={false} axisLine={false} width={52} tickFormatter={(v: number) => format(v)} />
            {zeroLine ? <ReferenceLine y={0} stroke="var(--chart-axis)" strokeDasharray="4 4" /> : null}
            <RTooltip
              cursor={{ stroke: "var(--chart-axis)", strokeWidth: 1 }}
              isAnimationActive={false}
              content={(p) => {
                if (!p.active || !p.payload?.length) return null;
                const pt = p.payload[0]?.payload as { x: number; y: number; note?: string; __group?: string; __color?: string };
                return (
                  <TipBox
                    title={pt.__group ?? ""}
                    rows={[
                      { color: pt.__color, label: xLabel ?? "x", value: format(pt.x) },
                      { label: yLabel ?? "y", value: format(pt.y) },
                    ]}
                    note={pt.note}
                  />
                );
              }}
            />
            {groups.map((g) => (
              <Scatter key={g.key} name={g.label} data={g.points.map((pt) => ({ ...pt, __group: g.label, __color: g.color }))} fill={g.color} fillOpacity={0.75} stroke="var(--surface)" strokeWidth={0.5} isAnimationActive={false} />
            ))}
          </ScatterChart>
        </ResponsiveContainer>
      </div>
    </AxisFrame>
  );
}

/**
 * Value grid (confusion matrix, correlation matrix). Sequential = one hue, light → dark;
 * diverging = two hues around a neutral midpoint. Every cell prints its value, so colour is redundant.
 */
export function Heatmap({
  rows,
  cols,
  values,
  format,
  mode = "sequential",
  max,
  rowTitle,
  colTitle,
  ariaLabel,
  className,
}: {
  rows: string[];
  cols: string[];
  values: (number | null)[][];
  format: Formatter;
  mode?: "sequential" | "diverging";
  /** Value mapped to full intensity (default: the largest absolute value). */
  max?: number;
  rowTitle?: string;
  colTitle?: string;
  ariaLabel: string;
  className?: string;
}) {
  const top = max ?? Math.max(1e-12, ...values.flat().map((v) => (v === null ? 0 : Math.abs(v))));
  return (
    <div className={cn("scrollbar-thin overflow-x-auto", className)}>
      {colTitle ? <p className="mb-1 text-center text-2xs text-subtle-foreground">{colTitle}</p> : null}
      <table aria-label={ariaLabel} className="border-separate border-spacing-0.5 text-xs">
        <thead>
          <tr>
            <th scope="col" className="px-2 py-1 text-left text-2xs font-medium text-subtle-foreground">
              {rowTitle ?? ""}
            </th>
            {cols.map((c) => (
              <th key={c} scope="col" className="max-w-24 truncate px-2 py-1 text-center text-2xs font-medium text-muted-foreground" title={c}>
                {c}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, ri) => (
            <tr key={r}>
              <th scope="row" className="max-w-36 truncate px-2 py-1 text-left text-2xs font-medium whitespace-nowrap text-muted-foreground" title={r}>
                {r}
              </th>
              {cols.map((c, ci) => {
                const v = values[ri]?.[ci] ?? null;
                const t = v === null ? 0 : Math.min(1, Math.abs(v) / top);
                const hue = mode === "diverging" && v !== null && v < 0 ? "var(--series-2)" : "var(--series-1)";
                return (
                  <td key={c} className="p-0">
                    <Tooltip content={`${r} × ${c}: ${format(v)}`}>
                      <div
                        tabIndex={0}
                        className={cn("flex h-9 min-w-14 items-center justify-center rounded-[4px] px-2 font-mono tabular", v === null && "text-subtle-foreground")}
                        style={{ background: v === null ? "var(--surface-2)" : `color-mix(in srgb, ${hue} ${Math.round(t * 85)}%, var(--surface))`, color: t > 0.55 ? "#fff" : "var(--foreground)" }}
                      >
                        {format(v)}
                      </div>
                    </Tooltip>
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
