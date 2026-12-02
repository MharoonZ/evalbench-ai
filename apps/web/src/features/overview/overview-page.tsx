"use client";

import { ArrowRight, Plus } from "lucide-react";
import Link from "next/link";
import * as React from "react";

import { ChartCard, colorIndexMap, GroupedBarChart, HBarList, SegmentedBar, seriesColor, TrendLineChart, type ChartSeries } from "@/components/charts";
import { DataTable, type Column } from "@/components/shared/data-table";
import { MetricValue } from "@/components/shared/metric-value";
import { StatTile, TimeAgo } from "@/components/shared/misc";
import { PageHeader } from "@/components/shared/page-header";
import { EstimatedBadge, MockBadge, SyntheticBadge } from "@/components/shared/provenance";
import { EmptyState, ErrorState, LoadingState } from "@/components/shared/states";
import { StatusBadge } from "@/components/shared/status-badge";
import { Alert } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Progress } from "@/components/ui/progress";
import { useOverview } from "@/lib/api/hooks";
import type { Overview, OverviewRecentRun } from "@/lib/api/types";
import { formatCompact, formatMs, formatNumber, formatPercent, formatScore, formatUsd } from "@/lib/format";
import { ProjectScope } from "@/lib/project";

const STATUS_ORDER = ["COMPLETED", "PARTIALLY_COMPLETED", "FAILED", "CANCELLED", "RUNNING", "QUEUED", "PENDING"] as const;
const STATUS_COLOR: Record<string, string> = {
  COMPLETED: "var(--success-solid)",
  PARTIALLY_COMPLETED: "var(--warning-solid)",
  FAILED: "var(--danger-solid)",
  CANCELLED: "var(--chart-axis)",
  RUNNING: "var(--series-1)",
  QUEUED: "var(--border-strong)",
  PENDING: "var(--border-strong)",
};
const STATUS_LABEL: Record<string, string> = { COMPLETED: "Completed", PARTIALLY_COMPLETED: "Partially completed", FAILED: "Failed", CANCELLED: "Cancelled", RUNNING: "Running", QUEUED: "Queued", PENDING: "Pending" };

const LAB_LABELS: { key: string; label: string; href: string }[] = [
  { key: "coding_tasks", label: "Coding tasks", href: "/coding" },
  { key: "coding_attempts", label: "Agent attempts", href: "/coding" },
  { key: "human_reviews", label: "Review items", href: "/reviews" },
  { key: "human_annotations", label: "Human annotations", href: "/reviews" },
  { key: "rag_experiments", label: "RAG experiments", href: "/rag" },
  { key: "inference_benchmarks", label: "Inference benchmarks", href: "/inference" },
  { key: "ml_experiments", label: "ML experiments", href: "/ml" },
  { key: "training_runs", label: "Training runs", href: "/finetuning" },
  { key: "safety_evaluations", label: "Safety evaluations", href: "/safety" },
];

function Tiles({ o }: { o: Overview }) {
  const r = o.results;
  const anyMock = o.model_quality.some((m) => m.is_mock);
  const scored = r.passed + r.not_passed;
  return (
    <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
      <Card>
        <CardHeader className="pb-1">
          <CardTitle className="text-xs font-medium text-muted-foreground">Evaluation runs</CardTitle>
        </CardHeader>
        <CardContent className="space-y-3">
          <p className="text-2xl font-semibold tracking-tight" data-testid="overview-total-runs">
            {formatNumber(o.runs.total)}
          </p>
          <SegmentedBar
            ariaLabel="Runs by status"
            total={o.runs.total}
            segments={STATUS_ORDER.filter((s) => (o.runs.by_status[s] ?? 0) > 0).map((s) => ({ key: s, label: STATUS_LABEL[s], value: o.runs.by_status[s] ?? 0, color: STATUS_COLOR[s] }))}
          />
        </CardContent>
      </Card>
      <StatTile
        label="Pass rate"
        badge={anyMock ? <MockBadge what="run" /> : undefined}
        value={<MetricValue value={r.pass_rate} format="percent" reason="No scored samples yet." className="font-sans text-2xl" />}
        sub={
          <>
            {formatNumber(r.passed)} passed of {formatNumber(scored)} scored cells
            <span className="mt-1.5 block">
              <Progress value={(r.pass_rate ?? 0) * 100} label="Pass rate" tone="success" />
            </span>
          </>
        }
      />
      <StatTile
        label="Failure rate"
        value={<MetricValue value={r.failure_rate} format="percent" reason="No executed cells yet." className="font-sans text-2xl" />}
        sub={
          <>
            {formatNumber(r.failed)} of {formatNumber(r.cells)} cells did not complete (errors are counted, never scored as 0)
          </>
        }
      />
      <StatTile
        label="Models"
        value={formatNumber(o.models.registered)}
        sub={
          <>
            registered · {formatNumber(o.models.evaluated)} evaluated in at least one run
          </>
        }
      />
      <StatTile
        label="Datasets"
        badge={o.datasets.synthetic > 0 ? <SyntheticBadge /> : undefined}
        value={formatNumber(o.datasets.total)}
        sub={
          <>
            {formatNumber(o.datasets.versions)} versions · {formatNumber(o.datasets.samples_latest)} samples in latest versions · {formatNumber(o.datasets.synthetic)} synthetic
          </>
        }
      />
      <StatTile label="Mean latency" value={<MetricValue value={r.mean_latency_ms} format="ms" reason="No completed cells yet." className="font-sans text-2xl" />} sub="per completed model call, across all runs" />
      <StatTile
        label="Tokens"
        badge={anyMock ? <EstimatedBadge reason={o.tokens_note} /> : undefined}
        value={formatCompact(r.input_tokens + r.output_tokens)}
        sub={
          <>
            {formatNumber(r.input_tokens)} input · {formatNumber(r.output_tokens)} output
          </>
        }
      />
      <StatTile
        label="Cost"
        badge={anyMock ? <EstimatedBadge reason="Computed from token counts and the configured per-token pricing. Mock models make no billable calls." /> : undefined}
        value={<MetricValue value={r.cost_usd} format="usd" reason="No model in these runs has pricing configured." className="font-sans text-2xl" />}
        sub="from configured pricing × token counts"
      />
    </div>
  );
}

function RecentRuns({ runs }: { runs: OverviewRecentRun[] }) {
  const columns: Column<OverviewRecentRun>[] = [
    {
      id: "name",
      header: "Run",
      cell: (r) => (
        <div className="flex min-w-0 items-center gap-2">
          <Link href={`/runs/${r.id}`} className="truncate font-medium hover:text-accent-text hover:underline">
            {r.name}
          </Link>
          {r.is_mock ? <MockBadge what="run" /> : null}
        </div>
      ),
    },
    { id: "status", header: "Status", cell: (r) => <StatusBadge status={r.status} /> },
    {
      id: "cells",
      header: "Cells",
      align: "right",
      cell: (r) => (
        <span className="font-mono text-xs tabular">
          {r.completed_cells}/{r.total_cells}
          {r.failed_cells > 0 ? <span className="text-danger"> · {r.failed_cells} failed</span> : null}
        </span>
      ),
    },
    {
      id: "models",
      header: "Pass rate by model",
      cell: (r) =>
        r.models.length ? (
          <ul className="space-y-0.5">
            {r.models.map((m) => (
              <li key={m.name} className="flex items-center justify-between gap-3 text-xs">
                <span className="truncate font-mono">{m.name}</span>
                <MetricValue value={m.pass_rate} format="percent" reason="No scored samples for this model." />
              </li>
            ))}
          </ul>
        ) : (
          <span className="text-xs text-subtle-foreground">no results yet</span>
        ),
    },
    { id: "created", header: "Created", align: "right", cell: (r) => <TimeAgo value={r.created_at} className="text-xs text-muted-foreground" /> },
  ];
  return (
    <DataTable
      caption="Recent evaluation runs"
      columns={columns}
      rows={runs}
      rowKey={(r) => r.id}
      empty={
        <EmptyState
          compact
          title="No evaluation runs yet"
          description="Create a run to evaluate one or more models on a dataset."
          action={
            <Button asChild size="sm">
              <Link href="/runs/new">
                <Plus /> New evaluation
              </Link>
            </Button>
          }
        />
      }
    />
  );
}

function HistoryCharts({ o }: { o: Overview }) {
  const models = Array.from(new Set(o.history.map((h) => h.model)));
  const colors = colorIndexMap(o.model_quality.map((m) => m.model).concat(models));
  const series: ChartSeries[] = models.map((m) => ({ key: m, label: m, color: seriesColor(colors.get(m) ?? 99) }));
  // one x position per finished run, in chronological order (the API returns them oldest → newest)
  const runIds = Array.from(new Set(o.history.map((h) => h.run_id)));
  const rows = (pick: (h: Overview["history"][number]) => number | null) =>
    runIds.map((id, i) => {
      const points = o.history.filter((h) => h.run_id === id);
      const row: Record<string, unknown> = { x: `#${i + 1}`, __label: `#${i + 1} · ${points[0]?.run_name ?? id}` };
      for (const p of points) row[p.model] = pick(p);
      return row;
    });
  const table = (pick: (h: Overview["history"][number]) => number | null, fmt: (v: number | null) => string) => ({
    columns: ["Run", ...models],
    rows: runIds.map((id, i) => {
      const points = o.history.filter((h) => h.run_id === id);
      return [`#${i + 1} ${points[0]?.run_name ?? ""}`, ...models.map((m) => {
        const p = points.find((x) => x.model === m);
        return p && pick(p) !== null ? fmt(pick(p)) : null;
      })] as (string | null)[];
    }),
  });
  const throughput = runIds.map((id, i) => {
    const p = o.history.find((h) => h.run_id === id);
    return { x: `#${i + 1}`, __label: `#${i + 1} · ${p?.run_name ?? id}`, cps: p?.cells_per_second ?? null };
  });
  const tokens = runIds.map((id, i) => {
    const points = o.history.filter((h) => h.run_id === id);
    const sum = (k: "input_tokens" | "output_tokens") => (points.some((p) => p[k] !== null) ? points.reduce((n, p) => n + (p[k] ?? 0), 0) : null);
    return { x: `#${i + 1}`, __label: `#${i + 1} · ${points[0]?.run_name ?? id}`, input: sum("input_tokens"), output: sum("output_tokens") };
  });
  const anyMock = o.model_quality.some((m) => m.is_mock);
  const mock = anyMock ? <MockBadge what="run" /> : null;

  if (runIds.length === 0) {
    return (
      <Card>
        <EmptyState title="No evaluation history yet" description="Charts appear here once at least one run has finished." />
      </Card>
    );
  }
  const xNote = "x-axis: finished runs in chronological order (hover or switch to the table for names).";
  return (
    <div className="grid gap-4 xl:grid-cols-2">
      <ChartCard title="Pass rate history" description={`Per-model pass rate of each finished run. ${xNote}`} series={series} legendMark="line" badges={mock} table={table((h) => h.pass_rate, (v) => formatPercent(v))}>
        <TrendLineChart ariaLabel="Pass rate per model over finished runs" data={rows((h) => h.pass_rate)} xKey="x" series={series} format={(v) => formatPercent(v)} tickFormat={(v) => formatPercent(v, 0)} domain={[0, 1]} />
      </ChartCard>
      <ChartCard title="Composite score history" description="Weighted composite of normalized, higher-is-better metrics. Gaps mean no composite could be computed." series={series} legendMark="line" badges={mock} table={table((h) => h.composite_score, (v) => formatScore(v))}>
        <TrendLineChart ariaLabel="Composite score per model over finished runs" data={rows((h) => h.composite_score)} xKey="x" series={series} format={(v) => formatScore(v)} tickFormat={(v) => formatScore(v, 1)} domain={[0, 1]} />
      </ChartCard>
      <ChartCard title="Latency p50 history" description="Median latency of model calls per run and model." series={series} legendMark="line" badges={mock} table={table((h) => h.latency_ms_p50, (v) => formatMs(v))}>
        <TrendLineChart ariaLabel="Median latency per model over finished runs" data={rows((h) => h.latency_ms_p50)} xKey="x" series={series} format={(v) => formatMs(v)} tickFormat={(v) => `${Math.round(v ?? 0)}`} />
      </ChartCard>
      <ChartCard title="Latency p95 history" description="95th-percentile latency of model calls per run and model (ms)." series={series} legendMark="line" badges={mock} table={table((h) => h.latency_ms_p95, (v) => formatMs(v))}>
        <TrendLineChart ariaLabel="p95 latency per model over finished runs" data={rows((h) => h.latency_ms_p95)} xKey="x" series={series} format={(v) => formatMs(v)} tickFormat={(v) => `${Math.round(v ?? 0)}`} />
      </ChartCard>
      <ChartCard
        title="Throughput"
        description="Completed cells per second of wall-clock time for each run (all models together)."
        badges={mock}
        table={{ columns: ["Run", "Cells / s"], rows: throughput.map((t) => [t.__label, t.cps === null ? null : formatNumber(t.cps, 1)]) }}
      >
        <GroupedBarChart ariaLabel="Throughput per run in cells per second" data={throughput} xKey="x" series={[{ key: "cps", label: "Cells per second", color: seriesColor(0) }]} format={(v) => (v === null || v === undefined ? "n/a" : `${formatNumber(v, 1)} cells/s`)} tickFormat={(v) => formatCompact(v)} height={240} />
      </ChartCard>
      <ChartCard
        title="Tokens per run"
        description="Input and output tokens summed over the models of each run."
        badges={anyMock ? <EstimatedBadge reason={o.tokens_note} /> : null}
        series={[
          { key: "input", label: "Input tokens", color: seriesColor(0) },
          { key: "output", label: "Output tokens", color: seriesColor(1) },
        ]}
        table={{ columns: ["Run", "Input", "Output"], rows: tokens.map((t) => [t.__label, t.input === null ? null : formatNumber(t.input), t.output === null ? null : formatNumber(t.output)]) }}
      >
        <GroupedBarChart
          ariaLabel="Input and output tokens per run"
          data={tokens}
          xKey="x"
          series={[
            { key: "input", label: "Input tokens", color: seriesColor(0) },
            { key: "output", label: "Output tokens", color: seriesColor(1) },
          ]}
          format={(v) => formatNumber(v)}
          tickFormat={(v) => formatCompact(v)}
          height={240}
        />
      </ChartCard>
    </div>
  );
}

function OverviewContent({ projectId }: { projectId: string }) {
  const q = useOverview(projectId);
  if (q.isError && !q.data) return <ErrorState error={q.error} onRetry={() => void q.refetch()} />;
  if (!q.data) {
    return (
      <div className="space-y-4">
        <LoadingState variant="cards" rows={8} />
        <Card>
          <LoadingState variant="chart" />
        </Card>
      </div>
    );
  }
  const o = q.data;
  const anyMock = o.model_quality.some((m) => m.is_mock);
  const colors = colorIndexMap(o.model_quality.map((m) => m.model));
  return (
    <div className="space-y-6">
      {anyMock ? (
        <Alert tone="warning" title="This project contains mock models">
          Numbers marked <strong>Mock</strong> come from deterministic mock providers and demonstrate the pipeline, not real model quality. Token counts and costs of mock models are estimates.
        </Alert>
      ) : null}
      <Tiles o={o} />

      <div className="grid gap-4 2xl:grid-cols-5">
        <section className="space-y-2 2xl:col-span-3" aria-labelledby="recent-h">
          <div className="flex items-center justify-between">
            <h2 id="recent-h" className="text-sm font-semibold">
              Recent experiments
            </h2>
            <Button asChild variant="link" size="sm">
              <Link href="/runs">
                All runs <ArrowRight />
              </Link>
            </Button>
          </div>
          <RecentRuns runs={o.recent_runs} />
        </section>
        <Card className="2xl:col-span-2">
          <CardHeader>
            <div>
              <CardTitle>Quality by model</CardTitle>
              <CardDescription>Mean of per-run pass rates over completed and partially completed runs.</CardDescription>
            </div>
          </CardHeader>
          <CardContent className="space-y-5">
            {o.model_quality.length === 0 ? (
              <EmptyState compact title="No evaluated models yet" />
            ) : (
              <>
                <HBarList
                  ariaLabel="Mean pass rate per model"
                  max={1}
                  format={(v) => formatPercent(v)}
                  items={o.model_quality.map((m) => ({
                    key: m.model,
                    color: seriesColor(colors.get(m.model) ?? 99),
                    label: (
                      <span className="flex items-center gap-1.5">
                        <span className="truncate font-mono">{m.model}</span>
                        {m.is_mock ? <MockBadge /> : null}
                      </span>
                    ),
                    sub: `${m.runs} ${m.runs === 1 ? "run" : "runs"}`,
                    value: m.mean_pass_rate,
                  }))}
                />
                <div>
                  <p className="mb-2 text-xs font-medium text-muted-foreground">Median latency (mean of per-run p50)</p>
                  <HBarList
                    ariaLabel="Mean of per-run median latency per model"
                    format={(v) => formatMs(v)}
                    items={o.model_quality.map((m) => ({ key: m.model, color: seriesColor(colors.get(m.model) ?? 99), label: <span className="font-mono">{m.model}</span>, value: m.mean_latency_ms_p50 }))}
                  />
                </div>
              </>
            )}
          </CardContent>
        </Card>
      </div>

      <section aria-labelledby="history-h" className="space-y-2">
        <h2 id="history-h" className="text-sm font-semibold">
          Evaluation history
        </h2>
        <HistoryCharts o={o} />
      </section>

      <section aria-labelledby="labs-h" className="space-y-2">
        <h2 id="labs-h" className="text-sm font-semibold">
          Laboratories
        </h2>
        <div className="grid grid-cols-2 gap-3 md:grid-cols-3 xl:grid-cols-5">
          {LAB_LABELS.map((l) => (
            <Link key={l.key} href={l.href} className="rounded-lg border border-border bg-surface px-3 py-2.5 shadow-card transition-colors hover:border-border-strong">
              <p className="text-xs text-muted-foreground">{l.label}</p>
              <p className="mt-0.5 text-lg font-semibold tabular">{l.key in o.labs ? formatNumber(o.labs[l.key]) : "n/a"}</p>
            </Link>
          ))}
        </div>
        <p className="text-xs text-muted-foreground">Counts of stored records in this project. A count of 0 means no data has been produced yet.</p>
      </section>
    </div>
  );
}

export function OverviewPage() {
  return (
    <>
      <PageHeader
        title="Overview"
        description="Everything on this page is computed by the API from stored results of the selected project."
        actions={
          <Button asChild>
            <Link href="/runs/new">
              <Plus /> New evaluation
            </Link>
          </Button>
        }
      />
      <ProjectScope>{(projectId) => <OverviewContent projectId={projectId} />}</ProjectScope>
    </>
  );
}
