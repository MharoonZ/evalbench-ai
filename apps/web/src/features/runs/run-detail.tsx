"use client";

import { Ban, GitCompareArrows, Loader, Radio, RefreshCw, RotateCw, Search, Users } from "lucide-react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import * as React from "react";

import { ChartCard, GroupedBarChart, HBarList, seriesColor, type ChartSeries } from "@/components/charts";
import { useConfirm } from "@/components/shared/confirm-dialog";
import { DataTable, FilterField, type Column } from "@/components/shared/data-table";
import { DownloadButton } from "@/components/shared/download-button";
import { JsonViewer } from "@/components/shared/json-viewer";
import { MetricValue } from "@/components/shared/metric-value";
import { KeyValue, Mono, TimeAgo } from "@/components/shared/misc";
import { PageHeader } from "@/components/shared/page-header";
import { EstimatedBadge, MetricKindBadge, MockBadge, SyntheticBadge } from "@/components/shared/provenance";
import { EmptyState, ErrorState, LoadingState } from "@/components/shared/states";
import { PassBadge, StatusBadge } from "@/components/shared/status-badge";
import { Alert } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input, Select } from "@/components/ui/input";
import { Progress } from "@/components/ui/progress";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Tooltip } from "@/components/ui/tooltip";
import { api } from "@/lib/api/client";
import { isActiveStatus, useApiMutation, useRun, useRunMetrics, useRunRegression, useRunSamples, useSystemInfo } from "@/lib/api/hooks";
import type { MetricAggregate, Run, RunDetail, RunProgress, SampleResult } from "@/lib/api/types";
import { useRunProgress } from "@/lib/api/use-run-progress";
import { formatDateTime, formatDuration, formatMs, formatNumber, formatPercent, formatScore, parseApiDate, titleCase } from "@/lib/format";
import { useDebouncedValue } from "@/lib/use-debounced";
import { useNow } from "@/lib/use-now";

import { CreateReviewBatchDialog } from "../reviews/create-batch-dialog";

const TERMINAL = new Set(["COMPLETED", "PARTIALLY_COMPLETED", "FAILED", "CANCELLED"]);
const STALE_MS = 5 * 60 * 1000;

/** Which actions are possible for a run, with the explanation shown when one is disabled. */
export function runActionState(run: Pick<Run, "status" | "cancel_requested">, updatedAt: string | null | undefined, now: number) {
  const terminal = TERMINAL.has(run.status);
  const updated = parseApiDate(updatedAt ?? null);
  const stale = !terminal && updated !== null && now - updated.getTime() > STALE_MS;
  const cancel = terminal
    ? { enabled: false, reason: `The run is already ${run.status.toLowerCase().replace(/_/g, " ")}; there is nothing to cancel.` }
    : run.cancel_requested
      ? { enabled: false, reason: "Cancellation was already requested. In-flight cells stop at their next checkpoint; finished cells are kept." }
      : { enabled: true, reason: "Stop scheduling new cells. Finished cells are kept." };
  const retry =
    run.status === "COMPLETED"
      ? { enabled: false, reason: "Every cell completed, so there is nothing to resume. Create a new run to evaluate again." }
      : terminal
        ? { enabled: true, reason: "Re-queue the run with its original configuration snapshot. Completed cells are kept; only missing or failed cells run again." }
        : stale
          ? { enabled: true, reason: "The run has shown no activity for over 5 minutes; it can be re-queued (interrupted worker)." }
          : { enabled: false, reason: "The run is active. Cancel it first, or wait until it has been inactive for 5 minutes (interrupted worker) to re-queue it." };
  return { terminal, cancel, retry };
}

function LiveProgress({ run, progress, transport }: { run: RunDetail; progress: RunProgress | null; transport: string }) {
  const p = progress ?? { status: run.status, status_reason: run.status_reason, total_cells: run.total_cells, completed_cells: run.completed_cells, failed_cells: run.failed_cells, percent: run.total_cells ? (100 * run.completed_cells) / run.total_cells : 0, cancel_requested: run.cancel_requested };
  const active = isActiveStatus(p.status);
  return (
    <Card data-testid="run-progress" data-status={p.status}>
      <CardContent className="space-y-3 pt-4">
        <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
          <StatusBadge status={p.status} />
          {p.cancel_requested && active ? <Badge variant="warning">Cancellation requested</Badge> : null}
          <span className="font-mono text-sm tabular" aria-live="polite">
            {formatNumber(p.completed_cells)} / {formatNumber(p.total_cells)} cells processed
            <span className="text-muted-foreground"> ({p.percent.toFixed(1)}%)</span>
          </span>
          {p.failed_cells > 0 ? (
            <Tooltip content="Failed cells are counted separately and excluded from metric means. They are never scored as 0.">
              <Badge variant="danger" tabIndex={0}>
                {formatNumber(p.failed_cells)} failed
              </Badge>
            </Tooltip>
          ) : null}
          {active ? (
            <span className="ml-auto inline-flex items-center gap-1.5 text-xs text-muted-foreground" data-testid="progress-transport" data-transport={transport}>
              <Radio className="size-3.5 text-info" aria-hidden />
              {transport === "sse" ? "Live (server-sent events)" : transport === "polling" ? "Live (polling fallback)" : "Connecting…"}
            </span>
          ) : null}
        </div>
        <Progress value={p.percent} label="Run progress" tone={p.status === "FAILED" ? "danger" : p.status === "PARTIALLY_COMPLETED" || p.status === "CANCELLED" ? "warning" : p.status === "COMPLETED" ? "success" : "accent"} />
        {p.status_reason ? (
          <Alert tone={p.status === "FAILED" ? "danger" : p.status === "COMPLETED" ? "neutral" : "warning"} title="Status reason">
            {p.status_reason}
          </Alert>
        ) : null}
      </CardContent>
    </Card>
  );
}

function ModelCards({ run }: { run: RunDetail }) {
  return (
    <div className="grid gap-4 md:grid-cols-2 2xl:grid-cols-3">
      {run.run_models.map((rm) => {
        const s = rm.summary ?? {};
        const mock = rm.model_snapshot?.provider === "mock";
        const has = s.n_samples !== undefined;
        return (
          <Card key={rm.id} data-testid="model-card" data-model={rm.label}>
            <CardHeader>
              <div className="flex min-w-0 items-center gap-2">
                <span aria-hidden className="size-2.5 shrink-0 rounded-[2px]" style={{ background: seriesColor(rm.position) }} />
                <CardTitle className="truncate font-mono">{rm.label}</CardTitle>
                {mock ? <MockBadge /> : null}
              </div>
              {rm.model_config_id ? (
                <Button asChild variant="link" size="sm">
                  <Link href={`/models/${rm.model_config_id}`}>Config</Link>
                </Button>
              ) : null}
            </CardHeader>
            <CardContent>
              {!has ? (
                <p className="text-sm text-muted-foreground">No summary yet. It is computed when the run finishes.</p>
              ) : (
                <div className="space-y-3">
                  <div className="grid grid-cols-2 gap-3">
                    <div>
                      <p className="text-2xs font-medium tracking-wide text-subtle-foreground uppercase">Pass rate</p>
                      <MetricValue value={s.pass_rate} format="percent" className="font-sans text-xl font-semibold" reason="No scored samples for this model." />
                    </div>
                    <div>
                      <p className="text-2xs font-medium tracking-wide text-subtle-foreground uppercase">Composite score</p>
                      <MetricValue value={s.composite_score} className="font-sans text-xl font-semibold" reason={s.composite_note ?? "No composite could be computed (needs normalized, higher-is-better metrics with results)."} />
                    </div>
                  </div>
                  {s.composite_note ? <p className="text-xs text-muted-foreground">{s.composite_note}</p> : null}
                  <KeyValue
                    columns={2}
                    className="gap-y-2"
                    items={[
                      {
                        label: "Cells",
                        value: (
                          <span className="font-mono text-xs tabular">
                            {s.n_completed ?? 0}/{s.n_samples ?? 0} completed
                            {s.n_failed ? <span className="text-danger"> · {s.n_failed} failed</span> : null}
                            {s.n_cancelled ? <span> · {s.n_cancelled} cancelled</span> : null}
                            {s.n_skipped ? <span> · {s.n_skipped} skipped</span> : null}
                          </span>
                        ),
                      },
                      { label: "Latency p50 / p95", value: <span className="font-mono text-xs tabular">{formatMs(s.latency_ms_p50)} / {formatMs(s.latency_ms_p95)}</span> },
                      {
                        label: "Tokens in / out",
                        value: (
                          <span className="inline-flex flex-wrap items-center gap-1.5 font-mono text-xs tabular">
                            {s.tokens_estimated ? "≈" : ""}
                            {formatNumber(s.input_tokens)} / {formatNumber(s.output_tokens)}
                            {s.tokens_estimated ? <EstimatedBadge /> : null}
                          </span>
                        ),
                      },
                      { label: "Cost", value: <MetricValue value={s.cost_usd} format="usd" estimated={!!s.tokens_estimated} reason={s.cost_usd === null || s.cost_usd === undefined ? "No pricing configured for this model." : "Computed from estimated token counts."} className="text-xs" /> },
                    ]}
                  />
                </div>
              )}
            </CardContent>
          </Card>
        );
      })}
    </div>
  );
}

function aggregateStatus(m: MetricAggregate): string {
  if (m.status) return m.status;
  if ((m.n_ok ?? 0) > 0) return "OK";
  if (m.n_failed) return "FAILED";
  if (m.n_missing) return "MISSING_DATA";
  if (m.n_unsupported) return "UNSUPPORTED";
  return "MISSING_DATA";
}

function MetricsSection({ run }: { run: RunDetail }) {
  const metricsQ = useRunMetrics(run.id, TERMINAL.has(run.status));
  const models = run.run_models;
  // aggregate rows from GET /runs/{id}/metrics (status-aware); fall back to the run summary
  const byModel = new Map<string, Map<string, MetricAggregate>>();
  for (const rm of models) byModel.set(rm.label, new Map(Object.entries(rm.summary?.metrics ?? {})));
  for (const m of metricsQ.data?.models ?? []) {
    const map = byModel.get(m.model) ?? new Map<string, MetricAggregate>();
    for (const row of m.metrics) map.set(row.metric, { ...map.get(row.metric), ...row });
    byModel.set(m.model, map);
  }
  const keys = Array.from(new Set(models.flatMap((rm) => Array.from(byModel.get(rm.label)?.keys() ?? []))));
  const primary = run.summary?.primary_metric ?? null;
  if (keys.length === 0) {
    return (
      <Card>
        <EmptyState compact title="No aggregate metrics yet" description={TERMINAL.has(run.status) ? "This run produced no scored results." : "Aggregates are computed when the run finishes."} />
      </Card>
    );
  }
  const info = (k: string) => models.map((rm) => byModel.get(rm.label)?.get(k)).find(Boolean);
  const chartKeys = keys.filter((k) => info(k)?.normalized !== false);
  const series: ChartSeries[] = models.map((rm) => ({ key: rm.label, label: rm.label, color: seriesColor(rm.position), errorKey: `${rm.label}__err` }));
  const data = chartKeys.map((k) => {
    const row: Record<string, unknown> = { metric: k, __label: k };
    for (const rm of models) {
      const m = byModel.get(rm.label)?.get(k);
      const ok = m && aggregateStatus(m) === "OK" && m.mean !== null && m.mean !== undefined;
      row[rm.label] = ok ? m.mean : null;
      if (ok && m.ci_low !== null && m.ci_high !== null && m.ci_low !== undefined && m.ci_high !== undefined) {
        row[`${rm.label}__err`] = [Math.max(0, (m.mean as number) - m.ci_low), Math.max(0, m.ci_high - (m.mean as number))];
        row[`${rm.label}__ci`] = [m.ci_low, m.ci_high];
      }
    }
    return row;
  });
  const anyMock = run.is_mock;
  return (
    <div className="grid gap-4 2xl:grid-cols-2">
      {chartKeys.length ? (
        <ChartCard
          title="Metric means by model"
          description="Mean of each normalized metric over scored samples. Whiskers: 95% bootstrap confidence interval. Failed, unsupported and missing results are excluded from means and counted in the table."
          series={series}
          badges={anyMock ? <MockBadge what="run" /> : null}
          table={{
            columns: ["Metric", ...models.map((m) => m.label)],
            rows: chartKeys.map((k) => [k, ...models.map((rm) => {
              const m = byModel.get(rm.label)?.get(k);
              return m && m.mean !== null && m.mean !== undefined && aggregateStatus(m) === "OK" ? `${formatScore(m.mean)} [${formatScore(m.ci_low)}, ${formatScore(m.ci_high)}]` : null;
            })]),
          }}
        >
          <GroupedBarChart ariaLabel="Mean metric value per model with 95% confidence intervals" data={data} xKey="metric" series={series} format={(v) => formatScore(v)} tickFormat={(v) => formatScore(v, 2)} domain={[0, 1]} height={280} />
        </ChartCard>
      ) : null}
      <Card className="overflow-hidden">
        <CardHeader>
          <div>
            <CardTitle>Aggregate metrics</CardTitle>
            <CardDescription>mean [95% CI] · results excluded from the mean are listed per cell</CardDescription>
          </div>
        </CardHeader>
        <div className="scrollbar-thin overflow-x-auto border-t border-border">
          <table className="w-full text-sm" data-testid="metrics-table">
            <caption className="sr-only">Aggregate metric results per model</caption>
            <thead>
              <tr className="border-b border-border bg-surface-2/50 text-left text-2xs font-semibold tracking-wide text-muted-foreground uppercase">
                <th scope="col" className="px-3 py-2">Metric</th>
                {models.map((rm) => (
                  <th key={rm.id} scope="col" className="px-3 py-2">
                    <span className="inline-flex items-center gap-1.5 font-mono normal-case">
                      <span aria-hidden className="size-2 rounded-[2px]" style={{ background: seriesColor(rm.position) }} />
                      {rm.label}
                    </span>
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {keys.map((k) => {
                const meta = info(k);
                return (
                  <tr key={k} className="border-b border-border align-top last:border-0">
                    <th scope="row" className="px-3 py-2 text-left font-normal">
                      <span className="flex flex-wrap items-center gap-1.5">
                        <code className="font-mono text-xs font-medium">{k}</code>
                        {k === primary ? <Badge variant="accent">primary</Badge> : null}
                        <MetricKindBadge kind={meta?.kind} compact />
                        {meta && meta.higher_is_better === false ? <Badge variant="outline">lower is better</Badge> : null}
                        {meta && meta.normalized === false ? <Badge variant="outline">not normalized</Badge> : null}
                      </span>
                    </th>
                    {models.map((rm) => {
                      const m = byModel.get(rm.label)?.get(k);
                      if (!m) return <td key={rm.id} className="px-3 py-2"><MetricValue value={null} reason="This metric has no aggregate for this model." /></td>;
                      const st = aggregateStatus(m);
                      return (
                        <td key={rm.id} className="px-3 py-2" data-metric={k} data-model={rm.label}>
                          <MetricValue value={m.mean} status={st} ciLow={m.ci_low} ciHigh={m.ci_high} reason={st !== "OK" ? `No sample produced a value: ${m.n_failed ?? 0} failed, ${m.n_unsupported ?? 0} unsupported, ${m.n_missing ?? 0} missing data.` : undefined} />
                          <span className="mt-0.5 block text-2xs text-muted-foreground">
                            n={m.n_ok ?? 0}
                            {m.n_failed ? <span className="text-danger"> · {m.n_failed} failed</span> : null}
                            {m.n_unsupported ? <span> · {m.n_unsupported} unsupported</span> : null}
                            {m.n_missing ? <span className="text-warning"> · {m.n_missing} missing data</span> : null}
                            {m.pass_rate !== null && m.pass_rate !== undefined ? <span> · pass {formatPercent(m.pass_rate)}</span> : null}
                          </span>
                        </td>
                      );
                    })}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        {metricsQ.isError ? <p className="border-t border-border px-3 py-2 text-xs text-warning">Metric statuses could not be refreshed from the API; showing the values stored in the run summary.</p> : null}
      </Card>
    </div>
  );
}

function FailureSection({ run }: { run: RunDetail }) {
  const rows = run.run_models.flatMap((rm) => Object.entries(rm.summary?.failure_categories ?? {}).map(([category, n]) => ({ key: `${rm.label}:${category}`, model: rm.label, position: rm.position, category, n })));
  const totalFailed = run.run_models.reduce((n, rm) => n + (rm.summary?.n_failed ?? 0), 0);
  return (
    <Card data-testid="failure-classification">
      <CardHeader>
        <div>
          <CardTitle>Failure classification</CardTitle>
          <CardDescription>Cells that did not complete, grouped by the category the engine assigned. These cells have no metric values.</CardDescription>
        </div>
      </CardHeader>
      <CardContent>
        {rows.length === 0 ? (
          <p className="text-sm text-muted-foreground">{TERMINAL.has(run.status) ? (totalFailed === 0 && run.failed_cells === 0 ? "No failed cells in this run." : "Failed cells exist but no category breakdown was stored.") : "Available when the run finishes."}</p>
        ) : (
          <HBarList
            ariaLabel="Failed cells by model and failure category"
            format={(v) => formatNumber(v)}
            items={rows.map((r) => ({
              key: r.key,
              color: seriesColor(r.position),
              label: <span className="font-mono">{r.category}</span>,
              sub: r.model,
              value: r.n,
            }))}
          />
        )}
      </CardContent>
    </Card>
  );
}

function RegressionSection({ run }: { run: RunDetail }) {
  const terminal = TERMINAL.has(run.status);
  const q = useRunRegression(run.id, !!run.baseline_run_id && terminal);
  if (!run.baseline_run_id) return null;
  return (
    <Card data-testid="regression-gate">
      <CardHeader>
        <div>
          <CardTitle>Regression gate</CardTitle>
          <CardDescription>
            Compared against baseline run{" "}
            <Link href={`/runs/${run.baseline_run_id}`} className="font-mono text-accent-text hover:underline">
              {run.baseline_run_id.slice(0, 8)}
            </Link>{" "}
            on their shared samples.
          </CardDescription>
        </div>
        <Button asChild variant="secondary" size="sm">
          <Link href={`/compare?mode=runs&baseline=${run.baseline_run_id}&candidate=${run.id}`}>
            <GitCompareArrows /> Open comparison
          </Link>
        </Button>
      </CardHeader>
      <CardContent className="space-y-3">
        {!terminal ? (
          <p className="text-sm text-muted-foreground">The gate is evaluated when the run finishes.</p>
        ) : q.isError ? (
          <ErrorState compact error={q.error} onRetry={() => void q.refetch()} title="The regression gate could not be evaluated" />
        ) : !q.data ? (
          <LoadingState variant="form" rows={2} />
        ) : (
          <>
            <div className="flex flex-wrap items-center gap-2" data-gate-passed={q.data.gate.passed}>
              <StatusBadge status={q.data.gate.passed ? "PASSED" : "FAILED"} label={q.data.gate.passed ? "Gate passed" : "Gate failed"} />
              <span className="text-sm text-muted-foreground">
                {q.data.gate.checked.length} threshold{q.data.gate.checked.length === 1 ? "" : "s"} checked
                {q.data.gate.checked.length ? <>: <span className="font-mono text-xs">{q.data.gate.checked.join(", ")}</span></> : " — no thresholds were configured, so the gate passes trivially."}
              </span>
            </div>
            {q.data.gate.violations.length ? (
              <ul className="space-y-1.5">
                {q.data.gate.violations.map((vio, i) => (
                  <li key={i} className="rounded-md border border-danger/30 bg-danger-soft/50 px-2.5 py-1.5 text-sm">
                    <span className="font-mono text-xs">{vio.rule}</span> · {vio.message}
                  </li>
                ))}
              </ul>
            ) : null}
            {q.data.gate.skipped.length ? (
              <Alert tone="warning" title={`${q.data.gate.skipped.length} threshold(s) could not be checked`}>
                <JsonViewer value={q.data.gate.skipped} expandDepth={2} />
              </Alert>
            ) : null}
            {run.regression_thresholds.length ? (
              <p className="text-xs text-muted-foreground">
                Configured thresholds:{" "}
                <span className="font-mono">
                  {run.regression_thresholds.map((t) => `${t.metric}${t.max_drop !== null ? ` max_drop=${t.max_drop}` : ""}${t.min_value !== null ? ` min_value=${t.min_value}` : ""}`).join("; ")}
                </span>
              </p>
            ) : null}
          </>
        )}
      </CardContent>
    </Card>
  );
}

const SAMPLE_PAGE = 25;

function metricChip(m: SampleResult["metrics"][number]) {
  return (
    <li key={m.metric} className="flex items-center justify-between gap-2 text-xs">
      <span className="truncate font-mono text-muted-foreground">{m.metric}</span>
      <MetricValue value={m.value} status={m.status} reason={typeof m.details?.reason === "string" ? m.details.reason : undefined} />
    </li>
  );
}

export function SamplesSection({ run }: { run: RunDetail }) {
  const router = useRouter();
  const [model, setModel] = React.useState("");
  const [status, setStatus] = React.useState("");
  const [passed, setPassed] = React.useState("");
  const [search, setSearch] = React.useState("");
  const [offset, setOffset] = React.useState(0);
  const q = useDebouncedValue(search, 300);
  const resetPage = <T,>(set: (v: T) => void) => (v: T) => {
    set(v);
    setOffset(0);
  };
  const samples = useRunSamples(run.id, { model: model || undefined, status: status || undefined, passed: passed || undefined, q: q || undefined, limit: SAMPLE_PAGE, offset });
  const filtered = !!(model || status || passed || q);
  const columns: Column<SampleResult>[] = [
    {
      id: "sample",
      header: "Sample",
      sortValue: (r) => r.sample_key,
      cell: (r) => (
        <div className="min-w-0">
          <Link href={`/runs/${run.id}/samples/${r.id}`} className="font-mono text-xs font-medium hover:text-accent-text hover:underline" onClick={(e) => e.stopPropagation()}>
            {r.sample_key}
          </Link>
          {r.category ? <span className="block text-2xs text-subtle-foreground">{r.category}</span> : null}
        </div>
      ),
    },
    { id: "model", header: "Model", sortValue: (r) => r.model, cell: (r) => <span className="font-mono text-xs whitespace-nowrap">{r.model}</span> },
    {
      id: "status",
      header: "Status",
      sortValue: (r) => r.status,
      cell: (r) => (
        <span className="flex flex-col items-start gap-1">
          <StatusBadge status={r.status} />
          {r.failure_category ? <span className="font-mono text-2xs text-danger">{r.failure_category}</span> : null}
        </span>
      ),
    },
    { id: "passed", header: "Result", sortValue: (r) => (r.passed === null ? null : r.passed ? 1 : 0), cell: (r) => (r.status === "COMPLETED" ? <PassBadge passed={r.passed} /> : <span className="text-xs text-subtle-foreground" title="The cell did not complete, so it was not scored">not scored</span>) },
    {
      id: "io",
      header: "Input → output",
      cell: (r) => (
        <div className="max-w-md min-w-48 space-y-0.5">
          <p className="line-clamp-1 text-xs text-muted-foreground">{r.input_preview}</p>
          {r.status === "COMPLETED" ? <p className="line-clamp-2 font-mono text-xs">{r.output_text || <span className="text-subtle-foreground">(empty output)</span>}</p> : <p className="line-clamp-2 font-mono text-xs text-danger">{r.error ?? "no output"}</p>}
        </div>
      ),
    },
    { id: "metrics", header: "Metrics", cell: (r) => (r.metrics.length ? <ul className="min-w-52 space-y-0.5">{r.metrics.map(metricChip)}</ul> : <span className="text-xs text-subtle-foreground" title="No metric was computed because the cell did not complete">none</span>) },
    { id: "latency", header: "Latency", align: "right", sortValue: (r) => r.latency_ms, cell: (r) => <span className="font-mono text-xs whitespace-nowrap tabular">{formatMs(r.latency_ms)}</span> },
    {
      id: "tokens",
      header: "Tokens",
      align: "right",
      cell: (r) =>
        r.input_tokens === null && r.output_tokens === null ? (
          <span className="text-xs text-subtle-foreground" title="No usage recorded for this cell">n/a</span>
        ) : (
          <span className="font-mono text-xs whitespace-nowrap tabular" title={r.tokens_estimated ? "Estimated token counts" : "Reported by the provider"}>
            {r.tokens_estimated ? "≈" : ""}
            {r.input_tokens ?? "?"}→{r.output_tokens ?? "?"}
          </span>
        ),
    },
    { id: "attempts", header: "Tries", align: "right", sortValue: (r) => r.attempts, cell: (r) => <span className="font-mono text-xs tabular">{r.attempts}</span> },
  ];
  return (
    <DataTable
      caption="Sample-level results"
      columns={columns}
      rows={samples.data?.items}
      rowKey={(r) => r.id}
      isLoading={samples.isPending}
      isFetching={samples.isPlaceholderData || (samples.isFetching && !samples.isPending)}
      error={samples.error}
      onRetry={() => void samples.refetch()}
      onRowClick={(r) => router.push(`/runs/${run.id}/samples/${r.id}`)}
      toolbar={
        <>
          <FilterField label="Search" className="min-w-52 flex-1 sm:max-w-xs">
            <div className="relative">
              <Search className="pointer-events-none absolute top-2 left-2 size-4 text-subtle-foreground" aria-hidden />
              <Input value={search} onChange={(e) => resetPage(setSearch)(e.target.value)} placeholder="sample id, input or output" className="pl-8" aria-label="Search sample results" />
            </div>
          </FilterField>
          <FilterField label="Model">
            <Select value={model} onChange={(e) => resetPage(setModel)(e.target.value)} className="min-w-40" data-testid="filter-model">
              <option value="">All models</option>
              {run.run_models.map((rm) => (
                <option key={rm.id} value={rm.label}>
                  {rm.label}
                </option>
              ))}
            </Select>
          </FilterField>
          <FilterField label="Cell status">
            <Select value={status} onChange={(e) => resetPage(setStatus)(e.target.value)} className="min-w-36" data-testid="filter-status">
              <option value="">Any status</option>
              {["COMPLETED", "FAILED", "CANCELLED", "SKIPPED"].map((s) => (
                <option key={s} value={s}>
                  {titleCase(s.toLowerCase())}
                </option>
              ))}
            </Select>
          </FilterField>
          <FilterField label="Result">
            <Select value={passed} onChange={(e) => resetPage(setPassed)(e.target.value)} className="min-w-32" data-testid="filter-passed">
              <option value="">Any result</option>
              <option value="true">Passed</option>
              <option value="false">Not passed</option>
            </Select>
          </FilterField>
          <Button variant="ghost" size="icon" className="ml-auto" aria-label="Refresh sample results" onClick={() => void samples.refetch()}>
            <RefreshCw className={samples.isFetching ? "animate-spin" : undefined} />
          </Button>
        </>
      }
      pagination={samples.data ? { total: samples.data.total, limit: SAMPLE_PAGE, offset, onChange: setOffset, noun: "cells" } : undefined}
      empty={<EmptyState compact title={filtered ? "No cells match these filters" : isActiveStatus(run.status) ? "No cells have finished yet" : "This run has no sample results"} description={!filtered && isActiveStatus(run.status) ? "Results appear here as cells complete. Use the refresh button to update." : undefined} />}
    />
  );
}

function ExportSection({ run }: { run: RunDetail }) {
  const system = useSystemInfo();
  const [unavailable, setUnavailable] = React.useState<Record<string, string>>({});
  const formats: { f: string; label: string; note: string }[] = [
    { f: "html", label: "HTML", note: "Self-contained report page" },
    { f: "md", label: "Markdown", note: "For pull requests and docs" },
    { f: "json", label: "JSON", note: "Full structured result" },
    { f: "jsonl", label: "JSONL", note: "One line per sample result" },
    { f: "csv", label: "CSV", note: "Sample results for spreadsheets" },
    { f: "pdf", label: "PDF", note: "Requires the optional pdf extra on the API server" },
  ];
  const pdfMissing = system.data ? system.data.capabilities?.weasyprint === false : false;
  const active = isActiveStatus(run.status);
  return (
    <div className="grid gap-4 lg:grid-cols-2">
      <Card data-testid="report-export">
        <CardHeader>
          <div>
            <CardTitle>Report</CardTitle>
            <CardDescription>Rendered by the API from the stored results of this run.</CardDescription>
          </div>
        </CardHeader>
        <CardContent className="space-y-3">
          {active ? <Alert tone="warning" title="The run has not finished">Reports exported now only contain the cells completed so far.</Alert> : null}
          <ul className="divide-y divide-border rounded-md border border-border">
            {formats.map(({ f, label, note }) => (
              <li key={f} className="flex flex-wrap items-center justify-between gap-2 px-3 py-2">
                <div className="min-w-0">
                  <p className="text-sm font-medium">{label}</p>
                  <p className="text-xs text-muted-foreground">{note}</p>
                  {f === "pdf" && pdfMissing && !unavailable.pdf ? <p className="text-xs text-warning">The server reports that its PDF renderer is not installed; this export will likely be refused.</p> : null}
                  {unavailable[f] ? (
                    <p role="status" className="text-xs text-warning" data-testid={`unavailable-${f}`}>
                      Unavailable on this server: {unavailable[f]}
                    </p>
                  ) : null}
                </div>
                <DownloadButton path={`/runs/${run.id}/report`} query={{ format: f }} fallbackName={`evalbench-run-${run.id}.${f}`} onUnavailable={(m) => setUnavailable((u) => ({ ...u, [f]: m }))} data-testid={`report-${f}`} aria-label={`Download ${label} report`}>
                  Download
                </DownloadButton>
              </li>
            ))}
          </ul>
        </CardContent>
      </Card>
      <Card>
        <CardHeader>
          <div>
            <CardTitle>Execution log</CardTitle>
            <CardDescription>JSONL with every trace event of every cell (prompt, model calls, scorers, errors).</CardDescription>
          </div>
        </CardHeader>
        <CardContent>
          <DownloadButton path={`/runs/${run.id}/logs`} fallbackName={`evalbench-run-${run.id}-log.jsonl`} data-testid="download-log">
            Download execution log
          </DownloadButton>
        </CardContent>
      </Card>
    </div>
  );
}

function ReproSection({ run }: { run: RunDetail }) {
  const manifest = run.manifest ?? {};
  const hasManifest = Object.keys(manifest).length > 0;
  return (
    <div className="space-y-4" data-testid="reproducibility">
      <Card>
        <CardContent className="pt-4">
          <KeyValue
            columns={3}
            items={[
              { label: "Config checksum (SHA-256)", value: <Mono value={run.config_checksum} truncate={24} /> },
              { label: "Dataset fingerprint", value: <Mono value={run.dataset?.fingerprint} truncate={24} /> },
              { label: "Seed", value: <span className="font-mono">{run.seed}</span> },
              { label: "Concurrency", value: <span className="font-mono">{run.concurrency}</span> },
              { label: "Attempt", value: <span className="font-mono">{run.attempt}</span> },
              { label: "Run id", value: <Mono value={run.id} truncate={24} /> },
            ]}
          />
        </CardContent>
      </Card>
      <div className="grid gap-4 xl:grid-cols-2">
        <Card>
          <CardHeader>
            <div>
              <CardTitle>Configuration snapshot</CardTitle>
              <CardDescription>Stored at creation and never changed. Retries reuse exactly this configuration; the checksum above is computed from it.</CardDescription>
            </div>
          </CardHeader>
          <CardContent>
            <JsonViewer value={run.config_snapshot} expandDepth={1} label="Configuration snapshot" />
          </CardContent>
        </Card>
        <Card>
          <CardHeader>
            <div>
              <CardTitle>Manifest</CardTitle>
              <CardDescription>Environment facts recorded by the worker: code version, package versions, hardware, dataset hash.</CardDescription>
            </div>
          </CardHeader>
          <CardContent>{hasManifest ? <JsonViewer value={manifest} expandDepth={1} label="Run manifest" /> : <EmptyState compact title="No manifest yet" description="The manifest is written when the run is executed." />}</CardContent>
        </Card>
      </div>
    </div>
  );
}

export function RunDetailPage({ id }: { id: string }) {
  const q = useRun(id);
  const confirm = useConfirm();
  const run = q.data;
  const active = isActiveStatus(run?.status);
  const { progress, transport } = useRunProgress(id, !!run && active);
  const now = useNow() ?? 0;
  const [reviewOpen, setReviewOpen] = React.useState(false);

  const cancel = useApiMutation(() => api<Run>(`/runs/${id}/cancel`, { method: "POST" }), { invalidate: [["runs"]], successMessage: "Cancellation requested" });
  const retry = useApiMutation(() => api<Run>(`/runs/${id}/retry`, { method: "POST" }), { invalidate: [["runs"], ["overview"]], successMessage: "Run re-queued" });

  if (!run) {
    return (
      <>
        <PageHeader title="Evaluation run" breadcrumbs={[{ label: "Evaluation Runs", href: "/runs" }, { label: "…" }]} />
        {q.isError ? <ErrorState error={q.error} onRetry={() => void q.refetch()} /> : <LoadingState variant="detail" />}
      </>
    );
  }

  const liveStatus = progress?.status ?? run.status;
  const live = { status: liveStatus, cancel_requested: progress?.cancel_requested ?? run.cancel_requested };
  const actions = runActionState(live, progress?.updated_at ?? run.finished_at ?? run.started_at ?? run.created_at, now);
  const terminal = actions.terminal;
  const twoModels = run.run_models.length >= 2;

  return (
    <>
      <PageHeader
        title={run.name}
        breadcrumbs={[{ label: "Evaluation Runs", href: "/runs" }, { label: run.name }]}
        badges={
          <>
            <StatusBadge status={liveStatus} />
            {run.is_mock ? <MockBadge what="run" /> : null}
            {run.dataset?.is_synthetic ? <SyntheticBadge /> : null}
          </>
        }
        description={
          <span className="flex flex-wrap items-center gap-x-3 gap-y-1">
            <span>
              Dataset{" "}
              {run.dataset?.id ? (
                <Link href={`/datasets/${run.dataset.id}`} className="text-accent-text hover:underline">
                  {run.dataset.name}
                </Link>
              ) : (
                "n/a"
              )}{" "}
              <span className="font-mono text-xs">v{run.dataset?.version ?? "?"}</span>
            </span>
            <span>
              Created <TimeAgo value={run.created_at} />
            </span>
            <span title={`${formatDateTime(run.started_at)} → ${formatDateTime(run.finished_at)}`}>Duration {formatDuration(run.started_at, run.finished_at)}</span>
            {run.attempt > 1 ? <span>Attempt {run.attempt}</span> : null}
          </span>
        }
        actions={
          <>
            <Tooltip content={actions.cancel.reason}>
              <span tabIndex={actions.cancel.enabled ? -1 : 0} className="rounded-md">
                <Button
                  variant="destructive-outline"
                  disabled={!actions.cancel.enabled || cancel.isPending}
                  data-testid="cancel-run"
                  aria-label={`Cancel run. ${actions.cancel.reason}`}
                  onClick={async () => {
                    if (await confirm({ title: "Cancel this run?", description: "No new cells will be started. Cells that already finished are kept, and the run can be resumed later.", confirmLabel: "Cancel run", cancelLabel: "Keep running", destructive: true })) cancel.mutate();
                  }}
                >
                  {cancel.isPending ? <Loader className="animate-spin" /> : <Ban />} Cancel
                </Button>
              </span>
            </Tooltip>
            <Tooltip content={actions.retry.reason}>
              <span tabIndex={actions.retry.enabled ? -1 : 0} className="rounded-md">
                <Button variant="secondary" disabled={!actions.retry.enabled || retry.isPending} data-testid="retry-run" aria-label={`Retry or resume run. ${actions.retry.reason}`} onClick={() => retry.mutate()}>
                  {retry.isPending ? <Loader className="animate-spin" /> : <RotateCw />} Retry / resume
                </Button>
              </span>
            </Tooltip>
            <Tooltip content={!twoModels ? "A model comparison needs a run with at least two models. Use baseline vs candidate on the comparison page for single-model runs." : "Paired statistical comparison of two models of this run"}>
              <span tabIndex={twoModels ? -1 : 0} className="rounded-md">
                {twoModels ? (
                  <Button asChild variant="secondary">
                    <Link href={`/compare?mode=models&run=${run.id}`}>
                      <GitCompareArrows /> Compare models
                    </Link>
                  </Button>
                ) : (
                  <Button variant="secondary" disabled>
                    <GitCompareArrows /> Compare models
                  </Button>
                )}
              </span>
            </Tooltip>
            <Tooltip content={!twoModels ? "A blind review compares two models of the same run; this run has only one." : !terminal ? "Wait until the run has finished." : "Create a blind human-review batch from two models of this run"}>
              <span tabIndex={twoModels && terminal ? -1 : 0} className="rounded-md">
                <Button variant="secondary" disabled={!twoModels || !terminal} onClick={() => setReviewOpen(true)}>
                  <Users /> Review batch…
                </Button>
              </span>
            </Tooltip>
          </>
        }
      />

      <div className="space-y-5">
        <LiveProgress run={run} progress={progress} transport={transport} />

        <Tabs defaultValue="summary">
          <TabsList aria-label="Run sections">
            <TabsTrigger value="summary">Summary</TabsTrigger>
            <TabsTrigger value="samples">
              Samples <Badge variant="neutral">{formatNumber(run.total_cells)}</Badge>
            </TabsTrigger>
            <TabsTrigger value="repro">Reproducibility</TabsTrigger>
            <TabsTrigger value="export">Export</TabsTrigger>
          </TabsList>
          <TabsContent value="summary" className="space-y-5">
            {run.is_mock ? (
              <Alert tone="warning" title="Mock run">
                At least one model of this run is a mock provider with deterministic synthetic outputs. Token counts and costs are estimates; judge metrics are model-based estimates{(run.config_snapshot as { task?: { judge?: { model?: { provider?: string } } } }).task?.judge?.model?.provider === "mock" ? " produced by a mock judge" : ""}.
              </Alert>
            ) : null}
            <ModelCards run={run} />
            <MetricsSection run={run} />
            <div className="grid gap-4 xl:grid-cols-2">
              <FailureSection run={run} />
              <RegressionSection run={run} />
            </div>
          </TabsContent>
          <TabsContent value="samples">
            <SamplesSection run={run} />
          </TabsContent>
          <TabsContent value="repro">
            <ReproSection run={run} />
          </TabsContent>
          <TabsContent value="export">
            <ExportSection run={run} />
          </TabsContent>
        </Tabs>
      </div>
      {twoModels ? <CreateReviewBatchDialog open={reviewOpen} onOpenChange={setReviewOpen} projectId={run.project_id} presetRun={run} /> : null}
    </>
  );
}

