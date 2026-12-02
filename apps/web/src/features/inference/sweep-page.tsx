"use client";

import Link from "next/link";
import * as React from "react";

import { ChartCard, seriesColor, type ChartSeries } from "@/components/charts";
import { XYLineChart } from "@/components/charts/lab-charts";
import { MetricValue } from "@/components/shared/metric-value";
import { PageHeader } from "@/components/shared/page-header";
import { MockBadge } from "@/components/shared/provenance";
import { ErrorState, LoadingState } from "@/components/shared/states";
import { StatusBadge } from "@/components/shared/status-badge";
import { Badge } from "@/components/ui/badge";
import { api } from "@/lib/api/client";
import { useApiMutation } from "@/lib/api/hooks";
import { useSweep, type Sweep } from "@/lib/api/labs/inference";
import { formatNumber } from "@/lib/format";
import { isTerminalJobStatus } from "@/lib/api/use-job-polling";

import { JobBanner, MiniTable, NotesList, Section } from "../labs/common";

const n = (v: unknown) => (typeof v === "number" ? v : null);

function SweepChart({ sweep, title, description, keys, format, yLabel }: { sweep: Sweep; title: string; description: string; keys: [string, string][]; format: (v: number | null | undefined) => string; yLabel: string }) {
  const series: ChartSeries[] = keys.map(([key, label], i) => ({ key, label, color: seriesColor(i) }));
  const rows = [...sweep.table].sort((a, b) => a.value - b.value);
  return (
    <ChartCard title={title} description={description} series={series} legendMark="line" table={{ columns: [sweep.parameter, ...keys.map(([, l]) => l)], rows: rows.map((r) => [r.value, ...keys.map(([k]) => (n(r[k]) === null ? null : Number((n(r[k]) as number).toFixed(4))))]) }}>
      <XYLineChart ariaLabel={title} data={rows.map((r) => ({ x: r.value, ...Object.fromEntries(keys.map(([k]) => [k, n(r[k])])) }))} xKey="x" series={series} format={format} xLabel={sweep.parameter} yLabel={yLabel} dots domain={[0, "auto"]} height={220} xTicks={rows.map((r) => r.value)} />
    </ChartCard>
  );
}

export function SweepPage({ id }: { id: string }) {
  const q = useSweep(id);
  const cancel = useApiMutation(() => api<unknown>(`/inference/sweeps/${id}/cancel`, { method: "POST" }), { invalidate: [["inference"]], successMessage: "Cancellation requested" });
  const crumbs = [{ label: "Inference Benchmarks", href: "/inference" }, { label: "Sweep" }];
  if (q.error && !q.data) {
    return (
      <>
        <PageHeader title="Benchmark sweep" breadcrumbs={crumbs} />
        <ErrorState error={q.error} onRetry={() => void q.refetch()} />
      </>
    );
  }
  if (!q.data) return <LoadingState variant="detail" />;
  const s = q.data;
  const done = s.items.filter((i) => isTerminalJobStatus(i.status)).length;
  const name = (s.items[0]?.name ?? "Sweep").replace(/\s*\[[^\]]*\]$/, "");
  const ms = (v: number | null | undefined) => (v === null || v === undefined ? "n/a" : v.toFixed(0));
  return (
    <div className="space-y-5">
      <PageHeader className="mb-0" title={name} breadcrumbs={crumbs} badges={<><Badge variant="outline">sweep over {s.parameter}</Badge>{s.is_mock_target ? <MockBadge what="model" /> : null}</>} description={`${s.items.length} benchmarks that differ only in ${s.parameter}. Points that failed or were cancelled keep their status and leave a gap in the charts.`} />
      <JobBanner status={s.status} done={done} total={s.items.length} onCancel={() => cancel.mutate()} cancelling={cancel.isPending} cancelRequested={s.items.some((i) => i.cancel_requested)} noun="sweep" />
      <NotesList notes={s.notes} title="Notes" tone={s.is_mock_target ? "warning" : "info"} />
      <div className="grid gap-4 xl:grid-cols-2" data-testid="sweep-charts">
        <SweepChart sweep={s} title={`Throughput vs ${s.parameter}`} description="Successful requests per second." keys={[["requests_per_second", "Requests/s"]]} format={(v) => formatNumber(v, 1)} yLabel="Requests per second" />
        <SweepChart sweep={s} title={`Latency vs ${s.parameter}`} description="End-to-end latency percentiles." keys={[["latency_p50_ms", "P50"], ["latency_p95_ms", "P95"], ["latency_p99_ms", "P99"]]} format={ms} yLabel="Milliseconds" />
        <SweepChart sweep={s} title={`Time to first token vs ${s.parameter}`} description="Streaming only; a gap means it was not measurable." keys={[["ttft_p50_ms", "TTFT P50"], ["ttft_p95_ms", "TTFT P95"]]} format={ms} yLabel="Milliseconds" />
        <SweepChart sweep={s} title={`Output tokens/s vs ${s.parameter}`} description="Aggregate generation throughput." keys={[["output_tokens_per_second", "Output tokens/s"]]} format={(v) => formatNumber(v, 0)} yLabel="Output tokens per second" />
      </div>
      <Section title="Comparison table" testId="sweep-table">
        <MiniTable
          caption="Sweep comparison"
          head={[s.parameter, "Status", "Requests/s", "P50", "P95", "P99", "TTFT P50", "TTFT P95", "Inter-token P50", "Output tok/s", "Error rate", "Timeout rate", "Mean in flight", "Server queue (mean)", "Token source"]}
          align={["left", "left", ...Array.from({ length: 12 }, () => "right" as const), "left"]}
          rows={[...s.table].sort((a, b) => a.value - b.value).map((r) => {
            const why = r.reason ?? (r.status === "COMPLETED" ? "Not measured for this point." : `No result: the point is ${String(r.status).toLowerCase()}.`);
            const m = (k: string, f: "ms" | "number" | "percent") => <MetricValue key={k} align="right" value={n(r[k])} format={f} reason={why} />;
            return [
              <Link key="v" href={`/inference/benchmarks/${r.benchmark_id}`} className="font-mono font-medium hover:underline">{s.parameter}={r.value}</Link>,
              <div key="s"><StatusBadge status={r.status} />{r.reason ? <p className="mt-1 max-w-xs text-muted-foreground">{r.reason}</p> : null}</div>,
              m("requests_per_second", "number"), m("latency_p50_ms", "ms"), m("latency_p95_ms", "ms"), m("latency_p99_ms", "ms"), m("ttft_p50_ms", "ms"), m("ttft_p95_ms", "ms"), m("inter_token_p50_ms", "ms"), m("output_tokens_per_second", "number"), m("error_rate", "percent"), m("timeout_rate", "percent"), m("mean_in_flight", "number"), m("server_queue_mean", "number"),
              <span key="t" className="text-muted-foreground">{r.token_count_source ?? "n/a"}</span>,
            ];
          })}
        />
      </Section>
    </div>
  );
}
