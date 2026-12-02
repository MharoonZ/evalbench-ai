"use client";

import { Trash2 } from "lucide-react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import * as React from "react";

import { ChartCard, seriesColor, type ChartSeries } from "@/components/charts";
import { HistogramChart, XYLineChart } from "@/components/charts/lab-charts";
import { useConfirm } from "@/components/shared/confirm-dialog";
import { DataTable } from "@/components/shared/data-table";
import { DownloadButton } from "@/components/shared/download-button";
import { JsonViewer } from "@/components/shared/json-viewer";
import { MetricValue } from "@/components/shared/metric-value";
import { KeyValue, StatTile } from "@/components/shared/misc";
import { PageHeader } from "@/components/shared/page-header";
import { EstimatedBadge, MockBadge, SyntheticBadge } from "@/components/shared/provenance";
import { EmptyState, ErrorState, LoadingState } from "@/components/shared/states";
import { StatusBadge } from "@/components/shared/status-badge";
import { Alert } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { api } from "@/lib/api/client";
import { isActiveStatus, useApiMutation } from "@/lib/api/hooks";
import { useBenchmark, type BenchmarkDetail, type BenchmarkSummary, type Dist, type PrecisionSummary } from "@/lib/api/labs/inference";
import { formatBytes, formatMs, formatNumber, formatScore, formatSeconds, formatSigned } from "@/lib/format";

import { JobBanner, ManifestSection, MiniTable, NaReason, NotesList, Section } from "../labs/common";
import { KIND_LABEL } from "./inference-page";

const mono = (v: React.ReactNode) => <span className="font-mono whitespace-nowrap tabular">{v}</span>;

function DistTile({ label, d, reason, pick = "p50", badge }: { label: string; d: Dist | null | undefined; reason: string; pick?: "p50" | "p95" | "p99"; badge?: React.ReactNode }) {
  return <StatTile label={label} badge={badge} value={<MetricValue value={d?.[pick]} format="ms" reason={reason} />} sub={d && d.n > 0 ? `mean ${formatMs(d.mean)} · p95 ${formatMs(d.p95)} · max ${formatMs(d.max)} · n=${d.n}` : reason} />;
}

function hist(h: { edges: number[]; counts: number[] } | null | undefined) {
  return h ? h.counts.map((count, i) => ({ lo: h.edges[i], hi: h.edges[i + 1], count })) : [];
}

function LoadBenchmark({ b, s }: { b: BenchmarkDetail; s: Partial<BenchmarkSummary> }) {
  const none = b.status_reason ?? "No successful request was measured.";
  const ttftNa = s.ttft_unavailable_reason ?? (s.streaming === false ? "Streaming was disabled, so the first token cannot be timed." : none);
  const tokenBadge = s.token_counts_estimated ? <EstimatedBadge reason={`Token counts are estimated (source: ${s.token_count_source ?? "unknown"}), not reported by the server.`} /> : null;
  const series = b.series ?? {};
  const lat = hist(series.latency_histogram);
  const ttft = hist(series.ttft_histogram);
  const lot = (series.latency_over_time ?? []).filter((p) => p.status === "ok");
  const failedOverTime = (series.latency_over_time ?? []).length - lot.length;
  const lotSeries: ChartSeries[] = [
    { key: "latency_ms", label: "End-to-end latency", color: seriesColor(0) },
    { key: "ttft_ms", label: "Time to first token", color: seriesColor(1) },
  ];
  const depthSeries: ChartSeries[] = [
    { key: "in_flight", label: "In flight", color: seriesColor(0) },
    { key: "client_queued", label: "Queued in the client", color: seriesColor(1) },
  ];
  const sqSeries: ChartSeries[] = [
    { key: "running", label: "Running on the server", color: seriesColor(2) },
    { key: "waiting", label: "Waiting on the server", color: seriesColor(3) },
  ];
  const sq = s.server_queue;
  return (
    <>
      <NotesList notes={s.notes} title="Notes" tone={b.is_mock_target ? "warning" : "info"} />
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4" data-testid="inference-kpis">
        <StatTile label="Requests / s" value={<MetricValue value={s.requests_per_second} format="number" reason={none} />} sub={`${s.successful ?? 0} of ${s.attempted ?? 0} succeeded in ${formatSeconds(s.duration_s)} · ${s.mode ?? "n/a"} loop${s.target_request_rate ? ` · target ${s.target_request_rate} req/s` : ""}${s.warmup_requests ? ` · ${s.warmup_requests} warm-up request(s) excluded` : ""}`} />
        <DistTile label="Latency P50" d={s.latency_ms} reason={none} />
        <DistTile label="Latency P95" d={s.latency_ms} reason={none} pick="p95" />
        <DistTile label="Latency P99" d={s.latency_ms} reason={none} pick="p99" />
        <DistTile label="Time to first token (P50)" d={s.ttft_ms} reason={ttftNa} />
        <DistTile label="Inter-token latency (P50)" d={s.inter_token_ms} reason={ttftNa} />
        <DistTile label="Time per output token (P50)" d={s.time_per_output_token_ms} reason={ttftNa} />
        <StatTile label="Output tokens / s" badge={tokenBadge} value={<MetricValue value={s.output_tokens_per_second} format="number" estimated={s.token_counts_estimated} reason={none} />} sub={`${formatNumber(s.total_output_tokens)} output tokens · token counts from: ${s.token_count_source ?? "n/a"}`} />
        <StatTile label="Input tokens / s" badge={tokenBadge} value={<MetricValue value={s.input_tokens_per_second} format="number" estimated={s.token_counts_estimated} reason={none} />} sub={`${formatNumber(s.total_input_tokens)} input tokens`} />
        <StatTile label="Error rate" value={<MetricValue value={s.error_rate} format="percent" reason="No request was attempted." />} sub={`${s.errors ?? 0} errors of ${s.attempted ?? 0} attempted`} />
        <StatTile label="Timeout rate" value={<MetricValue value={s.timeout_rate} format="percent" reason="No request was attempted." />} sub={`${s.timeouts ?? 0} timeouts · ${s.cancelled ?? 0} cancelled`} />
        <StatTile label="Cost per successful request" badge={s.cost?.estimated ? <EstimatedBadge reason="Computed from estimated token counts." /> : null} value={<MetricValue value={s.cost?.mean_per_successful_request} format="usd" reason={s.cost?.reason ?? "No cost information."} />} sub={s.cost?.available ? `total ${s.cost.total ?? "n/a"} ${s.cost.currency}` : (s.cost?.reason ?? "n/a")} />
      </div>

      {s.error_samples?.length ? (
        <Alert tone="danger" title={`Error samples (${s.error_samples.length})`}>
          <ul className="list-disc space-y-0.5 pl-4 font-mono text-xs">
            {s.error_samples.slice(0, 8).map((x, i) => (
              <li key={i}>{typeof x === "string" ? x : JSON.stringify(x)}</li>
            ))}
          </ul>
        </Alert>
      ) : null}

      <div className="grid gap-4 xl:grid-cols-2">
        <ChartCard title="Latency histogram" description="End-to-end latency of successful measured requests." table={{ columns: ["From (ms)", "To (ms)", "Requests"], rows: lat.map((x) => [Number(x.lo.toFixed(2)), Number(x.hi.toFixed(2)), x.count]) }}>
          {lat.length ? <HistogramChart ariaLabel="Latency histogram" bins={lat} format={(v) => (v === null || v === undefined ? "n/a" : v.toFixed(0))} xLabel="Latency (ms)" /> : <EmptyState compact title="No latency samples" description={none} />}
        </ChartCard>
        <ChartCard title="Time-to-first-token histogram" description="Successful streamed requests." table={{ columns: ["From (ms)", "To (ms)", "Requests"], rows: ttft.map((x) => [Number(x.lo.toFixed(2)), Number(x.hi.toFixed(2)), x.count]) }}>
          {ttft.length ? <HistogramChart ariaLabel="TTFT histogram" bins={ttft} color="var(--series-2)" format={(v) => (v === null || v === undefined ? "n/a" : v.toFixed(0))} xLabel="Time to first token (ms)" /> : <EmptyState compact title="Time to first token not available" description={ttftNa} />}
        </ChartCard>
        <ChartCard title="Latency over time" description={`Each point is one successful request at its completion time.${failedOverTime ? ` ${failedOverTime} failed request(s) are not drawn.` : ""}`} series={lotSeries} legendMark="line" table={{ columns: ["t (s)", "Latency (ms)", "TTFT (ms)", "Status"], rows: (series.latency_over_time ?? []).map((p) => [Number(p.t_s.toFixed(3)), p.latency_ms === null ? null : Number(p.latency_ms.toFixed(2)), p.ttft_ms === null ? null : Number(p.ttft_ms.toFixed(2)), p.status]) }}>
          {lot.length ? <XYLineChart ariaLabel="Latency over time" data={lot as unknown as Record<string, unknown>[]} xKey="t_s" series={lotSeries} format={(v) => (v === null || v === undefined ? "n/a" : v.toFixed(0))} xFormat={(v) => `${(v ?? 0).toFixed(1)}s`} xLabel="Time since start (s)" yLabel="Milliseconds" domain={[0, "auto"]} /> : <EmptyState compact title="No successful requests to plot" description={none} />}
        </ChartCard>
        <ChartCard title="In-flight requests and client queue" description={`Sampled by the load generator. Mean in flight ${formatScore(s.in_flight?.mean, 2)}, max ${s.in_flight?.max ?? "n/a"}.`} series={depthSeries} legendMark="line" table={{ columns: ["t (s)", "In flight", "Client queued"], rows: (series.in_flight ?? []).map((p) => [Number(p.t_s.toFixed(3)), p.in_flight, p.client_queued]) }}>
          {series.in_flight?.length ? <XYLineChart ariaLabel="In-flight requests" data={series.in_flight as unknown as Record<string, unknown>[]} xKey="t_s" series={depthSeries} format={(v) => formatNumber(v)} xFormat={(v) => `${(v ?? 0).toFixed(1)}s`} xLabel="Time since start (s)" yLabel="Requests" step domain={[0, "auto"]} /> : <EmptyState compact title="No depth samples were recorded" />}
        </ChartCard>
      </div>

      <div className="grid gap-4 xl:grid-cols-2">
        <Section title="Server queue" testId="server-queue" description={sq?.available ? `Scraped from ${sq.metric ?? "the server's metrics endpoint"}.` : undefined}>
          {sq?.available ? (
            <>
              <KeyValue columns={2} items={[{ label: "Waiting (mean / max)", value: mono(`${formatScore(sq.waiting?.mean, 2)} / ${sq.waiting?.max ?? "n/a"}`) }, { label: "Running (mean / max)", value: mono(`${formatScore(sq.running?.mean, 2)} / ${sq.running?.max ?? "n/a"}`) }]} />
              {series.server_queue?.length ? <XYLineChart ariaLabel="Server queue" height={180} data={series.server_queue as unknown as Record<string, unknown>[]} xKey="t_s" series={sqSeries} format={(v) => formatNumber(v, 1)} xFormat={(v) => `${(v ?? 0).toFixed(1)}s`} xLabel="Time since start (s)" yLabel="Requests" step dots domain={[0, "auto"]} /> : null}
            </>
          ) : (
            <NaReason reason={sq?.reason ?? "the server exposes no queue metrics"} />
          )}
        </Section>
        <Section title="GPU" testId="gpu-section">
          {s.gpu?.available ? <JsonViewer value={s.gpu.devices} expandDepth={2} label="GPU devices" /> : <NaReason reason={s.gpu?.reason ?? "no GPU metrics were collected"} />}
        </Section>
      </div>

      {(s.repetitions?.length ?? 0) > 1 ? (
        <Section title="Repetitions" description="The headline numbers pool all repetitions; this table shows run-to-run variation.">
          <MiniTable caption="Repetitions" head={["#", "Duration", "Successful / attempted", "Requests/s", "Output tokens/s", "P50", "P95"]} align={["left", "right", "right", "right", "right", "right", "right"]} rows={s.repetitions!.map((r) => [mono(r.repetition), mono(formatSeconds(r.duration_s)), mono(`${r.successful}/${r.attempted}`), mono(formatNumber(r.requests_per_second, 2)), mono(formatNumber(r.output_tokens_per_second, 1)), mono(formatMs(r.latency_p50_ms)), mono(formatMs(r.latency_p95_ms))])} />
        </Section>
      ) : null}

      <section aria-labelledby="req-h" className="space-y-2" data-testid="request-table">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 id="req-h" className="text-sm font-semibold">
            Per-request sample
            <span className="ml-2 font-normal text-muted-foreground">
              {series.requests?.length ?? 0} of {series.requests_total ?? 0} requests{series.requests_truncated ? " (truncated — download the full table)" : ""}
            </span>
          </h2>
          <div className="flex gap-2">
            {(["csv", "jsonl"] as const).map((f) =>
              b.requests_artifact_id ? (
                <DownloadButton key={f} path={`/inference/benchmarks/${b.id}/requests`} query={{ format: f }} fallbackName={`requests.${f}`}>
                  Full table ({f.toUpperCase()})
                </DownloadButton>
              ) : (
                <Button key={f} size="sm" variant="secondary" disabled aria-label={`Full table ${f.toUpperCase()} (no request table was stored for this benchmark)`}>
                  Full table ({f.toUpperCase()}) unavailable
                </Button>
              ),
            )}
          </div>
        </div>
        <DataTable
          caption="Per-request sample"
          dense
          rows={series.requests ?? []}
          rowKey={(r) => `${r.repetition}-${r.index}-${r.warmup}`}
          columns={[
            { id: "i", header: "#", sortValue: (r) => r.index, cell: (r) => mono(`${r.repetition}.${r.index}`) },
            { id: "st", header: "Status", sortValue: (r) => r.status, cell: (r) => (<span className="flex items-center gap-1.5"><StatusBadge status={r.status === "ok" ? "OK" : r.status === "timeout" ? "WARNING" : r.status === "cancelled" ? "CANCELLED" : "ERROR"} label={r.status} />{r.warmup ? <Badge variant="outline">warm-up</Badge> : null}</span>) },
            { id: "http", header: "HTTP", align: "right", cell: (r) => mono(r.http_status ?? "–") },
            { id: "lat", header: "Latency", align: "right", sortValue: (r) => r.latency_ms, cell: (r) => <MetricValue align="right" value={r.latency_ms} format="ms" reason={r.error ?? "The request did not complete."} /> },
            { id: "ttft", header: "TTFT", align: "right", sortValue: (r) => r.ttft_ms, cell: (r) => <MetricValue align="right" value={r.ttft_ms} format="ms" reason={r.error ?? ttftNa} /> },
            { id: "tpot", header: "Per output token", align: "right", sortValue: (r) => r.time_per_output_token_ms, cell: (r) => <MetricValue align="right" value={r.time_per_output_token_ms} format="ms" reason={r.error ?? ttftNa} /> },
            { id: "q", header: "Client queue", align: "right", cell: (r) => <MetricValue align="right" value={r.client_queue_ms} format="ms" /> },
            { id: "tok", header: "Tokens in → out", align: "right", cell: (r) => mono(`${r.input_tokens ?? "n/a"} → ${r.output_tokens ?? "n/a"}`) },
            { id: "src", header: "Token source", cell: (r) => (r.token_source && r.token_source !== "provider" ? <Badge variant="outline">{r.token_source} (estimate)</Badge> : <span className="text-xs text-muted-foreground">{r.token_source ?? "n/a"}</span>) },
            { id: "err", header: "Error", cell: (r) => (r.error ? <span className="line-clamp-2 max-w-xs font-mono text-xs text-danger">{r.error}</span> : <span className="text-xs text-subtle-foreground">—</span>) },
          ]}
          empty={<EmptyState compact title="No request records" description={isActiveStatus(b.status) ? "Records appear when the benchmark finishes." : none} />}
        />
      </section>
    </>
  );
}

function Precision({ s }: { s: Partial<PrecisionSummary> }) {
  const v = s.variants ?? [];
  return (
    <div className="space-y-4" data-testid="precision-view">
      <Alert tone="warning" title="Synthetic tiny-model demo">
        {s.model_description ?? "A toy model trained in-process."} Device <span className="font-mono">{s.device ?? "n/a"}</span>, {formatNumber(s.n_parameters)} parameters, {formatNumber(s.eval_tokens)} evaluation tokens. The numbers show how the comparison works; they are not evidence about real models.
      </Alert>
      <NotesList notes={s.notes} title="Notes" tone="info" />
      <Section title="Precision variants" description="Each variant is compared with the float32 baseline on the same evaluation tokens. A variant that cannot run on this host is listed with its reason, never with numbers.">
        <MiniTable
          caption="Precision variants"
          head={["Variant", "Status", "Median latency", "Speed-up", "Tokens/s", "Parameter bytes", "Size ratio", "Max |Δ logit|", "Mean |Δ logit|", "Top-1 agreement", "Perplexity", "Δ perplexity", "GPU peak memory"]}
          align={["left", "left", "right", "right", "right", "right", "right", "right", "right", "right", "right", "right", "left"]}
          rows={v.map((x) => {
            const why = x.reason ?? "This variant did not run.";
            return [
              <span key="n" className="font-mono font-medium whitespace-nowrap">{x.name} {x.is_baseline ? <Badge variant="outline">baseline</Badge> : null}</span>,
              <div key="s">
                <StatusBadge status={x.status === "ok" ? "OK" : x.status === "unsupported" ? "UNSUPPORTED" : x.status === "failed" ? "FAILED" : x.status} />
                {x.reason ? <p className="mt-1 max-w-xs text-muted-foreground">{x.reason}</p> : null}
              </div>,
              <MetricValue key="l" align="right" value={x.latency_ms_median} format="ms" reason={why} />,
              x.speedup_vs_baseline === null ? <MetricValue key="sp" value={null} reason={why} /> : mono(`${x.speedup_vs_baseline.toFixed(2)}×`),
              <MetricValue key="t" align="right" value={x.tokens_per_second} format="int" reason={why} />,
              mono(formatBytes(x.parameter_bytes)),
              x.parameter_bytes_ratio === null ? <MetricValue key="r" value={null} reason={why} /> : mono(`${x.parameter_bytes_ratio.toFixed(2)}×`),
              mono(x.max_abs_logit_diff === null ? "n/a" : x.max_abs_logit_diff.toExponential(2)),
              mono(x.mean_abs_logit_diff === null ? "n/a" : x.mean_abs_logit_diff.toExponential(2)),
              <MetricValue key="a" align="right" value={x.top1_agreement} format="percent" reason={why} />,
              <MetricValue key="p" align="right" value={x.perplexity} format="score" reason={x.task_quality_reason ?? why} />,
              mono(x.perplexity_delta === null ? "n/a" : formatSigned(x.perplexity_delta, 5)),
              x.gpu_peak_memory_bytes !== null ? mono(formatBytes(x.gpu_peak_memory_bytes)) : <NaReason key="g" reason={x.gpu_memory_reason} />,
            ];
          })}
        />
      </Section>
      <Section title="Untested paths" description="Code paths that exist but could not be exercised in this environment.">
        {s.untested_paths?.length ? (
          <ul className="list-disc space-y-1 pl-5 text-sm" data-testid="untested-paths">
            {s.untested_paths.map((p, i) => (
              <li key={i}>{p}</li>
            ))}
          </ul>
        ) : (
          <p className="text-sm text-muted-foreground">None reported.</p>
        )}
      </Section>
    </div>
  );
}

export function BenchmarkDetailPage({ id }: { id: string }) {
  const q = useBenchmark(id);
  const router = useRouter();
  const confirm = useConfirm();
  const cancel = useApiMutation(() => api<unknown>(`/inference/benchmarks/${id}/cancel`, { method: "POST" }), { invalidate: [["inference"]], successMessage: "Cancellation requested" });
  const del = useApiMutation(() => api<void>(`/inference/benchmarks/${id}`, { method: "DELETE" }), { invalidate: [["inference", "list"], ["overview"]], successMessage: "Benchmark deleted", onSuccess: () => router.push("/inference") });
  const crumbs = [{ label: "Inference Benchmarks", href: "/inference" }, { label: q.data?.name ?? "Benchmark" }];
  if (q.error && !q.data) {
    return (
      <>
        <PageHeader title="Inference benchmark" breadcrumbs={crumbs} />
        <ErrorState error={q.error} onRetry={() => void q.refetch()} />
      </>
    );
  }
  if (!q.data) return <LoadingState variant="detail" />;
  const b = q.data;
  const active = isActiveStatus(b.status);
  const hasSummary = b.summary && Object.keys(b.summary).length > 0;
  const load = b.config.load;
  return (
    <div className="space-y-5">
      <PageHeader
        className="mb-0"
        title={b.name}
        breadcrumbs={crumbs}
        badges={
          <>
            <Badge variant="outline">{KIND_LABEL[b.kind] ?? b.kind}</Badge>
            {b.is_mock_target ? <MockBadge what="model" /> : null}
            {b.kind === "precision" && b.is_synthetic ? <SyntheticBadge what="dataset" /> : null}
          </>
        }
        description={
          b.kind === "precision" ? (
            "Numerical precision comparison on a tiny model trained in-process."
          ) : (
            <>
              Target <span className="font-mono text-foreground">{b.target === "mock" ? "built-in mock server" : String(b.config.model?.name ?? b.config.model?.model_id ?? "registered model")}</span>
              {load ? <> · {String(load.num_requests)} requests × {String(load.repetitions)} · concurrency {String(load.concurrency)} · {load.request_rate ? `${String(load.request_rate)} req/s ${String(load.arrival)}` : "closed loop"} · {String(load.input_tokens)} → {String(load.output_tokens)} tokens · {load.stream ? "streaming" : "non-streaming"}</> : null}
            </>
          )
        }
        actions={
          <>
            {b.group_id ? (
              <Button asChild variant="secondary">
                <Link href={`/inference/sweeps/${b.group_id}`}>Sweep comparison</Link>
              </Button>
            ) : null}
            <Button
              variant="destructive-outline"
              disabled={active || del.isPending}
              aria-label={active ? "Delete (cancel the running benchmark first)" : "Delete benchmark"}
              onClick={async () => {
                if (await confirm({ title: "Delete this benchmark?", description: "Its results and request table are removed.", destructive: true, confirmLabel: "Delete" })) del.mutate();
              }}
            >
              <Trash2 /> Delete
            </Button>
          </>
        }
      />
      <JobBanner status={b.status} error={b.error} done={b.progress?.completed} total={b.progress?.total} stage={active ? b.progress?.phase : null} startedAt={b.started_at} finishedAt={b.finished_at} onCancel={() => cancel.mutate()} cancelling={cancel.isPending} cancelRequested={b.cancel_requested} noun="benchmark">
        {active && b.progress?.failed ? <span className="text-xs text-danger">{b.progress.failed} failed so far</span> : null}
      </JobBanner>
      {b.status_reason ? <Alert tone="warning" title="Status reason">{b.status_reason}</Alert> : null}
      {hasSummary ? b.kind === "precision" ? <Precision s={b.summary} /> : <LoadBenchmark b={b} s={b.summary} /> : <EmptyState compact title={active ? "Measuring…" : "This benchmark produced no results"} description={active ? "Results appear when the job completes. Progress is polled from the API." : (b.error ?? b.status_reason ?? undefined)} />}
      <Section title="Configuration">
        <JsonViewer value={b.config} expandDepth={1} label="Benchmark configuration" />
      </Section>
      <ManifestSection manifest={b.manifest} />
    </div>
  );
}
