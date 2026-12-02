"use client";

import Link from "next/link";
import * as React from "react";

import { ChartCard, GroupedBarChart } from "@/components/charts";
import { MetricValue } from "@/components/shared/metric-value";
import { PageHeader } from "@/components/shared/page-header";
import { MockBadge } from "@/components/shared/provenance";
import { ErrorState, LoadingState } from "@/components/shared/states";
import { StatusBadge } from "@/components/shared/status-badge";
import { Alert } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Select } from "@/components/ui/input";
import { ragMetricLabel, useRagSweep, type RagPaired } from "@/lib/api/labs/rag";
import { formatPercent, formatPValue, formatScore, formatSigned } from "@/lib/format";

import { MiniTable, NotesList, Section, useQueryParam } from "../labs/common";

const paramLabel = (params: Record<string, unknown>) => Object.entries(params).map(([k, v]) => `${k.split(".").pop()}=${String(v)}`).join(", ");

function Verdict({ p, higher }: { p: RagPaired | undefined; higher: boolean }) {
  if (!p || p.mean_delta === null || p.p_value === null) return <Badge variant="outline">not comparable</Badge>;
  if (!p.significant) return <Badge variant="neutral">no significant difference</Badge>;
  return p.mean_delta > 0 === higher ? <Badge variant="success">better than baseline</Badge> : <Badge variant="danger">worse than baseline</Badge>;
}

export function RagSweepPage({ id }: { id: string }) {
  const q = useRagSweep(id);
  const [metricParam, setMetric] = useQueryParam("metric");
  const crumbs = [{ label: "RAG Laboratory", href: "/rag" }, { label: "Sweep comparison" }];
  if (q.error && !q.data) {
    return (
      <>
        <PageHeader title="RAG sweep" breadcrumbs={crumbs} />
        <ErrorState error={q.error} onRetry={() => void q.refetch()} />
      </>
    );
  }
  if (!q.data) return <LoadingState variant="detail" />;
  const c = q.data;
  const metric = c.metrics.includes(metricParam) ? metricParam : (c.metrics.includes("ndcg_at_k") ? "ndcg_at_k" : c.metrics[0]) ?? "";
  const baseline = c.rows.find((r) => r.experiment_id === c.baseline_id);
  const higher = c.rows[0]?.metrics[metric]?.higher_is_better ?? true;
  const title = (c.rows[0]?.name ?? c.pending[0]?.name ?? "Sweep").split(" | ")[0];
  const chartRows = c.rows.map((r) => {
    const m = r.metrics[metric];
    return { label: paramLabel(r.params), v: m?.mean ?? null, v__ci: m && m.mean !== null && m.ci_low !== null && m.ci_high !== null ? [m.ci_low, m.ci_high] : undefined, err: m && m.mean !== null && m.ci_low !== null && m.ci_high !== null ? [m.mean - m.ci_low, m.ci_high - m.mean] : undefined };
  });
  return (
    <div className="space-y-5">
      <PageHeader className="mb-0" title={title} breadcrumbs={crumbs} badges={c.rows.some((r) => r.is_mock) ? <MockBadge what="run" /> : null} description={`${c.n_finished} of ${c.n_experiments} experiments finished · varied: ${c.varied.join(", ") || "nothing"}. The baseline is the first experiment of the grid.`} />
      {c.pending.length ? (
        <Alert tone={c.pending.some((p) => p.status === "FAILED") ? "danger" : "info"} title={`${c.pending.length} experiment(s) are not part of the comparison`}>
          <ul className="space-y-1.5" data-testid="sweep-pending">
            {c.pending.map((p) => (
              <li key={p.id}>
                <span className="flex flex-wrap items-center gap-2">
                  <StatusBadge status={p.status} />
                  <Link href={`/rag/experiments/${p.id}`} className="font-medium text-foreground hover:underline">{p.name}</Link>
                </span>
                {p.error ? <span className="mt-0.5 line-clamp-2 font-mono text-xs break-all">{p.error}</span> : null}
              </li>
            ))}
          </ul>
        </Alert>
      ) : null}
      <NotesList notes={c.notes} title="How to read this comparison" tone="info" />
      {c.rows.length === 0 ? (
        <Alert tone="neutral" title="No finished experiment yet">The comparison appears as soon as one experiment of the sweep completes.</Alert>
      ) : (
        <>
          <ChartCard
            title={`${ragMetricLabel(metric)} by configuration`}
            description={`Mean over measured questions with 95% bootstrap CI whiskers (${higher ? "higher" : "lower"} is better).`}
            table={{ columns: ["Configuration", "Mean", "CI low", "CI high", "n"], rows: c.rows.map((r) => [paramLabel(r.params), r.metrics[metric]?.mean ?? null, r.metrics[metric]?.ci_low ?? null, r.metrics[metric]?.ci_high ?? null, r.metrics[metric]?.n ?? null]) }}
            badges={
              <Select aria-label="Metric" value={metric} onChange={(e) => setMetric(e.target.value)} className="h-7 w-56 text-xs">
                {c.metrics.map((m) => (
                  <option key={m} value={m}>{ragMetricLabel(m)}</option>
                ))}
              </Select>
            }
          >
            <GroupedBarChart ariaLabel={`${ragMetricLabel(metric)} by configuration`} data={chartRows} xKey="label" series={[{ key: "v", label: ragMetricLabel(metric), color: "var(--series-1)", errorKey: "err" }]} format={(v) => formatScore(v)} domain={[0, 1]} height={260} />
          </ChartCard>
          <Section title={`Paired statistics vs baseline · ${ragMetricLabel(metric)}`} testId="rag-paired" description={`Baseline: ${baseline ? paramLabel(baseline.params) : "n/a"}. Paired bootstrap over the questions measured in both experiments; no multiple-comparison correction is applied.`}>
            <MiniTable
              caption="Paired statistics vs baseline"
              head={["Configuration", "Mean", "Δ vs baseline", "95% CI of Δ", "p-value", "Pairs", "Wins / losses / ties", "Verdict"]}
              align={["left", "right", "right", "right", "right", "right", "right", "left"]}
              rows={c.rows.map((r) => {
                const p = r.vs_baseline?.[metric];
                const isBase = r.experiment_id === c.baseline_id;
                return [
                  <Link key="n" href={`/rag/experiments/${r.experiment_id}`} className="font-mono font-medium hover:underline">{paramLabel(r.params)}</Link>,
                  <MetricValue key="m" align="right" value={r.metrics[metric]?.mean} reason="Not measured in this experiment." />,
                  isBase ? <span key="d" className="text-subtle-foreground">baseline</span> : <span key="d" className="font-mono tabular">{formatSigned(p?.mean_delta)}</span>,
                  isBase || !p ? "" : <span key="c" className="font-mono whitespace-nowrap text-muted-foreground tabular">[{formatSigned(p.ci_low)}, {formatSigned(p.ci_high)}]</span>,
                  isBase ? "" : <span key="p" className="font-mono tabular">{formatPValue(p?.p_value)}</span>,
                  isBase ? "" : <span key="np" className="font-mono tabular">{p?.n_pairs ?? "n/a"}</span>,
                  isBase || !p ? "" : <span key="w" className="font-mono tabular">{p.wins_b} / {p.wins_a} / {p.ties}</span>,
                  isBase ? <Badge key="v" variant="outline">baseline</Badge> : <Verdict key="v" p={p} higher={higher} />,
                ];
              })}
            />
          </Section>
          <Section title="All metrics" testId="rag-sweep-table" description="“★ best” marks the best mean per metric as reported by the API; check the paired statistics before concluding that a configuration is better.">
            <MiniTable
              caption="Sweep comparison"
              head={["Configuration", "Answers correct", "Errors", ...c.metrics.map(ragMetricLabel)]}
              align={["left", "right", "right", ...c.metrics.map(() => "right" as const)]}
              rows={c.rows.map((r) => [
                <div key="n" className="whitespace-nowrap">
                  <Link href={`/rag/experiments/${r.experiment_id}`} className="font-mono font-medium hover:underline">{paramLabel(r.params)}</Link>
                  {r.experiment_id === c.baseline_id ? <Badge variant="outline" className="ml-2">baseline</Badge> : null}
                </div>,
                <span key="a" className="font-mono tabular">{formatPercent(r.accuracy)}</span>,
                <span key="e" className={r.n_errors ? "font-mono text-danger tabular" : "font-mono tabular"}>{r.n_errors}</span>,
                ...c.metrics.map((m) => (
                  <span key={m} className="flex flex-col items-end whitespace-nowrap">
                    <MetricValue align="right" value={r.metrics[m]?.mean} reason="Not measured in this experiment." />
                    {c.best[m] === r.experiment_id ? <span className="text-2xs font-medium text-success">★ best</span> : null}
                  </span>
                )),
              ])}
            />
          </Section>
        </>
      )}
    </div>
  );
}
