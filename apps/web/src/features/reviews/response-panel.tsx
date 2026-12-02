"use client";

import * as React from "react";

import { CodeDiffViewer } from "@/components/shared/code-diff-viewer";
import { JsonViewer } from "@/components/shared/json-viewer";
import { MetricValue } from "@/components/shared/metric-value";
import { TextBlock } from "@/components/shared/misc";
import { MetricKindBadge } from "@/components/shared/provenance";
import { StatusBadge } from "@/components/shared/status-badge";
import { TraceViewer } from "@/components/shared/trace-viewer";
import { Badge } from "@/components/ui/badge";
import type { BlindResponse, CandidateMetric, TestResultItem } from "@/lib/api/types";
import { cn } from "@/lib/utils";

const OUTCOME_STATUS: Record<string, string> = { passed: "PASSED", pass: "PASSED", failed: "FAILED", fail: "FAILED", error: "ERROR", skipped: "SKIPPED" };

/** Test results grouped per suite with pass counts; failed tests show their message. */
export function TestResults({ results }: { results: TestResultItem[] }) {
  const suites = new Map<string, TestResultItem[]>();
  for (const r of results) {
    const k = r.suite ?? "(no suite)";
    suites.set(k, [...(suites.get(k) ?? []), r]);
  }
  if (results.length === 0) return <p className="text-xs text-muted-foreground">No test results were recorded for this response.</p>;
  return (
    <div className="space-y-2" data-testid="test-results">
      {Array.from(suites.entries()).map(([suite, items]) => {
        const passed = items.filter((i) => ["passed", "pass"].includes((i.outcome ?? "").toLowerCase())).length;
        return (
          <details key={suite} className="rounded-md border border-border" open={passed !== items.length}>
            <summary className="flex cursor-pointer items-center gap-2 px-2.5 py-1.5 text-xs">
              <code className="font-mono font-medium">{suite}</code>
              <Badge variant={passed === items.length ? "success" : "danger"}>
                {passed}/{items.length} passed
              </Badge>
            </summary>
            <ul className="divide-y divide-border border-t border-border">
              {items.map((t, i) => (
                <li key={i} className="px-2.5 py-1.5 text-xs">
                  <div className="flex items-center justify-between gap-2">
                    <code className="min-w-0 truncate font-mono">{t.name ?? "(unnamed test)"}</code>
                    <StatusBadge status={OUTCOME_STATUS[(t.outcome ?? "").toLowerCase()] ?? t.outcome ?? "unknown"} />
                  </div>
                  {t.message ? <pre className="mt-1 overflow-x-auto rounded-sm bg-surface-2/60 p-1.5 font-mono text-2xs whitespace-pre-wrap text-muted-foreground">{t.message}</pre> : null}
                </li>
              ))}
            </ul>
          </details>
        );
      })}
    </div>
  );
}

function isCandidateMetric(v: unknown): v is CandidateMetric {
  return !!v && typeof v === "object" && "value" in (v as object);
}

/** Automated metric values attached to a response (status-aware; null is n/a, never 0). */
export function ResponseMetrics({ metrics }: { metrics: BlindResponse["metrics"] }) {
  const entries = Object.entries(metrics ?? {});
  if (entries.length === 0) return <p className="text-xs text-muted-foreground">No automated metrics are attached to this response.</p>;
  return (
    <ul className="space-y-1" data-testid="response-metrics">
      {entries.map(([k, v]) => (
        <li key={k} className="flex items-center justify-between gap-3 text-xs">
          <span className="flex min-w-0 items-center gap-1.5">
            <code className="truncate font-mono text-muted-foreground">{k}</code>
            {isCandidateMetric(v) ? <MetricKindBadge kind={v.kind} compact /> : null}
          </span>
          {isCandidateMetric(v) ? (
            <MetricValue value={v.value} status={v.status} />
          ) : typeof v === "number" ? (
            <MetricValue value={v} />
          ) : v === null ? (
            <MetricValue value={null} />
          ) : (
            <span className="font-mono">{typeof v === "string" ? v : JSON.stringify(v)}</span>
          )}
        </li>
      ))}
    </ul>
  );
}

/**
 * One side of a pairwise comparison. In blind mode pass only the anonymised title ("Response 1");
 * `identity` is for the unblinded adjudication view.
 */
export function ResponsePanel({ title, identity, response, kind, showSignals, className, accent }: { title: string; identity?: React.ReactNode; response: BlindResponse; kind: "response" | "coding"; showSignals: boolean; className?: string; accent?: string }) {
  const extra = response.extra ?? {};
  return (
    <section aria-label={title} className={cn("flex min-w-0 flex-col rounded-lg border border-border bg-surface shadow-card", className)} data-testid="response-panel">
      <header className="flex flex-wrap items-center gap-2 border-b border-border px-3 py-2">
        {accent ? <span aria-hidden className="size-2.5 rounded-[2px]" style={{ background: accent }} /> : null}
        <h3 className="text-sm font-semibold">{title}</h3>
        {identity}
      </header>
      <div className="space-y-3 p-3">
        {kind === "coding" ? (
          <>
            <div>
              <p className="mb-1 text-2xs font-medium tracking-wide text-subtle-foreground uppercase">Code changes</p>
              <CodeDiffViewer diff={response.diff} emptyLabel="This response contains no code changes." />
            </div>
            {response.output_text ? (
              <div>
                <p className="mb-1 text-2xs font-medium tracking-wide text-subtle-foreground uppercase">Message</p>
                <TextBlock mono={false}>{response.output_text}</TextBlock>
              </div>
            ) : null}
            <div>
              <p className="mb-1 text-2xs font-medium tracking-wide text-subtle-foreground uppercase">Test results</p>
              <TestResults results={response.test_results ?? []} />
            </div>
            <div>
              <p className="mb-1 text-2xs font-medium tracking-wide text-subtle-foreground uppercase">Metrics</p>
              <ResponseMetrics metrics={response.metrics} />
            </div>
            {Object.keys(extra).length ? (
              <details>
                <summary className="cursor-pointer text-xs text-muted-foreground">Static analysis and change statistics</summary>
                <JsonViewer value={extra} expandDepth={1} className="mt-1.5" label={`${title} details`} />
              </details>
            ) : null}
          </>
        ) : (
          <>
            <TextBlock empty="empty response" mono={false} className="min-h-24 text-sm">
              {response.output_text}
            </TextBlock>
            {showSignals ? (
              <div className="rounded-md border border-dashed border-border p-2.5">
                <p className="mb-1.5 text-2xs font-medium tracking-wide text-subtle-foreground uppercase">Automated signals</p>
                <ResponseMetrics metrics={response.metrics} />
                {typeof extra.latency_ms === "number" ? (
                  <p className="mt-1.5 flex justify-between text-xs">
                    <span className="font-mono text-muted-foreground">latency</span>
                    <MetricValue value={extra.latency_ms} format="ms" />
                  </p>
                ) : null}
              </div>
            ) : null}
          </>
        )}
        {response.trace?.length ? (
          <details>
            <summary className="cursor-pointer text-xs text-muted-foreground">Tool-call trace ({response.trace.length} events)</summary>
            <TraceViewer events={response.trace} className="mt-2" />
          </details>
        ) : null}
      </div>
    </section>
  );
}
