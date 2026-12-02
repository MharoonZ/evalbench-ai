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

/** Test results grouped per suite with pass counts. Failing tests are listed first; messages expand on demand. */
export function TestResults({ results }: { results: TestResultItem[] }) {
  const suites = new Map<string, TestResultItem[]>();
  for (const r of results) {
    const k = r.suite ?? "(no suite)";
    suites.set(k, [...(suites.get(k) ?? []), r]);
  }
  if (results.length === 0) return <p className="text-xs text-muted-foreground">No test results were recorded for this response.</p>;
  const isPass = (t: TestResultItem) => ["passed", "pass"].includes((t.outcome ?? "").toLowerCase());
  return (
    <div className="space-y-2" data-testid="test-results">
      {Array.from(suites.entries()).map(([suite, items]) => {
        const passed = items.filter(isPass).length;
        const ordered = [...items].sort((x, y) => Number(isPass(x)) - Number(isPass(y)));
        return (
          <details key={suite} className="rounded-md border border-border" data-suite={suite}>
            <summary className="flex cursor-pointer items-center gap-2 px-2.5 py-1.5 text-xs">
              <code className="font-mono font-medium">{suite}</code>
              <Badge variant={passed === items.length ? "success" : "danger"}>
                {passed}/{items.length} passed
              </Badge>
              {passed !== items.length ? <span className="text-muted-foreground">{items.length - passed} not passing</span> : null}
            </summary>
            <ul className="scrollbar-thin max-h-96 divide-y divide-border overflow-y-auto border-t border-border">
              {ordered.map((t, i) => (
                <li key={i} className="px-2.5 py-1.5 text-xs">
                  <div className="flex items-center justify-between gap-2">
                    <code className="min-w-0 font-mono break-all">{t.name ?? "(unnamed test)"}</code>
                    <StatusBadge status={OUTCOME_STATUS[(t.outcome ?? "").toLowerCase()] ?? t.outcome ?? "unknown"} />
                  </div>
                  {t.message ? (
                    <details className="mt-1">
                      <summary className="cursor-pointer text-2xs text-muted-foreground">Failure output</summary>
                      <pre className="scrollbar-thin mt-1 max-h-56 overflow-auto rounded-sm bg-surface-2/60 p-1.5 font-mono text-2xs whitespace-pre-wrap text-muted-foreground">{t.message}</pre>
                    </details>
                  ) : null}
                </li>
              ))}
            </ul>
          </details>
        );
      })}
    </div>
  );
}

function hasValue(v: unknown): v is CandidateMetric & { reason?: string | null; details?: unknown } {
  return !!v && typeof v === "object" && !Array.isArray(v) && "value" in (v as object);
}

/**
 * Automated metric values attached to a response (status-aware; null is n/a with the recorded reason,
 * never 0). Understands both `{value, status, kind}` (evaluation runs) and `{value, reason, details}`
 * (coding scores); other entries are shown verbatim.
 */
export function ResponseMetrics({ metrics }: { metrics: BlindResponse["metrics"] }) {
  // "values" repeats the per-metric values of coding scores as a flat map
  const entries = Object.entries(metrics ?? {}).filter(([k, v]) => !(k === "values" && v && typeof v === "object"));
  if (entries.length === 0) return <p className="text-xs text-muted-foreground">No automated metrics are attached to this response.</p>;
  const scored = entries.filter(([, v]) => hasValue(v) || typeof v === "number" || v === null);
  const other = entries.filter(([, v]) => !(hasValue(v) || typeof v === "number" || v === null));
  return (
    <div className="space-y-2" data-testid="response-metrics">
      <ul className="space-y-1">
        {scored.map(([k, v]) => (
          <li key={k} className="flex items-center justify-between gap-3 text-xs">
            <span className="flex min-w-0 items-center gap-1.5">
              <code className="truncate font-mono text-muted-foreground">{k}</code>
              {hasValue(v) ? <MetricKindBadge kind={v.kind} compact /> : null}
            </span>
            {hasValue(v) ? <MetricValue value={v.value} status={v.status} reason={typeof v.reason === "string" ? v.reason : undefined} /> : <MetricValue value={v as number | null} />}
          </li>
        ))}
      </ul>
      {other.map(([k, v]) =>
        typeof v === "string" ? (
          <p key={k} className="flex justify-between gap-3 text-xs">
            <code className="font-mono text-muted-foreground">{k}</code>
            <span className="min-w-0 font-mono break-all">{v}</span>
          </p>
        ) : (
          <details key={k}>
            <summary className="cursor-pointer font-mono text-xs text-muted-foreground">{k}</summary>
            <JsonViewer value={v} expandDepth={1} className="mt-1" label={k} />
          </details>
        ),
      )}
      {scored.some(([, v]) => hasValue(v) && v.details !== undefined && v.details !== null) ? (
        <details>
          <summary className="cursor-pointer text-xs text-muted-foreground">How each score was computed</summary>
          <JsonViewer value={Object.fromEntries(scored.filter(([, v]) => hasValue(v) && v.details).map(([k, v]) => [k, (v as { details: unknown }).details]))} expandDepth={1} className="mt-1" label="Score details" />
        </details>
      ) : null}
    </div>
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
