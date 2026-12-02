"use client";

import { ChevronDown, ChevronRight, Quote } from "lucide-react";
import Link from "next/link";
import * as React from "react";

import { JsonViewer } from "@/components/shared/json-viewer";
import { MetricValue } from "@/components/shared/metric-value";
import { KeyValue, Mono, TextBlock } from "@/components/shared/misc";
import { PageHeader } from "@/components/shared/page-header";
import { EstimatedBadge, MetricKindBadge, MockBadge, SyntheticBadge } from "@/components/shared/provenance";
import { ErrorState, LoadingState } from "@/components/shared/states";
import { PassBadge, StatusBadge } from "@/components/shared/status-badge";
import { TraceViewer } from "@/components/shared/trace-viewer";
import { Alert } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { useRun, useRunSample } from "@/lib/api/hooks";
import type { MetricResult } from "@/lib/api/types";
import { formatNumber } from "@/lib/format";

function MetricRow({ m }: { m: MetricResult }) {
  const [open, setOpen] = React.useState(m.status !== "OK" || m.kind === "model_based");
  const d = m.details ?? {};
  const rationale = typeof d.rationale === "string" ? d.rationale : null;
  const evidence = Array.isArray(d.evidence) ? (d.evidence as unknown[]).map(String) : [];
  const reason = typeof d.reason === "string" ? d.reason : typeof d.error === "string" ? d.error : null;
  const rest = Object.fromEntries(Object.entries(d).filter(([k]) => !["rationale", "evidence", "reason", "estimate"].includes(k)));
  const hasRest = Object.keys(rest).length > 0;
  const id = `metric-${m.metric}`;
  return (
    <li className="rounded-md border border-border" data-testid="metric-result" data-metric={m.metric} data-status={m.status}>
      <button type="button" aria-expanded={open} aria-controls={id} onClick={() => setOpen((o) => !o)} className="flex w-full flex-wrap items-center gap-x-3 gap-y-1 rounded-md px-3 py-2 text-left hover:bg-surface-2/60">
        {open ? <ChevronDown className="size-4 shrink-0 text-muted-foreground" aria-hidden /> : <ChevronRight className="size-4 shrink-0 text-muted-foreground" aria-hidden />}
        <code className="font-mono text-sm font-medium">{m.metric}</code>
        <MetricKindBadge kind={m.kind} compact />
        {!m.higher_is_better ? <Badge variant="outline">lower is better</Badge> : null}
        {!m.normalized ? <Badge variant="outline">not normalized</Badge> : null}
        <span className="ml-auto flex items-center gap-3">
          {m.status === "OK" ? <PassBadge passed={m.passed} /> : null}
          <MetricValue value={m.value} status={m.status} reason={reason ?? undefined} className="text-sm" />
        </span>
      </button>
      {open ? (
        <div id={id} className="space-y-2.5 border-t border-border px-3 py-2.5">
          {m.status !== "OK" ? (
            <Alert tone={m.status === "FAILED" ? "danger" : "neutral"} title={m.status === "FAILED" ? "The scorer failed for this sample" : m.status === "UNSUPPORTED" ? "This metric does not apply to this sample" : "Required data is missing"}>
              {reason ? `${reason.replace(/[.\s]+$/, "")}.` : "No explanation was recorded."} This result is excluded from the metric&apos;s mean; it is not a score of 0.
            </Alert>
          ) : null}
          {m.kind === "model_based" ? (
            <div className="space-y-2">
              <p className="text-xs text-muted-foreground">Model-based estimate: produced by an LLM judge, not measured. Treat the score and rationale as one fallible opinion.</p>
              {rationale ? (
                <div>
                  <p className="mb-1 text-2xs font-medium tracking-wide text-subtle-foreground uppercase">Judge rationale</p>
                  <p className="rounded-md bg-surface-2/60 px-3 py-2 text-sm" data-testid="judge-rationale">
                    {rationale}
                  </p>
                </div>
              ) : null}
              {evidence.length ? (
                <div>
                  <p className="mb-1 text-2xs font-medium tracking-wide text-subtle-foreground uppercase">Evidence cited by the judge</p>
                  <ul className="space-y-1">
                    {evidence.map((ev, i) => (
                      <li key={i} className="flex gap-2 rounded-md border-l-2 border-accent bg-surface-2/40 px-2.5 py-1.5 font-mono text-xs">
                        <Quote className="mt-0.5 size-3 shrink-0 text-muted-foreground" aria-hidden />
                        {ev}
                      </li>
                    ))}
                  </ul>
                </div>
              ) : null}
            </div>
          ) : null}
          {hasRest ? (
            <div>
              <p className="mb-1 text-2xs font-medium tracking-wide text-subtle-foreground uppercase">Details</p>
              <JsonViewer value={rest} expandDepth={1} label={`Details of ${m.metric}`} />
            </div>
          ) : m.status === "OK" && m.kind !== "model_based" ? (
            <p className="text-xs text-muted-foreground">The scorer recorded no further details.</p>
          ) : null}
        </div>
      ) : null}
    </li>
  );
}

export function SampleDetailPage({ runId, sampleId }: { runId: string; sampleId: string }) {
  const run = useRun(runId);
  const q = useRunSample(runId, sampleId);
  const s = q.data;
  const runName = run.data?.name ?? "Run";
  const crumbs = [{ label: "Evaluation Runs", href: "/runs" }, { label: runName, href: `/runs/${runId}` }, { label: s ? `${s.sample?.id ?? "sample"} · ${s.model}` : "Sample" }];

  if (!s) {
    return (
      <>
        <PageHeader title="Sample result" breadcrumbs={crumbs} />
        {q.isError ? <ErrorState error={q.error} onRetry={() => void q.refetch()} /> : <LoadingState variant="detail" />}
      </>
    );
  }
  const mock = run.data?.run_models.find((m) => m.label === s.model)?.model_snapshot?.provider === "mock";
  const sample = s.sample;
  return (
    <>
      <PageHeader
        title={
          <>
            Sample <span className="font-mono">{sample?.id ?? "(deleted sample)"}</span>
          </>
        }
        breadcrumbs={crumbs}
        badges={
          <>
            <Badge variant="outline" className="font-mono">
              {s.model}
            </Badge>
            {mock ? <MockBadge /> : null}
            {run.data?.dataset?.is_synthetic ? <SyntheticBadge /> : null}
            <StatusBadge status={s.status} />
            {s.status === "COMPLETED" ? <PassBadge passed={s.passed} /> : null}
          </>
        }
        actions={
          s.other_models.length ? (
            <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="Same sample for other models">
              <span className="text-xs text-muted-foreground">Same sample, other models:</span>
              {s.other_models.map((o) => (
                <Button key={o.id} asChild variant="secondary" size="sm" data-testid="other-model-link">
                  <Link href={`/runs/${runId}/samples/${o.id}`}>
                    <span className="font-mono">{o.model}</span>
                    {o.status === "COMPLETED" ? <PassBadge passed={o.passed} /> : <StatusBadge status={o.status} />}
                  </Link>
                </Button>
              ))}
            </div>
          ) : null
        }
      />

      <div className="space-y-5">
        {s.error || s.status !== "COMPLETED" ? (
          <Alert tone="danger" title={`This cell ${s.status === "COMPLETED" ? "completed with an error note" : `did not complete (${s.status.toLowerCase()})`}${s.failure_category ? ` · ${s.failure_category}` : ""}`}>
            <span className="font-mono text-xs break-words">{s.error ?? "No error message was recorded."}</span>
            <span className="mt-1 block">It has no metric values and is excluded from all means.</span>
          </Alert>
        ) : null}

        <Card>
          <CardContent className="pt-4">
            <KeyValue
              columns={4}
              items={[
                { label: "Latency", value: <MetricValue value={s.latency_ms} format="ms" reason="No latency recorded." /> },
                { label: "Time to first token", value: <MetricValue value={s.ttft_ms} format="ms" reason="Only measured when streaming is enabled for the model." /> },
                {
                  label: "Tokens in → out",
                  value:
                    s.usage.input_tokens === null && s.usage.output_tokens === null ? (
                      <MetricValue value={null} reason="No usage was recorded for this cell." />
                    ) : (
                      <span className="inline-flex flex-wrap items-center gap-1.5 font-mono tabular">
                        {s.usage.estimated ? "≈" : ""}
                        {formatNumber(s.usage.input_tokens)} → {formatNumber(s.usage.output_tokens)}
                        {s.usage.estimated ? <EstimatedBadge /> : null}
                      </span>
                    ),
                },
                { label: "Cost", value: <MetricValue value={s.cost_usd} format="usd" estimated={s.usage.estimated} reason={s.cost_usd === null ? "No pricing configured or no usage recorded." : "Computed from estimated token counts."} /> },
                { label: "Attempts", value: <span className="font-mono tabular">{s.attempts}{s.attempts > 1 ? ` (${s.attempts - 1} ${s.attempts === 2 ? "retry" : "retries"})` : ""}</span> },
                { label: "Finish reason", value: <span className="font-mono">{s.finish_reason ?? "n/a"}</span> },
                { label: "Request id", value: <Mono value={s.request_id} truncate={22} /> },
                { label: "Cell id", value: <Mono value={s.id} truncate={12} /> },
              ]}
            />
          </CardContent>
        </Card>

        <div className="grid gap-4 xl:grid-cols-2">
          <Card>
            <CardHeader>
              <div>
                <CardTitle>Dataset sample</CardTitle>
                <CardDescription>
                  {sample ? (
                    <span className="flex flex-wrap items-center gap-1.5">
                      {sample.category ? <Badge variant="neutral">{sample.category}</Badge> : null}
                      {sample.difficulty ? <Badge variant="neutral">{sample.difficulty}</Badge> : null}
                      {sample.split ? <Badge variant="outline">split: {sample.split}</Badge> : null}
                      {sample.tags.map((t) => (
                        <Badge key={t} variant="outline">
                          {t}
                        </Badge>
                      ))}
                    </span>
                  ) : (
                    "The dataset sample is no longer available."
                  )}
                </CardDescription>
              </div>
            </CardHeader>
            {sample ? (
              <CardContent className="space-y-3">
                <div>
                  <p className="mb-1 text-xs font-medium">Input</p>
                  <TextBlock>{sample.input}</TextBlock>
                </div>
                <div>
                  <p className="mb-1 text-xs font-medium">Expected output</p>
                  <TextBlock empty="no expected output">{sample.expected_output}</TextBlock>
                </div>
                {sample.context_documents.length ? (
                  <div>
                    <p className="mb-1 text-xs font-medium">Context documents ({sample.context_documents.length})</p>
                    <div className="space-y-2">
                      {sample.context_documents.map((d, i) => (
                        <TextBlock key={i}>{d}</TextBlock>
                      ))}
                    </div>
                  </div>
                ) : null}
                {Object.keys(sample.metadata ?? {}).length ? (
                  <div>
                    <p className="mb-1 text-xs font-medium">Metadata</p>
                    <JsonViewer value={sample.metadata} expandDepth={1} label="Sample metadata" />
                  </div>
                ) : null}
              </CardContent>
            ) : null}
          </Card>

          <Card>
            <CardHeader>
              <div>
                <CardTitle>Prompt and output</CardTitle>
                <CardDescription>The exact rendered prompt sent to <span className="font-mono">{s.model}</span> and what came back.</CardDescription>
              </div>
              {mock ? <MockBadge /> : null}
            </CardHeader>
            <CardContent className="space-y-3">
              <div>
                <p className="mb-1 text-xs font-medium">Rendered prompt</p>
                <div data-testid="rendered-prompt"><TextBlock empty="no prompt recorded">{s.prompt}</TextBlock></div>
              </div>
              <div>
                <p className="mb-1 text-xs font-medium">Output{mock ? " (synthetic mock output)" : ""}</p>
                <TextBlock empty={s.status === "COMPLETED" ? "empty output" : "no output — the call failed"}>{s.output_text}</TextBlock>
              </div>
              {s.structured_output !== null && s.structured_output !== undefined ? (
                <div>
                  <p className="mb-1 text-xs font-medium">Structured output</p>
                  <JsonViewer value={s.structured_output} expandDepth={2} label="Structured output" />
                </div>
              ) : null}
              {s.tool_calls?.length ? (
                <div>
                  <p className="mb-1 text-xs font-medium">Tool calls ({s.tool_calls.length})</p>
                  <JsonViewer value={s.tool_calls} expandDepth={2} label="Tool calls" />
                </div>
              ) : null}
            </CardContent>
          </Card>
        </div>

        <Card>
          <CardHeader>
            <div>
              <CardTitle>Metric results</CardTitle>
              <CardDescription>One result per scorer with its status. Only “OK” results carry a value.</CardDescription>
            </div>
          </CardHeader>
          <CardContent>
            {s.metrics.length === 0 ? (
              <p className="text-sm text-muted-foreground">No metric was computed{s.status !== "COMPLETED" ? " because the model call did not complete" : ""}.</p>
            ) : (
              <ul className="space-y-2">
                {s.metrics.map((m) => (
                  <MetricRow key={m.metric} m={m} />
                ))}
              </ul>
            )}
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <div>
              <CardTitle>Execution trace</CardTitle>
              <CardDescription>Every recorded step for this cell, in order: prompt rendering, model calls (including retries) and scorers.</CardDescription>
            </div>
          </CardHeader>
          <CardContent>
            <TraceViewer events={s.trace} />
          </CardContent>
        </Card>
      </div>
    </>
  );
}
