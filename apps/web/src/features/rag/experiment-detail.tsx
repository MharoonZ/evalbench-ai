"use client";

import { RotateCw, Trash2 } from "lucide-react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import * as React from "react";

import { SegmentedBar } from "@/components/charts";
import { useConfirm } from "@/components/shared/confirm-dialog";
import { DataTable, FilterField } from "@/components/shared/data-table";
import { JsonViewer } from "@/components/shared/json-viewer";
import { MetricValue } from "@/components/shared/metric-value";
import { KeyValue, StatTile, TextBlock } from "@/components/shared/misc";
import { PageHeader } from "@/components/shared/page-header";
import { EstimatedBadge, MetricKindBadge, MockBadge } from "@/components/shared/provenance";
import { EmptyState, ErrorState, LoadingState } from "@/components/shared/states";
import { PassBadge, StatusBadge } from "@/components/shared/status-badge";
import { Alert } from "@/components/ui/alert";
import { Badge, type BadgeVariant } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Dialog, DialogBody, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Input, Select } from "@/components/ui/input";
import { api } from "@/lib/api/client";
import { isActiveStatus, useApiMutation } from "@/lib/api/hooks";
import { ragMetricLabel, useRagExperiment, useRagResult, useRagResults, type RagAggregate, type RagJob, type RagResult } from "@/lib/api/labs/rag";
import { formatMs, formatNumber, formatScore } from "@/lib/format";
import { useDebouncedValue } from "@/lib/use-debounced";

import { JobBanner, ManifestSection, MiniTable, Section, useQueryParam } from "../labs/common";
import { CitationList, RetrievalList } from "./retrieval-view";

const PAGE = 25;
const STAGE: Record<string, { label: string; variant: BadgeVariant; color: string }> = {
  none: { label: "no failure", variant: "success", color: "var(--success-solid)" },
  retrieval: { label: "retrieval failure", variant: "danger", color: "var(--series-2)" },
  context: { label: "context failure", variant: "warning", color: "var(--series-4)" },
  generation: { label: "generation failure", variant: "danger", color: "var(--series-7)" },
  unclassified: { label: "unclassified", variant: "neutral", color: "var(--border-strong)" },
  error: { label: "error (not scored)", variant: "danger", color: "var(--danger-solid)" },
};

export function StageBadge({ stage }: { stage: string | null | undefined }) {
  if (!stage) return <span className="text-xs text-subtle-foreground">n/a</span>;
  const s = STAGE[stage] ?? { label: stage, variant: "outline" as const };
  return (
    <Badge variant={s.variant} data-stage={stage}>
      {s.label}
    </Badge>
  );
}

export function AggregateTable({ title, description, metrics, k, testId }: { title: string; description: string; metrics: Record<string, RagAggregate>; k?: number; testId?: string }) {
  const rows = Object.values(metrics);
  return (
    <Section title={title} description={description} testId={testId}>
      <MiniTable
        caption={title}
        empty="No metric of this group was computed for this experiment."
        head={["Metric", "Mean", "95% CI", "n (not measured)", "Kind"]}
        align={["left", "right", "right", "right", "left"]}
        rows={rows.map((m) => [
          <span key="m" className="font-medium">
            {ragMetricLabel(m.metric).replace("@K", k ? `@${k}` : "@K")}
            {m.higher_is_better ? null : <span className="ml-1 text-2xs font-normal text-subtle-foreground">lower is better</span>}
          </span>,
          <MetricValue key="v" align="right" value={m.mean} estimated={m.kind === "model_based"} reason={m.kind === "model_based" && m.mean !== null ? "Model-based estimate from the judge model." : `Not measurable on any question (${m.n_not_measured} not measured).`} />,
          <span key="c" className="font-mono whitespace-nowrap text-muted-foreground tabular">{m.mean === null ? "n/a" : `[${formatScore(m.ci_low)}, ${formatScore(m.ci_high)}]`}</span>,
          <span key="n" className="font-mono whitespace-nowrap tabular">
            {m.n}
            {m.n_not_measured ? <span className="text-warning"> (+{m.n_not_measured})</span> : null}
          </span>,
          m.kind === "model_based" ? <MetricKindBadge key="k" kind={m.kind} /> : <span key="k" className="text-muted-foreground">deterministic</span>,
        ])}
      />
    </Section>
  );
}

function QuestionDialog({ experimentId, questionKey, onClose }: { experimentId: string; questionKey: string; onClose: () => void }) {
  const q = useRagResult(experimentId, questionKey);
  const r = q.data;
  return (
    <Dialog open={!!questionKey} onOpenChange={(o) => (!o ? onClose() : undefined)}>
      {questionKey ? (
        <DialogContent size="xl" data-testid="question-detail">
          <DialogHeader>
            <DialogTitle>{r?.question ?? `Question ${questionKey}`}</DialogTitle>
            <DialogDescription>
              <span className="font-mono">{questionKey}</span>
              {r?.category ? ` · ${r.category}` : ""}
              {r ? ` · ${r.answerable ? "answerable from the corpus" : "not answerable (the right behaviour is to abstain)"}` : ""}
            </DialogDescription>
          </DialogHeader>
          <DialogBody className="space-y-5">
            {q.error ? <ErrorState compact error={q.error} onRetry={() => void q.refetch()} /> : !r ? <LoadingState variant="detail" /> : (
              <>
                <div className="flex flex-wrap items-center gap-2">
                  <StageBadge stage={r.failure_stage} />
                  {r.correct === null ? <Badge variant="outline">correctness not scored</Badge> : <PassBadge passed={r.correct} />}
                  {r.abstained ? <Badge variant="info">model abstained</Badge> : null}
                  <span className="text-xs text-muted-foreground">relevance labels at {r.relevance_level ?? "n/a"} level · {formatMs(r.latency_ms)}</span>
                </div>
                {r.error ? <Alert tone="danger" title="This question errored and was not scored"><span className="font-mono text-xs">{r.error}</span></Alert> : null}
                {r.diagnosis ? <Alert tone={r.failure_stage === "none" ? "success" : "warning"} title="Diagnosis"><span data-testid="diagnosis">{r.diagnosis}</span></Alert> : null}
                <div className="grid gap-4 lg:grid-cols-2">
                  <div className="space-y-2">
                    <h3 className="text-xs font-semibold">Answer</h3>
                    <TextBlock mono={false} empty="no answer (retrieval-only experiment or error)">{r.answer}</TextBlock>
                    <CitationList citations={r.citations} />
                  </div>
                  <div className="space-y-2">
                    <h3 className="text-xs font-semibold">Expected answer</h3>
                    <TextBlock mono={false} empty="no expected answer">{r.expected_answer}</TextBlock>
                    <p className="text-xs text-muted-foreground">Relevant documents: {r.relevant_doc_keys.length ? <span className="font-mono text-foreground">{r.relevant_doc_keys.join(", ")}</span> : "none labelled"}</p>
                  </div>
                </div>
                <div className="grid gap-4 lg:grid-cols-2">
                  <div>
                    <h3 className="mb-1 text-xs font-semibold">Retrieval metrics</h3>
                    <KeyValue columns={3} items={Object.entries(r.retrieval_metrics).map(([k, v]) => ({ label: ragMetricLabel(k), value: <MetricValue value={v} reason="Not measurable: the question has no relevance labels (e.g. it is unanswerable)." /> }))} />
                  </div>
                  <div>
                    <h3 className="mb-1 text-xs font-semibold">Generation metrics</h3>
                    <KeyValue
                      columns={3}
                      items={Object.values(r.generation_metrics).map((m) => ({
                        label: (
                          <span className="flex items-center gap-1">
                            {ragMetricLabel(m.metric)} <MetricKindBadge kind={m.kind} compact />
                          </span>
                        ),
                        value: <MetricValue value={m.value} status={m.status} estimated={m.kind === "model_based"} reason={m.error ?? (m.kind === "model_based" ? "Model-based estimate from the judge model." : "Not measured for this question.")} />,
                      }))}
                    />
                  </div>
                </div>
                <div>
                  <h3 className="mb-2 flex flex-wrap items-center gap-2 text-xs font-semibold">
                    Retrieved chunks, in rank order
                    {r.context ? (
                      <span className="flex items-center gap-1.5 font-normal text-muted-foreground">
                        context: {r.context.chunk_ids.length} chunks, {formatNumber(r.context.chars)} chars, ≈{r.context.tokens_estimated ?? "n/a"} tokens <EstimatedBadge reason="Context tokens are estimated from the character count, not counted by a tokenizer." />
                        {r.context.dropped_chunk_ids.length ? <span className="text-warning">{r.context.dropped_chunk_ids.length} dropped by the budget</span> : null}
                      </span>
                    ) : null}
                  </h3>
                  <RetrievalList items={r.retrievals} citations={r.citations} />
                </div>
                <details>
                  <summary className="cursor-pointer text-xs font-medium text-muted-foreground">Metric details (JSON)</summary>
                  <JsonViewer className="mt-2" value={r.generation_metrics} expandDepth={1} label="Generation metric details" />
                </details>
              </>
            )}
          </DialogBody>
        </DialogContent>
      ) : null}
    </Dialog>
  );
}

function Questions({ ex, stages }: { ex: RagJob; stages: string[] }) {
  const [stage, setStage] = React.useState("");
  const [hasError, setHasError] = React.useState("");
  const [search, setSearch] = React.useState("");
  const [offset, setOffset] = React.useState(0);
  const [open, setOpen] = useQueryParam("question");
  const q = useRagResults(ex.id, { failure_stage: stage || undefined, has_error: hasError || undefined, q: useDebouncedValue(search, 300) || undefined, limit: PAGE, offset }, isActiveStatus(ex.status));
  const reset = (fn: () => void) => {
    fn();
    setOffset(0);
  };
  return (
    <section aria-labelledby="questions-h" className="space-y-2" data-testid="rag-questions">
      <h2 id="questions-h" className="text-sm font-semibold">
        Per-question results <span className="font-normal text-muted-foreground">— open a row for the retrieval visualisation</span>
      </h2>
      <DataTable
        caption="Per-question results"
        columns={[
          { id: "key", header: "Id", cell: (r: RagResult) => <span className="font-mono text-xs">{r.question_key}</span> },
          { id: "q", header: "Question", cell: (r) => (<div className="max-w-md"><p className="line-clamp-2">{r.question}</p>{r.answerable ? null : <Badge variant="outline">unanswerable</Badge>}</div>) },
          { id: "stage", header: "Failure stage", cell: (r) => <StageBadge stage={r.failure_stage} /> },
          { id: "ok", header: "Answer", cell: (r) => (r.error ? <StatusBadge status="ERROR" label="Error" /> : r.correct === null ? <span className="text-xs text-subtle-foreground">not scored</span> : <PassBadge passed={r.correct} />) },
          { id: "recall", header: "Recall@K", align: "right", cell: (r) => <MetricValue align="right" value={r.retrieval_metrics.recall_at_k} reason="No relevance labels for this question." /> },
          { id: "mrr", header: "MRR", align: "right", cell: (r) => <MetricValue align="right" value={r.retrieval_metrics.mrr} reason="No relevance labels for this question." /> },
          { id: "faith", header: "Faithfulness", align: "right", cell: (r) => <MetricValue align="right" value={r.generation_metrics.faithfulness?.value} status={r.generation_metrics.faithfulness?.status} reason="Not measured (no answer)." /> },
          { id: "cit", header: "Citations valid", align: "right", cell: (r) => <span className="font-mono text-xs tabular">{r.citations.length ? `${r.citations.filter((c) => c.valid).length}/${r.citations.length}` : "none"}</span> },
          { id: "lat", header: "Latency", align: "right", cell: (r) => <span className="font-mono text-xs tabular">{formatMs(r.latency_ms)}</span> },
        ]}
        rows={q.data?.items}
        rowKey={(r) => r.question_key}
        isLoading={q.isPending}
        isFetching={q.isPlaceholderData}
        error={q.error}
        onRetry={() => void q.refetch()}
        onRowClick={(r) => setOpen(r.question_key)}
        selectedKey={open || null}
        toolbar={
          <>
            <FilterField label="Failure stage">
              <Select value={stage} onChange={(e) => reset(() => setStage(e.target.value))} className="w-48">
                <option value="">All stages</option>
                {stages.map((s) => (
                  <option key={s} value={s}>
                    {STAGE[s]?.label ?? s}
                  </option>
                ))}
              </Select>
            </FilterField>
            <FilterField label="Errors">
              <Select value={hasError} onChange={(e) => reset(() => setHasError(e.target.value))} className="w-40">
                <option value="">All questions</option>
                <option value="true">Errored only</option>
                <option value="false">Without error</option>
              </Select>
            </FilterField>
            <FilterField label="Search question text">
              <Input value={search} onChange={(e) => reset(() => setSearch(e.target.value))} className="w-64" />
            </FilterField>
          </>
        }
        pagination={q.data ? { total: q.data.total, limit: PAGE, offset, onChange: setOffset, noun: "questions" } : undefined}
        empty={<EmptyState compact title={isActiveStatus(ex.status) ? "No question has been processed yet" : "No question matches these filters"} />}
      />
      {open ? <QuestionDialog experimentId={ex.id} questionKey={open} onClose={() => setOpen(null)} /> : null}
    </section>
  );
}

export function RagExperimentPage({ id }: { id: string }) {
  const q = useRagExperiment(id);
  const router = useRouter();
  const confirm = useConfirm();
  const cancel = useApiMutation(() => api<unknown>(`/rag/experiments/${id}/cancel`, { method: "POST" }), { invalidate: [["rag"]], successMessage: "Cancellation requested" });
  const retry = useApiMutation(() => api<unknown>(`/rag/experiments/${id}/retry`, { method: "POST" }), { invalidate: [["rag"]], successMessage: "Experiment queued again" });
  const del = useApiMutation(() => api<void>(`/rag/experiments/${id}`, { method: "DELETE" }), { invalidate: [["rag", "list"], ["overview"]], successMessage: "Experiment deleted", onSuccess: () => router.push("/rag") });
  const crumbs = [{ label: "RAG Laboratory", href: "/rag" }, { label: q.data?.name ?? "Experiment" }];
  if (q.error && !q.data) {
    return (
      <>
        <PageHeader title="RAG experiment" breadcrumbs={crumbs} />
        <ErrorState error={q.error} onRetry={() => void q.refetch()} />
      </>
    );
  }
  if (!q.data) return <LoadingState variant="detail" />;
  const ex = q.data;
  const s = ex.summary;
  const active = isActiveStatus(ex.status);
  const hasSummary = s.n_questions !== undefined;
  const canRetry = ex.status === "FAILED" || ex.status === "CANCELLED";
  const stageKeys = Object.keys(s.failure_stages ?? {});
  const r = ex.config.retrieval;
  return (
    <div className="space-y-5">
      <PageHeader
        className="mb-0"
        title={ex.name}
        breadcrumbs={crumbs}
        badges={ex.is_mock ? <MockBadge what="run" /> : null}
        description={
          <>
            Collection <Link href={`/rag/collections/${encodeURIComponent(ex.collection)}`} className="font-mono text-foreground hover:underline">{ex.collection}</Link>
            {r ? <> · {r.strategy} retrieval, top-{r.top_k}, reranker {r.reranker}</> : null} · generator <span className="font-mono text-foreground">{ex.config.generator?.name ?? "none (retrieval only)"}</span>
            {ex.config.judge ? <> · judge <span className="font-mono text-foreground">{ex.config.judge.name}</span></> : null}
          </>
        }
        actions={
          <>
            {ex.group_id ? (
              <Button asChild variant="secondary">
                <Link href={`/rag/sweeps/${ex.group_id}`}>Sweep comparison</Link>
              </Button>
            ) : null}
            <Button variant="secondary" disabled={!canRetry || retry.isPending} aria-label={canRetry ? "Retry experiment" : "Retry (only failed or cancelled experiments can be retried)"} onClick={() => retry.mutate()}>
              <RotateCw /> Retry
            </Button>
            <Button
              variant="destructive-outline"
              disabled={active || del.isPending}
              aria-label={active ? "Delete (cancel the running experiment first)" : "Delete experiment"}
              onClick={async () => {
                if (await confirm({ title: "Delete this experiment?", description: "Its per-question results are removed. Indexes are kept.", destructive: true, confirmLabel: "Delete" })) del.mutate();
              }}
            >
              <Trash2 /> Delete
            </Button>
          </>
        }
      />
      <JobBanner status={ex.status} error={ex.error} startedAt={ex.started_at} finishedAt={ex.finished_at} onCancel={() => cancel.mutate()} cancelling={cancel.isPending} cancelRequested={ex.cancel_requested} noun="experiment" />
      {s.status_reason ? <Alert tone="warning" title="Status reason">{s.status_reason}</Alert> : null}
      {ex.is_mock && hasSummary ? <Alert tone="warning" title="Mock generator">Answers were produced by the deterministic mock generator (scripted, synthetic behaviour). Generation metrics demonstrate the scoring pipeline, not a language model; retrieval metrics are real measurements on the corpus.</Alert> : null}
      {hasSummary ? (
        <>
          <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <StatTile label="Questions" value={s.n_questions} sub={`${s.n_answerable} answerable · ${(s.n_questions ?? 0) - (s.n_answerable ?? 0)} unanswerable (should abstain)`} />
            <StatTile label="Answers correct" value={<MetricValue value={s.accuracy} format="percent" reason={ex.config.generator ? "No question could be scored." : "Retrieval-only experiment: no generator, so no answers."} />} sub={s.n_correct !== null && s.n_correct !== undefined ? `${s.n_correct} of ${s.n_questions}` : "no answers to score"} />
            <StatTile label="Errors (not scored)" value={<span className={s.n_errors ? "text-danger" : undefined}>{s.n_errors}</span>} sub="errored questions are excluded from every mean" />
            <StatTile label="Mean latency per question" value={formatMs(s.latency_ms_mean)} sub={`${s.n_chunks} chunks from ${s.n_documents} documents · index ${s.index_config_hash}`} />
          </div>
          <Alert tone="neutral" title={`Embedding: ${s.embedding_label}`}>
            {s.embedding_note ? `${s.embedding_note}.` : "No note."} Dense search: {s.dense_search_engine ?? "n/a"}.
          </Alert>
          <div className="grid gap-4 xl:grid-cols-2">
            <AggregateTable testId="retrieval-metrics" title="Retrieval metrics" k={s.k} description={`Against labelled evidence, K = ${s.k}. ${Math.round((s.confidence ?? 0.95) * 100)}% bootstrap CIs over questions; unanswerable questions have no labels and are not measured.`} metrics={s.retrieval ?? {}} />
            <AggregateTable testId="generation-metrics" title="Generation metrics" description="Deterministic metrics are lexical heuristics; judge metrics are model-based estimates with their own error." metrics={s.generation ?? {}} />
          </div>
          <Section title="Failure-stage breakdown" testId="failure-stages" description="Where each question first went wrong: evidence not retrieved (retrieval), retrieved but cut from the context (context), or in the context yet answered wrongly (generation).">
            <SegmentedBar ariaLabel="Failure stages" segments={stageKeys.map((k) => ({ key: k, label: STAGE[k]?.label ?? k, value: s.failure_stages?.[k] ?? 0, color: STAGE[k]?.color ?? "var(--chart-axis)" }))} />
          </Section>
        </>
      ) : (
        <EmptyState compact title={active ? "The experiment is running" : "This experiment produced no summary"} description={active ? "Aggregates appear when it finishes; processed questions are listed below." : "See the error above. A failed experiment can be retried."} />
      )}
      <Questions ex={ex} stages={stageKeys.length ? stageKeys : ["none", "retrieval", "context", "generation"]} />
      <Section title="Configuration">
        <JsonViewer value={ex.config} expandDepth={1} label="Experiment configuration" />
      </Section>
      <ManifestSection manifest={ex.manifest} />
    </div>
  );
}
