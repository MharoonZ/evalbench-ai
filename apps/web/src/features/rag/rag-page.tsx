"use client";

import { Database, Plus, Search, Upload } from "lucide-react";
import Link from "next/link";
import * as React from "react";

import { DataTable, type Column } from "@/components/shared/data-table";
import { MetricValue } from "@/components/shared/metric-value";
import { KeyValue, TextBlock, TimeAgo } from "@/components/shared/misc";
import { PageHeader } from "@/components/shared/page-header";
import { EstimatedBadge, MockBadge, SyntheticBadge } from "@/components/shared/provenance";
import { EmptyState, ErrorState, LoadingState, QueryBoundary } from "@/components/shared/states";
import { StatusBadge } from "@/components/shared/status-badge";
import { Alert } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Dialog, DialogBody, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Field } from "@/components/ui/form";
import { Input, Select } from "@/components/ui/input";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { api } from "@/lib/api/client";
import { useApiMutation, useModels } from "@/lib/api/hooks";
import { ragMetricLabel, useRagCollections, useRagExperiments, useRagOptions, type RagJob, type RagQueryResult } from "@/lib/api/labs/rag";
import { formatMs, formatNumber } from "@/lib/format";
import { ProjectScope } from "@/lib/project";

import { CheckRow, modelOptionLabel, MutationError, Section, useQueryParam } from "../labs/common";
import { DEFAULT_PIPELINE, pipelineBody, pipelineErrors, PipelineFields, type PipelineState } from "./pipeline-fields";
import { CitationList, RetrievalList } from "./retrieval-view";

const PAGE = 25;

function ExperimentsTable({ projectId }: { projectId: string }) {
  const [offset, setOffset] = React.useState(0);
  const q = useRagExperiments(projectId, { limit: PAGE, offset });
  const columns: Column<RagJob>[] = [
    {
      id: "name",
      header: "Experiment",
      cell: (e) => (
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-2">
            <Link href={`/rag/experiments/${e.id}`} className="font-medium hover:text-accent-text hover:underline">
              {e.name}
            </Link>
            {e.is_mock ? <MockBadge what="run" /> : null}
          </div>
          <span className="text-xs text-muted-foreground">
            <span className="font-mono">{e.collection}</span>
            {e.group_id ? (
              <>
                {" · "}
                <Link href={`/rag/sweeps/${e.group_id}`} className="text-accent-text hover:underline">
                  sweep comparison
                </Link>
              </>
            ) : null}
          </span>
        </div>
      ),
    },
    { id: "status", header: "Status", cell: (e) => <StatusBadge status={e.status} /> },
    { id: "cfg", header: "Retrieval", cell: (e) => <span className="font-mono text-xs whitespace-nowrap">{e.config.retrieval ? `${e.config.retrieval.strategy} · k=${e.config.retrieval.top_k}${e.config.retrieval.reranker !== "none" ? ` · ${e.config.retrieval.reranker}` : ""}` : "n/a"}</span> },
    { id: "q", header: "Questions", align: "right", cell: (e) => <span className="font-mono text-xs tabular">{e.n_questions ?? "n/a"}</span> },
    ...(["recall_at_k", "mrr"] as const).map(
      (m): Column<RagJob> => ({ id: m, header: ragMetricLabel(m), align: "right", cell: (e) => <MetricValue align="right" value={e.summary.retrieval?.[m]?.mean} reason={e.error ? "The experiment failed; see its page for the error." : "Not measured (no labelled answerable questions or the experiment has not finished)."} /> }),
    ),
    { id: "acc", header: "Answers correct", align: "right", cell: (e) => <MetricValue align="right" value={e.summary.accuracy} format="percent" reason={e.config.generator ? "No result yet." : "Retrieval-only experiment: no generator, so no answers."} /> },
    { id: "created", header: "Created", align: "right", cell: (e) => <TimeAgo value={e.created_at} className="text-xs text-muted-foreground" /> },
  ];
  return (
    <DataTable
      caption="RAG experiments"
      columns={columns}
      rows={q.data?.items}
      rowKey={(e) => e.id}
      isLoading={q.isPending}
      isFetching={q.isPlaceholderData}
      error={q.error}
      onRetry={() => void q.refetch()}
      pagination={q.data ? { total: q.data.total, limit: PAGE, offset, onChange: setOffset, noun: "experiments" } : undefined}
      empty={
        <EmptyState
          title="No RAG experiments yet"
          description="An experiment runs a question set through chunking → retrieval → context assembly → generation and scores every stage."
          action={
            <Button asChild size="sm">
              <Link href="/rag/new">
                <Plus /> New experiment
              </Link>
            </Button>
          }
        />
      }
    />
  );
}

function UploadDialog({ projectId, collections, onClose }: { projectId: string; collections: string[]; onClose: () => void }) {
  const options = useRagOptions();
  const [files, setFiles] = React.useState<File[]>([]);
  const [collection, setCollection] = React.useState(collections[0] ?? "");
  const [synthetic, setSynthetic] = React.useState(false);
  const [replace, setReplace] = React.useState(false);
  const upload = useApiMutation(
    () => {
      const fd = new FormData();
      fd.append("project_id", projectId);
      fd.append("collection", collection.trim());
      fd.append("is_synthetic", String(synthetic));
      fd.append("replace", String(replace));
      files.forEach((f) => fd.append("files", f));
      return api<{ documents?: unknown[] }>("/rag/documents", { method: "POST", body: fd });
    },
    { invalidate: [["rag"]], toastError: false, successMessage: (r) => `${r.documents?.length ?? files.length} document(s) stored`, onSuccess: onClose },
  );
  const missing = files.length === 0 ? "Choose at least one file." : !collection.trim() ? "Name the collection." : null;
  return (
    <Dialog open onOpenChange={(o) => (!o ? onClose() : undefined)}>
      <DialogContent>
        <DialogHeader>
          <DialogTitle>Upload documents</DialogTitle>
          <DialogDescription>Text, Markdown, HTML or PDF{options.data ? `, up to ${(options.data.max_document_bytes / 1024 / 1024).toFixed(0)} MB each` : ""}. The document key is derived from the file name.</DialogDescription>
        </DialogHeader>
        <DialogBody className="space-y-4">
          <Field label="Files" required>
            <Input type="file" multiple accept=".txt,.md,.markdown,.html,.htm,.pdf,.json,.csv" onChange={(e) => setFiles(Array.from(e.target.files ?? []))} />
          </Field>
          <Field label="Collection" required hint="An existing collection is extended; a new name creates one.">
            <Input value={collection} onChange={(e) => setCollection(e.target.value)} list="rag-collections" className="font-mono" autoComplete="off" />
          </Field>
          <datalist id="rag-collections">
            {collections.map((c) => (
              <option key={c} value={c} />
            ))}
          </datalist>
          <CheckRow id="rag-synth" checked={synthetic} onChange={setSynthetic} label="These documents are synthetic" description="They are badged as synthetic everywhere they appear." />
          <CheckRow id="rag-replace" checked={replace} onChange={setReplace} label="Replace documents with the same key" description="Otherwise an existing key with different content is rejected." />
          <MutationError error={upload.error} />
        </DialogBody>
        <DialogFooter>
          {missing ? <span className="mr-auto text-xs text-muted-foreground">{missing}</span> : null}
          <Button variant="secondary" onClick={onClose}>
            Cancel
          </Button>
          <Button disabled={!!missing || upload.isPending} onClick={() => upload.mutate()}>
            <Upload /> {upload.isPending ? "Uploading…" : "Upload"}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}

function Collections({ projectId }: { projectId: string }) {
  const [watch, setWatch] = React.useState(false);
  const q = useRagCollections(projectId, watch);
  const options = useRagOptions();
  const [uploading, setUploading] = React.useState(false);
  const demo = useApiMutation(() => api<{ collection: string; n_documents: number; n_created: number; notice: string }>("/rag/demo", { method: "POST", body: { project_id: projectId, collection: options.data?.demo_collection ?? "kestrel-ridge-demo", build_index: true } }), {
    invalidate: [["rag"]],
    onSuccess: () => setWatch(true),
    successMessage: (r) => `Demo corpus loaded: ${r.n_documents} documents (${r.n_created} new). ${r.notice}`,
  });
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <p className="text-sm text-muted-foreground">A collection is a set of documents; each index is one chunking + embedding configuration of it.</p>
        <div className="flex gap-2">
          <Button variant="secondary" disabled={demo.isPending} onClick={() => demo.mutate()}>
            <Database /> {demo.isPending ? "Loading…" : "Load demo corpus"}
          </Button>
          <Button variant="secondary" onClick={() => setUploading(true)}>
            <Upload /> Upload documents
          </Button>
        </div>
      </div>
      <QueryBoundary query={q} isEmpty={(d) => d.items.length === 0} empty={<EmptyState title="No document collections yet" description="Upload documents or load the bundled synthetic demo corpus (a fictional seed-vault consortium with 25 labelled questions)." />}>
        {(data) => (
          <div className="grid gap-4 xl:grid-cols-2">
            {data.items.map((c) => (
              <Section
                key={c.collection}
                title={c.collection}
                badges={c.is_synthetic ? <SyntheticBadge what="dataset" /> : c.n_synthetic_documents ? <Badge variant="warning">{c.n_synthetic_documents} synthetic documents</Badge> : null}
                description={`${c.n_documents} documents · ${formatNumber(c.n_chars)} characters`}
                actions={
                  <Button asChild size="sm" variant="secondary">
                    <Link href={`/rag/collections/${encodeURIComponent(c.collection)}`}>Browse documents and chunks</Link>
                  </Button>
                }
              >
                {c.indexes.length ? (
                  <ul className="space-y-1.5">
                    {c.indexes.map((i) => (
                      <li key={i.index_config_hash} className="flex flex-wrap items-center gap-x-3 gap-y-1 rounded-md border border-border px-2.5 py-1.5 text-xs">
                        <span className="font-mono font-medium">{i.index_config_hash}</span>
                        <span className="font-mono text-muted-foreground">
                          {i.chunking ? `${i.chunking.strategy} ${i.chunking.chunk_size}/${i.chunking.chunk_overlap}` : "building…"} · {i.embedding_model}
                        </span>
                        <span className="font-mono tabular">{i.n_chunks} chunks</span>
                        {i.complete ? <Badge variant="success">complete</Badge> : <Badge variant="warning">{i.n_documents_indexed}/{c.n_documents} documents indexed</Badge>}
                      </li>
                    ))}
                  </ul>
                ) : (
                  <p className="text-xs text-muted-foreground">No index yet. Build one from the collection page, or start an experiment (it builds what it needs).</p>
                )}
              </Section>
            ))}
          </div>
        )}
      </QueryBoundary>
      {uploading ? <UploadDialog projectId={projectId} collections={q.data?.items.map((c) => c.collection) ?? []} onClose={() => setUploading(false)} /> : null}
    </div>
  );
}

function Playground({ projectId }: { projectId: string }) {
  const options = useRagOptions();
  const collections = useRagCollections(projectId);
  const models = useModels(projectId);
  const [collection, setCollection] = React.useState("");
  const [question, setQuestion] = React.useState("");
  const [expected, setExpected] = React.useState("");
  const [generator, setGenerator] = React.useState("");
  const [pipe, setPipe] = React.useState<PipelineState>(DEFAULT_PIPELINE);
  const active = collection || collections.data?.items[0]?.collection || "";
  const ask = useApiMutation(() => api<RagQueryResult>("/rag/query", { method: "POST", body: { project_id: projectId, collection: active, question: question.trim(), expected_answer: expected.trim() || null, generator_model_config_id: generator || null, ...pipelineBody(pipe) } }), { toastError: false });
  if (options.error) return <ErrorState error={options.error} onRetry={() => void options.refetch()} />;
  if (!options.data || !collections.data) return collections.error ? <ErrorState error={collections.error} onRetry={() => void collections.refetch()} /> : <LoadingState variant="form" />;
  if (collections.data.items.length === 0) return <EmptyState title="No collection to query" description="Load the demo corpus or upload documents on the Collections tab first." />;
  const invalid = Object.keys(pipelineErrors(pipe, { retrieval: true })).length > 0 || !question.trim();
  const r = ask.data;
  return (
    <div className="space-y-4">
      <Section title="Ad-hoc query" description="Runs one question through the pipeline without storing anything. Without a generator only retrieval is executed.">
        <form
          className="space-y-4"
          onSubmit={(e) => {
            e.preventDefault();
            if (!invalid) ask.mutate();
          }}
        >
          <div className="grid gap-4 md:grid-cols-[16rem_minmax(0,1fr)]">
            <Field label="Collection">
              <Select value={active} onChange={(e) => setCollection(e.target.value)}>
                {collections.data.items.map((c) => (
                  <option key={c.collection}>{c.collection}</option>
                ))}
              </Select>
            </Field>
            <Field label="Question" required>
              <Input value={question} onChange={(e) => setQuestion(e.target.value)} autoComplete="off" placeholder="Ask something the documents can answer" />
            </Field>
          </div>
          <div className="grid gap-4 md:grid-cols-2">
            <Field label="Generator model" hint="Optional. Mock models produce scripted, synthetic answers.">
              <Select value={generator} onChange={(e) => setGenerator(e.target.value)}>
                <option value="">None — retrieval only</option>
                {(models.data?.items ?? []).filter((m) => !m.archived).map((m) => (
                  <option key={m.id} value={m.id}>
                    {modelOptionLabel(m)}
                  </option>
                ))}
              </Select>
            </Field>
            <Field label="Expected answer" hint="Optional; enables answer correctness for this query.">
              <Input value={expected} onChange={(e) => setExpected(e.target.value)} autoComplete="off" />
            </Field>
          </div>
          <PipelineFields options={options.data} value={pipe} onChange={setPipe} idPrefix="pg" />
          <MutationError error={ask.error} />
          <div className="flex justify-end">
            <Button type="submit" disabled={invalid || ask.isPending}>
              <Search /> {ask.isPending ? "Running…" : "Run query"}
            </Button>
          </div>
        </form>
      </Section>
      {r ? (
        <div className="space-y-4" data-testid="playground-result">
          {r.error ? <Alert tone="danger" title="The pipeline reported an error">{r.error}</Alert> : null}
          <Section title="Answer" badges={<>{r.is_mock ? <MockBadge what="model" /> : null}{r.tokens_estimated ? <EstimatedBadge /> : null}</>}>
            {r.answer === null ? <p className="text-sm text-muted-foreground">n/a — no generator model was selected, so only retrieval ran.</p> : <TextBlock mono={false}>{r.answer}</TextBlock>}
            {r.answer !== null ? <CitationList citations={r.citations} /> : null}
            <KeyValue
              columns={4}
              items={[
                { label: "Latency", value: formatMs(r.latency_ms) },
                { label: "Tokens in → out", value: <span className="font-mono">{r.input_tokens ?? "n/a"} → {r.output_tokens ?? "n/a"}{r.tokens_estimated ? " (estimated)" : ""}</span> },
                { label: "Context", value: r.context ? <span className="font-mono">{r.context.chunk_ids.length} chunks · {formatNumber(r.context.chars)} chars · ≈{r.context.tokens_estimated ?? "n/a"} tokens (estimated)</span> : "n/a" },
                { label: "Correct", value: r.correct === null ? "n/a — no expected answer" : r.correct ? "yes" : "no" },
              ]}
            />
            {r.diagnosis ? <p className="text-sm text-muted-foreground">{r.diagnosis}</p> : null}
          </Section>
          <Section title="Retrieved chunks" description="Relevance is “unlabelled” for ad-hoc questions: there is no ground truth to compare against.">
            <RetrievalList items={r.retrieved} citations={r.citations} />
          </Section>
        </div>
      ) : null}
    </div>
  );
}

export function RagPage() {
  const [tab, setTab] = useQueryParam("tab", "experiments");
  return (
    <>
      <PageHeader
        title="RAG Laboratory"
        description="Evaluate retrieval-augmented generation stage by stage: retrieval quality against labelled evidence, context assembly, answer quality and citations — with a failure-stage diagnosis for every question."
        actions={
          <Button asChild>
            <Link href="/rag/new">
              <Plus /> New experiment
            </Link>
          </Button>
        }
      />
      <Tabs value={tab} onValueChange={setTab}>
        <TabsList>
          <TabsTrigger value="experiments">Experiments</TabsTrigger>
          <TabsTrigger value="collections">Collections</TabsTrigger>
          <TabsTrigger value="playground">Query playground</TabsTrigger>
        </TabsList>
        <TabsContent value="experiments">
          <ProjectScope>{(projectId) => <ExperimentsTable projectId={projectId} />}</ProjectScope>
        </TabsContent>
        <TabsContent value="collections">
          <ProjectScope>{(projectId) => <Collections projectId={projectId} />}</ProjectScope>
        </TabsContent>
        <TabsContent value="playground">
          <ProjectScope>{(projectId) => <Playground projectId={projectId} />}</ProjectScope>
        </TabsContent>
      </Tabs>
    </>
  );
}
