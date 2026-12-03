"use client";

import { Hammer, Trash2 } from "lucide-react";
import * as React from "react";

import { useConfirm } from "@/components/shared/confirm-dialog";
import { DataTable, FilterField } from "@/components/shared/data-table";
import { JsonViewer } from "@/components/shared/json-viewer";
import { KeyValue, Mono, TextBlock, TimeAgo } from "@/components/shared/misc";
import { PageHeader } from "@/components/shared/page-header";
import { SyntheticBadge } from "@/components/shared/provenance";
import { EmptyState, ErrorState, LoadingState } from "@/components/shared/states";
import { StatusBadge } from "@/components/shared/status-badge";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Dialog, DialogBody, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Input, Select } from "@/components/ui/input";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { api } from "@/lib/api/client";
import { useApiMutation } from "@/lib/api/hooks";
import { useRagChunks, useRagCollections, useRagDocument, useRagDocuments, useRagIndexJobs, useRagOptions, type RagChunk, type RagDocument, type RagJob } from "@/lib/api/labs/rag";
import { formatNumber } from "@/lib/format";
import { ProjectScope } from "@/lib/project";
import { useDebouncedValue } from "@/lib/use-debounced";

import { MiniTable, MutationError, Section, useQueryParam } from "../labs/common";
import { DEFAULT_PIPELINE, pipelineBody, pipelineErrors, PipelineFields, type PipelineState } from "./pipeline-fields";

const PAGE = 20;

function DocumentDialog({ id, onClose }: { id: string | null; onClose: () => void }) {
  const q = useRagDocument(id);
  return (
    <Dialog open={id !== null} onOpenChange={(o) => (!o ? onClose() : undefined)}>
      {id ? (
        <DialogContent size="lg">
          <DialogHeader>
            <DialogTitle>{q.data?.title ?? q.data?.doc_key ?? "Document"}</DialogTitle>
            <DialogDescription>
              <span className="font-mono">{q.data?.doc_key ?? ""}</span>
            </DialogDescription>
          </DialogHeader>
          <DialogBody className="space-y-4">
            {q.error ? <ErrorState compact error={q.error} onRetry={() => void q.refetch()} /> : !q.data ? <LoadingState variant="detail" /> : (
              <>
                <KeyValue columns={3} items={[{ label: "Source type", value: q.data.source_type }, { label: "Characters", value: formatNumber(q.data.n_chars) }, { label: "Content SHA-256", value: <Mono value={q.data.content_sha256} /> }]} />
                <JsonViewer value={q.data.metadata} expandDepth={1} label="Document metadata" />
                <TextBlock mono={false}>{q.data.text ?? q.data.preview}</TextBlock>
                {q.data.text ? null : <p className="text-xs text-muted-foreground">Only the preview is returned by the API for this document.</p>}
              </>
            )}
          </DialogBody>
        </DialogContent>
      ) : null}
    </Dialog>
  );
}

function Documents({ projectId, collection }: { projectId: string; collection: string }) {
  const [search, setSearch] = React.useState("");
  const [offset, setOffset] = React.useState(0);
  const [open, setOpen] = React.useState<string | null>(null);
  const q = useRagDocuments(projectId, { collection, q: useDebouncedValue(search, 300) || undefined, limit: PAGE, offset });
  const confirm = useConfirm();
  const del = useApiMutation((id: string) => api<void>(`/rag/documents/${id}`, { method: "DELETE" }), { invalidate: [["rag"]], successMessage: "Document deleted" });
  return (
    <>
      <DataTable
        caption="Documents"
        columns={[
          { id: "key", header: "Document key", cell: (d: RagDocument) => (<span className="flex items-center gap-2"><span className="font-mono text-xs font-medium">{d.doc_key}</span>{d.is_synthetic ? <SyntheticBadge what="dataset" /> : null}</span>) },
          { id: "title", header: "Title", cell: (d) => d.title ?? <span className="text-subtle-foreground">untitled</span> },
          { id: "type", header: "Type", cell: (d) => <Badge variant="outline">{d.source_type}</Badge> },
          { id: "chars", header: "Characters", align: "right", cell: (d) => <span className="font-mono text-xs tabular">{formatNumber(d.n_chars)}</span> },
          { id: "sha", header: "Content hash", cell: (d) => <Mono value={d.content_sha256} truncate={10} /> },
          { id: "prev", header: "Preview", cell: (d) => <span className="line-clamp-1 max-w-sm text-xs text-muted-foreground">{d.preview}</span> },
          { id: "created", header: "Added", align: "right", cell: (d) => <TimeAgo value={d.created_at} className="text-xs text-muted-foreground" /> },
          {
            id: "del",
            header: <span className="sr-only">Actions</span>,
            cell: (d) => (
              <Button
                size="icon-sm"
                variant="ghost"
                aria-label={`Delete document ${d.doc_key}`}
                disabled={del.isPending}
                onClick={async (e) => {
                  e.stopPropagation();
                  if (await confirm({ title: `Delete “${d.doc_key}”?`, description: "Its chunks are removed from every index of the collection.", destructive: true, confirmLabel: "Delete" })) del.mutate(d.id);
                }}
              >
                <Trash2 />
              </Button>
            ),
          },
        ]}
        rows={q.data?.items}
        rowKey={(d) => d.id}
        isLoading={q.isPending}
        isFetching={q.isPlaceholderData}
        error={q.error}
        onRetry={() => void q.refetch()}
        onRowClick={(d) => setOpen(d.id)}
        toolbar={
          <FilterField label="Search title and text">
            <Input value={search} onChange={(e) => { setSearch(e.target.value); setOffset(0); }} className="w-72" placeholder="e.g. charter" />
          </FilterField>
        }
        pagination={q.data ? { total: q.data.total, limit: PAGE, offset, onChange: setOffset, noun: "documents" } : undefined}
        empty={<EmptyState compact title={search ? "No document matches the search" : "This collection has no documents"} />}
      />
      <DocumentDialog id={open} onClose={() => setOpen(null)} />
    </>
  );
}

function Chunks({ projectId, collection, hashes }: { projectId: string; collection: string; hashes: string[] }) {
  const docs = useRagDocuments(projectId, { collection, limit: 200, offset: 0 });
  const [doc, setDoc] = React.useState("");
  const [hash, setHash] = React.useState("");
  const [search, setSearch] = React.useState("");
  const [offset, setOffset] = React.useState(0);
  const q = useRagChunks(projectId, { collection, document_id: doc || undefined, index_config_hash: hash || undefined, q: useDebouncedValue(search, 300) || undefined, limit: PAGE, offset });
  const reset = (fn: () => void) => { fn(); setOffset(0); };
  return (
    <DataTable
      caption="Chunks"
      columns={[
        { id: "doc", header: "Document key", cell: (c: RagChunk) => <span className="font-mono text-xs font-medium">{c.doc_key}</span> },
        { id: "key", header: "Chunk key", cell: (c) => <Mono value={c.chunk_key} truncate={34} /> },
        { id: "idx", header: "Index", cell: (c) => <span className="font-mono text-xs">{c.index_config_hash}</span> },
        { id: "n", header: "#", align: "right", cell: (c) => <span className="font-mono text-xs tabular">{c.chunk_index}</span> },
        { id: "off", header: "Offsets (chars)", align: "right", cell: (c) => <span className="font-mono text-xs whitespace-nowrap tabular">{c.start_char}–{c.end_char}</span> },
        { id: "tok", header: "Tokens", align: "right", cell: (c) => <span className="font-mono text-xs tabular">{c.token_count}</span> },
        { id: "emb", header: "Embedding", cell: (c) => (c.has_embedding ? <span className="font-mono text-xs">{c.embedding_model}</span> : <span className="text-xs text-subtle-foreground">none stored</span>) },
        { id: "text", header: "Text", cell: (c) => <span className="line-clamp-2 max-w-md text-xs text-muted-foreground" title={c.text}>{c.text}</span> },
      ]}
      rows={q.data?.items}
      rowKey={(c) => c.id}
      isLoading={q.isPending}
      isFetching={q.isPlaceholderData}
      error={q.error}
      onRetry={() => void q.refetch()}
      toolbar={
        <>
          <FilterField label="Document">
            <Select value={doc} onChange={(e) => reset(() => setDoc(e.target.value))} className="w-56">
              <option value="">All documents</option>
              {(docs.data?.items ?? []).map((d) => (
                <option key={d.id} value={d.id}>{d.doc_key}</option>
              ))}
            </Select>
          </FilterField>
          <FilterField label="Index">
            <Select value={hash} onChange={(e) => reset(() => setHash(e.target.value))} className="w-48">
              <option value="">All indexes</option>
              {hashes.map((h) => (
                <option key={h}>{h}</option>
              ))}
            </Select>
          </FilterField>
          <FilterField label="Search chunk text">
            <Input value={search} onChange={(e) => reset(() => setSearch(e.target.value))} className="w-64" />
          </FilterField>
        </>
      }
      pagination={q.data ? { total: q.data.total, limit: PAGE, offset, onChange: setOffset, noun: "chunks" } : undefined}
      empty={<EmptyState compact title="No chunks match" description="Chunks exist once an index has been built for the collection." />}
    />
  );
}

function Indexes({ projectId, collection }: { projectId: string; collection: string }) {
  const options = useRagOptions();
  const jobs = useRagIndexJobs(projectId, collection);
  // refresh the index list when a job finishes
  const collections = useRagCollections(projectId);
  const activeJobs = (jobs.data?.items ?? []).filter((j) => j.status === "QUEUED" || j.status === "RUNNING").length;
  const refetchCollections = collections.refetch;
  React.useEffect(() => {
    if (activeJobs === 0) void refetchCollections();
  }, [activeJobs, refetchCollections]);
  const [pipe, setPipe] = React.useState<PipelineState>(DEFAULT_PIPELINE);
  const body = pipelineBody(pipe);
  const build = useApiMutation(() => api<RagJob>("/rag/indexes", { method: "POST", body: { project_id: projectId, collection, chunking: body.chunking, embedding: body.embedding } }), { invalidate: [["rag"]], toastError: false, successMessage: "Index build started" });
  const invalid = Object.keys(pipelineErrors(pipe, { retrieval: false })).length > 0;
  const c = collections.data?.items.find((x) => x.collection === collection);
  return (
    <div className="space-y-4">
      <Section title="Indexes of this collection" description="One index per chunking + embedding configuration, identified by the hash of that configuration.">
        <MiniTable
          caption="Indexes"
          empty="No index has been built yet."
          head={["Index hash", "Chunking", "Embedding model", "Chunks", "Documents indexed", "State"]}
          align={["left", "left", "left", "right", "right", "left"]}
          rows={(c?.indexes ?? []).map((i) => [
            <span key="h" className="font-mono font-medium">{i.index_config_hash}</span>,
            <span key="c" className="font-mono">{i.chunking ? `${i.chunking.strategy} · size ${i.chunking.chunk_size} · overlap ${i.chunking.chunk_overlap}` : "chunking settings not recorded yet"}</span>,
            <span key="e" className="font-mono">{i.embedding_model}</span>,
            <span key="n" className="font-mono tabular">{i.n_chunks}</span>,
            <span key="d" className="font-mono tabular">{i.n_documents_indexed}/{c?.n_documents ?? "?"}</span>,
            i.complete ? <Badge key="s" variant="success">complete</Badge> : <Badge key="s" variant="warning">incomplete</Badge>,
          ])}
        />
      </Section>
      <Section title="Build an index" description="Chunks every document and stores the embeddings. Runs as a background job.">
        {options.error ? <ErrorState compact error={options.error} onRetry={() => void options.refetch()} /> : !options.data ? <LoadingState variant="form" rows={2} /> : <PipelineFields options={options.data} value={pipe} onChange={setPipe} retrieval={false} idPrefix="ix" />}
        <MutationError error={build.error} />
        <div className="flex justify-end">
          <Button disabled={invalid || build.isPending || !options.data} onClick={() => build.mutate()}>
            <Hammer /> {build.isPending ? "Starting…" : "Build index"}
          </Button>
        </div>
      </Section>
      <Section title="Index jobs">
        <MiniTable
          caption="Index jobs"
          empty="No index job has run for this collection."
          head={["Job", "Status", "Index hash", "Chunks created", "Embedding", "Started"]}
          rows={(jobs.data?.items ?? []).map((j) => [
            j.name,
            <div key="s"><StatusBadge status={j.status} />{j.error ? <p className="mt-1 line-clamp-3 max-w-md font-mono text-danger">{j.error}</p> : null}</div>,
            <span key="h" className="font-mono">{j.summary.index_config_hash ?? "n/a"}</span>,
            <span key="n" className="font-mono">{j.summary.n_chunks_created ?? "n/a"}</span>,
            <span key="e" className="text-muted-foreground">{j.summary.embedding_label ?? String((j.config.embedding as { model?: string } | undefined)?.model ?? "n/a")}{j.summary.embedding_note ? ` — ${j.summary.embedding_note}` : ""}</span>,
            <TimeAgo key="t" value={j.started_at ?? j.created_at} />,
          ])}
        />
      </Section>
    </div>
  );
}

function Collection({ projectId, name }: { projectId: string; name: string }) {
  const [tab, setTab] = useQueryParam("tab", "documents");
  const collections = useRagCollections(projectId);
  const c = collections.data?.items.find((x) => x.collection === name);
  return (
    <>
      <PageHeader title={name} breadcrumbs={[{ label: "RAG Laboratory", href: "/rag?tab=collections" }, { label: name }]} badges={c?.is_synthetic ? <SyntheticBadge what="dataset" /> : null} description={c ? `${c.n_documents} documents · ${formatNumber(c.n_chars)} characters · ${c.indexes.length} index(es)` : collections.data ? "This collection does not exist in the selected project (yet)." : undefined} />
      <Tabs value={tab} onValueChange={setTab}>
        <TabsList>
          <TabsTrigger value="documents">Documents</TabsTrigger>
          <TabsTrigger value="chunks">Chunks</TabsTrigger>
          <TabsTrigger value="indexes">Indexes</TabsTrigger>
        </TabsList>
        <TabsContent value="documents"><Documents projectId={projectId} collection={name} /></TabsContent>
        <TabsContent value="chunks"><Chunks projectId={projectId} collection={name} hashes={(c?.indexes ?? []).map((i) => i.index_config_hash)} /></TabsContent>
        <TabsContent value="indexes"><Indexes projectId={projectId} collection={name} /></TabsContent>
      </Tabs>
    </>
  );
}

export function RagCollectionPage({ id }: { id: string }) {
  return <ProjectScope>{(projectId) => <Collection projectId={projectId} name={id} />}</ProjectScope>;
}
