"use client";

import { zodResolver } from "@hookform/resolvers/zod";
import { GitBranch, Loader, Lock, Pencil, Plus, RotateCcw, Save, Search, Split, Trash2 } from "lucide-react";
import * as React from "react";
import { Controller, useForm } from "react-hook-form";
import { z } from "zod";

import { DataTable, FilterField, type Column } from "@/components/shared/data-table";
import { DownloadButton } from "@/components/shared/download-button";
import { JsonViewer } from "@/components/shared/json-viewer";
import { KeyValue, Mono, TextBlock, TimeAgo } from "@/components/shared/misc";
import { PageHeader } from "@/components/shared/page-header";
import { SyntheticBadge } from "@/components/shared/provenance";
import { EmptyState, ErrorState, LoadingState } from "@/components/shared/states";
import { Alert } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Checkbox } from "@/components/ui/checkbox";
import { Dialog, DialogBody, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Field } from "@/components/ui/form";
import { Input, Select, Textarea } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { api, errorMessage } from "@/lib/api/client";
import { useApiMutation, useDataset, useDatasetDiff, useDatasetSamples } from "@/lib/api/hooks";
import type { DatasetDetail, DatasetSampleRow, DatasetVersion, EvaluationSample } from "@/lib/api/types";
import { formatDateTime } from "@/lib/format";
import { numberField, toNumber } from "@/lib/form";
import { useDebouncedValue } from "@/lib/use-debounced";
import { cn } from "@/lib/utils";

import { CountChips, CoverageBars, ImportButton } from "./import-dialog";
import { SampleEditorDialog } from "./sample-editor";

const PAGE_SIZE = 25;

// ------------------------------------------------------------------ sample detail

function SampleDetailDialog({ row, onClose }: { row: DatasetSampleRow | null; onClose: () => void }) {
  const s = row?.sample;
  return (
    <Dialog open={!!row} onOpenChange={(o) => (!o ? onClose() : undefined)}>
      <DialogContent size="lg">
        {s && row ? (
          <>
            <DialogHeader>
              <DialogTitle>
                Sample <span className="font-mono">{s.id}</span>
              </DialogTitle>
              <DialogDescription>
                Position {row.position} · content hash <span className="font-mono">{row.content_hash.slice(0, 16)}…</span>
              </DialogDescription>
            </DialogHeader>
            <DialogBody className="space-y-4">
              <KeyValue
                columns={4}
                items={[
                  { label: "Category", value: s.category ?? "n/a" },
                  { label: "Difficulty", value: s.difficulty ?? "n/a" },
                  { label: "Split", value: s.split ?? "n/a" },
                  { label: "Tags", value: s.tags.length ? s.tags.join(", ") : "none" },
                ]}
              />
              <div>
                <p className="mb-1 text-xs font-medium">Input</p>
                <TextBlock>{s.input}</TextBlock>
              </div>
              <div>
                <p className="mb-1 text-xs font-medium">Expected output</p>
                <TextBlock empty="no expected output — reference-based scorers report MISSING_DATA">{s.expected_output}</TextBlock>
              </div>
              {s.context_documents.length ? (
                <div>
                  <p className="mb-1 text-xs font-medium">Context documents ({s.context_documents.length})</p>
                  <div className="space-y-2">
                    {s.context_documents.map((d, i) => (
                      <TextBlock key={i}>{d}</TextBlock>
                    ))}
                  </div>
                </div>
              ) : null}
              {s.ground_truth_evidence.length ? (
                <div>
                  <p className="mb-1 text-xs font-medium">Ground-truth evidence</p>
                  <TextBlock>{s.ground_truth_evidence.join("\n")}</TextBlock>
                </div>
              ) : null}
              <div className="grid gap-4 sm:grid-cols-2">
                <div>
                  <p className="mb-1 text-xs font-medium">Metadata</p>
                  <JsonViewer value={s.metadata} expandDepth={2} label="Sample metadata" />
                </div>
                <div>
                  <p className="mb-1 text-xs font-medium">Rubric</p>
                  {s.rubric ? <JsonViewer value={s.rubric} expandDepth={2} label="Sample rubric" /> : <TextBlock empty="no rubric">{null}</TextBlock>}
                </div>
              </div>
            </DialogBody>
          </>
        ) : null}
      </DialogContent>
    </Dialog>
  );
}

// ------------------------------------------------------------------ samples tab (browser + editor)

interface Staged {
  upserts: Map<string, EvaluationSample>;
  deletes: Set<string>;
  /** ids of staged samples that do not exist in the base version */
  added: Set<string>;
}
const emptyStaged = (): Staged => ({ upserts: new Map(), deletes: new Set(), added: new Set() });

function SamplesPanel({ dataset, version, editable, onSaved }: { dataset: DatasetDetail; version: DatasetVersion; editable: boolean; onSaved: (v: DatasetVersion) => void }) {
  const [search, setSearch] = React.useState("");
  const [category, setCategory] = React.useState("");
  const [split, setSplit] = React.useState("");
  const [offset, setOffset] = React.useState(0);
  const q = useDebouncedValue(search, 300);
  const samples = useDatasetSamples(dataset.id, version.version, { q: q || undefined, category: category || undefined, split: split || undefined, limit: PAGE_SIZE, offset });

  const [detail, setDetail] = React.useState<DatasetSampleRow | null>(null);
  const [staged, setStaged] = React.useState<Staged>(emptyStaged);
  const [editing, setEditing] = React.useState<{ sample: EvaluationSample | null } | null>(null);
  const [changelog, setChangelog] = React.useState("");

  const isLatest = version.version === dataset.latest_version;
  const pending = staged.upserts.size + staged.deletes.size;

  const save = useApiMutation(
    () =>
      api<DatasetVersion>(`/datasets/${dataset.id}/versions`, {
        method: "POST",
        body: { base_version: version.version, upsert: Array.from(staged.upserts.values()), delete: Array.from(staged.deletes), changelog: changelog.trim() },
      }),
    {
      invalidate: [["datasets"], ["overview"]],
      toastError: false,
      successMessage: (v) => `Saved as version ${v.version}`,
      onSuccess: (v) => {
        setStaged(emptyStaged());
        setChangelog("");
        onSaved(v);
      },
    },
  );

  const stageUpsert = (s: EvaluationSample, isNew: boolean) =>
    setStaged((st) => {
      const upserts = new Map(st.upserts).set(s.id, s);
      const deletes = new Set(st.deletes);
      deletes.delete(s.id);
      const added = new Set(st.added);
      if (isNew) added.add(s.id);
      return { upserts, deletes, added };
    });
  const stageDelete = (id: string) =>
    setStaged((st) => {
      const upserts = new Map(st.upserts);
      const deletes = new Set(st.deletes);
      const added = new Set(st.added);
      upserts.delete(id);
      if (added.has(id)) added.delete(id);
      else deletes.add(id);
      return { upserts, deletes, added };
    });
  const revert = (id: string) =>
    setStaged((st) => {
      const upserts = new Map(st.upserts);
      const deletes = new Set(st.deletes);
      const added = new Set(st.added);
      upserts.delete(id);
      deletes.delete(id);
      added.delete(id);
      return { upserts, deletes, added };
    });

  type Row = DatasetSampleRow & { state: "unchanged" | "modified" | "deleted" | "added" };
  const baseRows: Row[] = (samples.data?.items ?? []).map((r) => {
    const up = staged.upserts.get(r.sample.id);
    return { ...r, sample: up ?? r.sample, state: staged.deletes.has(r.sample.id) ? "deleted" : up ? "modified" : "unchanged" };
  });
  const addedRows: Row[] = editable ? Array.from(staged.added).map((id, i) => ({ row_id: `new:${id}`, position: -1 - i, content_hash: "", sample: staged.upserts.get(id) as EvaluationSample, state: "added" as const })) : [];
  const rows = samples.data ? [...addedRows, ...baseRows] : undefined;

  const columns: Column<Row>[] = [
    {
      id: "id",
      header: "Id",
      sortValue: (r) => r.sample.id,
      cell: (r) => (
        <span className="flex items-center gap-1.5">
          <span className={cn("font-mono text-xs whitespace-nowrap", r.state === "deleted" && "line-through opacity-60")}>{r.sample.id}</span>
          {r.state === "modified" ? <Badge variant="info">modified</Badge> : r.state === "added" ? <Badge variant="success">new</Badge> : r.state === "deleted" ? <Badge variant="danger">will be deleted</Badge> : null}
        </span>
      ),
    },
    { id: "input", header: "Input", cell: (r) => <span className={cn("line-clamp-2 max-w-xl", r.state === "deleted" && "line-through opacity-60")}>{r.sample.input}</span> },
    {
      id: "expected",
      header: "Expected output",
      cell: (r) => (r.sample.expected_output !== null ? <span className="line-clamp-2 max-w-[16rem] font-mono text-xs">{r.sample.expected_output}</span> : <span className="text-xs text-subtle-foreground" title="No reference answer for this sample">n/a</span>),
    },
    { id: "category", header: "Category", sortValue: (r) => r.sample.category, cell: (r) => (r.sample.category ? <Badge variant="neutral">{r.sample.category}</Badge> : <span className="text-xs text-subtle-foreground">n/a</span>) },
    { id: "difficulty", header: "Difficulty", sortValue: (r) => r.sample.difficulty, cell: (r) => <span className="text-xs">{r.sample.difficulty ?? <span className="text-subtle-foreground">n/a</span>}</span> },
    { id: "split", header: "Split", sortValue: (r) => r.sample.split, cell: (r) => <span className="font-mono text-xs">{r.sample.split ?? <span className="text-subtle-foreground">n/a</span>}</span> },
    { id: "ctx", header: "Context", align: "right", cell: (r) => <span className="font-mono text-xs tabular">{r.sample.context_documents.length}</span> },
  ];
  if (editable) {
    columns.push({
      id: "actions",
      header: <span className="sr-only">Actions</span>,
      align: "right",
      cell: (r) => (
        <span className="flex justify-end gap-1" onClick={(ev) => ev.stopPropagation()}>
          {r.state === "deleted" || r.state === "modified" ? (
            <Button variant="ghost" size="icon-sm" aria-label={`Revert staged change to ${r.sample.id}`} onClick={() => revert(r.sample.id)}>
              <RotateCcw />
            </Button>
          ) : null}
          {r.state !== "deleted" ? (
            <>
              <Button variant="ghost" size="icon-sm" aria-label={`Edit sample ${r.sample.id}`} onClick={() => setEditing({ sample: r.sample })}>
                <Pencil />
              </Button>
              <Button variant="ghost" size="icon-sm" aria-label={`Delete sample ${r.sample.id}`} onClick={() => stageDelete(r.sample.id)}>
                <Trash2 />
              </Button>
            </>
          ) : null}
        </span>
      ),
    });
  }

  const categories = Object.keys(version.stats.categories ?? {});
  const splits = Object.keys(version.stats.splits ?? {});

  return (
    <div className="space-y-4">
      {editable ? (
        <Alert tone="info" title="Dataset versions are immutable">
          <Lock className="mr-1 inline size-3.5 -translate-y-px" aria-hidden />
          Editing never changes v{version.version}. Your edits are staged in this browser and saved as a <strong>new version</strong> (v{dataset.latest_version + 1}) built from v{version.version} plus your changes. Runs that used earlier versions keep pointing at exactly the samples they evaluated.
          {!isLatest ? <span className="mt-1 block text-warning">You are editing from v{version.version}, which is not the latest version (v{dataset.latest_version}). Changes made after v{version.version} will not be part of the new version.</span> : null}
        </Alert>
      ) : null}

      <DataTable
        caption={`Samples of ${dataset.name} version ${version.version}`}
        columns={columns}
        rows={rows}
        rowKey={(r) => r.row_id}
        isLoading={samples.isPending}
        isFetching={samples.isFetching && !samples.isPending}
        error={samples.error}
        onRetry={() => void samples.refetch()}
        onRowClick={editable ? undefined : (r) => setDetail(r)}
        dense
        toolbar={
          <>
            <FilterField label="Search" className="min-w-52 flex-1 sm:max-w-xs">
              <div className="relative">
                <Search className="pointer-events-none absolute top-2 left-2 size-4 text-subtle-foreground" aria-hidden />
                <Input value={search} onChange={(e) => { setSearch(e.target.value); setOffset(0); }} placeholder="id, input or expected output" className="pl-8" aria-label="Search samples" />
              </div>
            </FilterField>
            <FilterField label="Category">
              <Select value={category} onChange={(e) => { setCategory(e.target.value); setOffset(0); }} className="min-w-40">
                <option value="">All categories</option>
                {categories.map((c) => (
                  <option key={c} value={c}>
                    {c} ({version.stats.categories?.[c]})
                  </option>
                ))}
              </Select>
            </FilterField>
            <FilterField label="Split">
              <Select value={split} onChange={(e) => { setSplit(e.target.value); setOffset(0); }} className="min-w-32" disabled={splits.length === 0} title={splits.length === 0 ? "This version has no split assignments" : undefined}>
                <option value="">{splits.length ? "All splits" : "No splits"}</option>
                {splits.map((s) => (
                  <option key={s} value={s}>
                    {s} ({version.stats.splits?.[s]})
                  </option>
                ))}
              </Select>
            </FilterField>
            {editable ? (
              <Button variant="secondary" className="ml-auto" onClick={() => setEditing({ sample: null })}>
                <Plus /> Add sample
              </Button>
            ) : null}
          </>
        }
        pagination={samples.data ? { total: samples.data.total, limit: PAGE_SIZE, offset, onChange: setOffset, noun: "samples" } : undefined}
        empty={<EmptyState compact title={q || category || split ? "No samples match these filters" : "This version has no samples"} />}
      />

      {editable ? (
        <Card data-testid="save-version-card">
          <CardHeader>
            <div>
              <CardTitle>Save as new version</CardTitle>
              <CardDescription>
                {pending === 0 ? "No staged changes yet. Edit, add or delete samples above." : `${staged.upserts.size - staged.added.size} modified · ${staged.added.size} added · ${staged.deletes.size} deleted — based on v${version.version}`}
              </CardDescription>
            </div>
          </CardHeader>
          <CardContent className="space-y-3">
            <Field label="Changelog" hint="Describe what changed and why. Stored with the new version.">
              <Textarea rows={2} value={changelog} onChange={(e) => setChangelog(e.target.value)} placeholder="e.g. Fixed reference answers for geo-03 and geo-07" />
            </Field>
            {save.error ? (
              save.error.status === 409 ? (
                <Alert tone="warning" title="No new version was created">
                  {errorMessage(save.error)}. The staged samples are identical to the latest version, and identical content never produces a new version.
                </Alert>
              ) : (
                <Alert tone="danger" title="The new version was rejected">
                  {errorMessage(save.error)}
                  {save.error.detailLines.length ? (
                    <ul className="mt-1 list-disc pl-4">
                      {save.error.detailLines.slice(0, 10).map((l, i) => (
                        <li key={i}>{l}</li>
                      ))}
                    </ul>
                  ) : null}
                </Alert>
              )
            ) : null}
            <div className="flex flex-wrap items-center gap-2">
              <Button disabled={pending === 0 || save.isPending} onClick={() => save.mutate()}>
                {save.isPending ? <Loader className="animate-spin" /> : <Save />} Save as version {dataset.latest_version + 1}
              </Button>
              <Button variant="secondary" disabled={pending === 0} onClick={() => setStaged(emptyStaged())}>
                Discard staged changes
              </Button>
              {pending === 0 ? <span className="text-xs text-muted-foreground">Saving is disabled until at least one change is staged.</span> : null}
            </div>
          </CardContent>
        </Card>
      ) : null}

      <SampleDetailDialog row={detail} onClose={() => setDetail(null)} />
      <SampleEditorDialog
        open={editing !== null}
        onOpenChange={(o) => (!o ? setEditing(null) : undefined)}
        sample={editing?.sample ?? null}
        existingIds={(id) => staged.upserts.has(id) || (samples.data?.items.some((r) => r.sample.id === id) ?? false)}
        onSave={(s) => stageUpsert(s, editing?.sample === null || staged.added.has(s.id))}
      />
    </div>
  );
}

// ------------------------------------------------------------------ versions tab

function VersionsPanel({ dataset, selected, onSelect }: { dataset: DatasetDetail; selected: number; onSelect: (v: number) => void }) {
  const versions = [...dataset.versions].sort((a, b) => b.version - a.version);
  const columns: Column<DatasetVersion>[] = [
    {
      id: "version",
      header: "Version",
      sortValue: (v) => v.version,
      cell: (v) => (
        <span className="flex items-center gap-1.5">
          <span className="font-mono font-medium">v{v.version}</span>
          {v.version === dataset.latest_version ? <Badge variant="accent">latest</Badge> : null}
          {v.version === selected ? <Badge variant="outline">viewing</Badge> : null}
        </span>
      ),
    },
    { id: "fingerprint", header: "Fingerprint (SHA-256)", cell: (v) => <Mono value={v.fingerprint} truncate={16} /> },
    { id: "samples", header: "Samples", align: "right", sortValue: (v) => v.sample_count, cell: (v) => <span className="font-mono tabular">{v.sample_count}</span> },
    { id: "changelog", header: "Changelog", cell: (v) => <span className="line-clamp-2 max-w-md text-muted-foreground">{v.changelog || "—"}</span> },
    { id: "splits", header: "Splits", cell: (v) => <CountChips counts={v.stats.splits} /> },
    { id: "source", header: "Source file", cell: (v) => (v.source_filename ? <span className="font-mono text-xs">{v.source_filename}</span> : <span className="text-xs text-subtle-foreground">n/a</span>) },
    { id: "created", header: "Created", align: "right", sortValue: (v) => v.created_at, cell: (v) => <span className="text-xs whitespace-nowrap text-muted-foreground" title={v.created_at}>{formatDateTime(v.created_at)}</span> },
    {
      id: "actions",
      header: <span className="sr-only">Actions</span>,
      align: "right",
      cell: (v) => (
        <Button variant="ghost" size="sm" disabled={v.version === selected} onClick={() => onSelect(v.version)}>
          View
        </Button>
      ),
    },
  ];
  return (
    <div className="space-y-3">
      <p className="text-sm text-muted-foreground">Two versions with the same fingerprint contain identical sample content (for example a split assignment changes only the split labels).</p>
      <DataTable caption="Version history" columns={columns} rows={versions} rowKey={(v) => v.id} empty={<EmptyState compact title="No versions yet" description="Import a file to create the first version." />} />
    </div>
  );
}

// ------------------------------------------------------------------ diff tab

function IdList({ title, ids, tone }: { title: string; ids: string[]; tone: "success" | "danger" | "info" }) {
  return (
    <Card>
      <CardHeader>
        <CardTitle>
          {title} <Badge variant={ids.length ? tone : "neutral"}>{ids.length}</Badge>
        </CardTitle>
      </CardHeader>
      <CardContent>
        {ids.length === 0 ? (
          <p className="text-sm text-muted-foreground">None.</p>
        ) : (
          <ul className="scrollbar-thin flex max-h-56 flex-wrap gap-1 overflow-auto">
            {ids.map((id) => (
              <li key={id}>
                <code className="rounded-sm bg-surface-2 px-1.5 py-0.5 font-mono text-xs">{id}</code>
              </li>
            ))}
          </ul>
        )}
      </CardContent>
    </Card>
  );
}

function DiffPanel({ dataset, selected }: { dataset: DatasetDetail; selected: number }) {
  const versions = dataset.versions.map((v) => v.version).sort((a, b) => a - b);
  const [to, setTo] = React.useState(selected);
  const [from, setFrom] = React.useState(() => versions.filter((v) => v < selected).pop() ?? versions.find((v) => v !== selected) ?? selected);
  const diff = useDatasetDiff(dataset.id, from, to);
  if (versions.length < 2) return <EmptyState title="Nothing to compare yet" description="A diff needs at least two versions of this dataset." />;
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end gap-3">
        <FilterField label="From version">
          <Select value={from} onChange={(e) => setFrom(Number(e.target.value))} className="w-32">
            {versions.map((v) => (
              <option key={v} value={v}>
                v{v}
              </option>
            ))}
          </Select>
        </FilterField>
        <FilterField label="To version">
          <Select value={to} onChange={(e) => setTo(Number(e.target.value))} className="w-32">
            {versions.map((v) => (
              <option key={v} value={v}>
                v{v}
              </option>
            ))}
          </Select>
        </FilterField>
      </div>
      {from === to ? (
        <Alert tone="neutral" title="Choose two different versions" />
      ) : diff.isError ? (
        <ErrorState compact error={diff.error} onRetry={() => void diff.refetch()} />
      ) : !diff.data ? (
        <LoadingState variant="cards" rows={3} />
      ) : (
        <div className="space-y-4" data-testid="dataset-diff">
          <KeyValue
            columns={3}
            items={[
              { label: `Fingerprint v${diff.data.from.version}`, value: <Mono value={diff.data.from.fingerprint} truncate={16} /> },
              { label: `Fingerprint v${diff.data.to.version}`, value: <Mono value={diff.data.to.fingerprint} truncate={16} /> },
              { label: "Unchanged samples", value: <span className="font-mono tabular">{diff.data.unchanged}</span> },
            ]}
          />
          {diff.data.from.fingerprint === diff.data.to.fingerprint ? (
            <Alert tone="info" title="Identical content">
              Both versions have the same fingerprint: sample content is identical. They can still differ in split assignments, which are not part of the content fingerprint.
            </Alert>
          ) : null}
          <div className="grid gap-4 lg:grid-cols-3">
            <IdList title="Added" ids={diff.data.added.map(String)} tone="success" />
            <IdList title="Removed" ids={diff.data.removed.map(String)} tone="danger" />
            <IdList title="Changed" ids={diff.data.changed.map(String)} tone="info" />
          </div>
        </div>
      )}
    </div>
  );
}

// ------------------------------------------------------------------ split dialog

const splitSchema = z
  .object({
    train: numberField({ min: 0, max: 1, required: true, label: "Train ratio" }),
    validation: numberField({ min: 0, max: 1, required: true, label: "Validation ratio" }),
    test: numberField({ min: 0, max: 1, required: true, label: "Test ratio" }),
    seed: numberField({ int: true, required: true, label: "Seed" }),
    stratify: z.boolean(),
    changelog: z.string(),
  })
  .superRefine((v, ctx) => {
    const sum = Number(v.train) + Number(v.validation) + Number(v.test);
    if (Number.isFinite(sum) && Math.abs(sum - 1) > 1e-6) ctx.addIssue({ code: "custom", path: ["test"], message: `Ratios must sum to 1 (currently ${sum.toFixed(3)})` });
  });
type SplitForm = z.infer<typeof splitSchema>;

function SplitDialog({ dataset, version, open, onOpenChange, onCreated }: { dataset: DatasetDetail; version: DatasetVersion; open: boolean; onOpenChange: (o: boolean) => void; onCreated: (v: DatasetVersion) => void }) {
  const form = useForm<SplitForm>({ resolver: zodResolver(splitSchema), defaultValues: { train: "0.7", validation: "0.15", test: "0.15", seed: "0", stratify: false, changelog: "" } });
  const e = form.formState.errors;
  const split = useApiMutation(
    (v: SplitForm) =>
      api<DatasetVersion>(`/datasets/${dataset.id}/versions/${version.version}/split`, {
        method: "POST",
        body: { ratios: { train: Number(v.train), validation: Number(v.validation), test: Number(v.test) }, seed: toNumber(v.seed, 0), stratify_by_category: v.stratify, changelog: v.changelog.trim() },
      }),
    {
      invalidate: [["datasets"], ["overview"]],
      toastError: false,
      successMessage: (v) => `Split stored as version ${v.version}`,
      onSuccess: (v) => {
        onCreated(v);
        onOpenChange(false);
      },
    },
  );
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent size="md">
        <form noValidate onSubmit={form.handleSubmit((v) => split.mutate(v))} className="flex min-h-0 flex-1 flex-col">
          <DialogHeader>
            <DialogTitle>Deterministic split of v{version.version}</DialogTitle>
            <DialogDescription>Assigns every sample to train / validation / test. The same seed and ratios always give the same assignment. The result is stored as a new version with the same content fingerprint.</DialogDescription>
          </DialogHeader>
          <DialogBody className="space-y-4">
            <div className="grid gap-4 sm:grid-cols-3">
              <Field label="Train" required error={e.train?.message}>
                <Input inputMode="decimal" className="font-mono" {...form.register("train")} />
              </Field>
              <Field label="Validation" required error={e.validation?.message}>
                <Input inputMode="decimal" className="font-mono" {...form.register("validation")} />
              </Field>
              <Field label="Test" required error={e.test?.message}>
                <Input inputMode="decimal" className="font-mono" {...form.register("test")} />
              </Field>
            </div>
            <Field label="Seed" required error={e.seed?.message} hint="Integer. Record it to reproduce the split.">
              <Input inputMode="numeric" className="max-w-40 font-mono" {...form.register("seed")} />
            </Field>
            <Controller
              control={form.control}
              name="stratify"
              render={({ field }) => (
                <div className="flex items-start gap-2">
                  <Checkbox id="stratify" checked={field.value} onCheckedChange={(c) => field.onChange(c === true)} className="mt-0.5" />
                  <div>
                    <Label htmlFor="stratify">Stratify by category</Label>
                    <p className="text-xs text-muted-foreground">Keep the category proportions similar in every split.</p>
                  </div>
                </div>
              )}
            />
            <Field label="Changelog" hint="Optional. Defaults to a description of the split parameters.">
              <Input {...form.register("changelog")} />
            </Field>
            {split.error ? (
              <Alert tone={split.error.status === 409 ? "warning" : "danger"} title={split.error.status === 409 ? "No new version was created" : "Split failed"}>
                {errorMessage(split.error)}
              </Alert>
            ) : null}
          </DialogBody>
          <DialogFooter>
            <Button variant="secondary" onClick={() => onOpenChange(false)}>
              Cancel
            </Button>
            <Button type="submit" disabled={split.isPending}>
              {split.isPending ? <Loader className="animate-spin" /> : <Split />} Create split version
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  );
}

// ------------------------------------------------------------------ page

export function DatasetDetailPage({ id }: { id: string }) {
  const q = useDataset(id);
  const [selected, setSelected] = React.useState<number | null>(null);
  const [tab, setTab] = React.useState("samples");
  const [splitOpen, setSplitOpen] = React.useState(false);

  const d = q.data;
  if (!d) {
    return (
      <>
        <PageHeader title="Dataset" breadcrumbs={[{ label: "Datasets", href: "/datasets" }, { label: "…" }]} />
        {q.isError ? <ErrorState error={q.error} onRetry={() => void q.refetch()} /> : <LoadingState variant="detail" />}
      </>
    );
  }
  const versionNumber = selected ?? d.latest_version;
  const version = d.versions.find((v) => v.version === versionNumber) ?? null;

  return (
    <>
      <PageHeader
        title={d.name}
        breadcrumbs={[{ label: "Datasets", href: "/datasets" }, { label: d.name }]}
        badges={
          <>
            {d.is_synthetic ? <SyntheticBadge /> : null}
            <Badge variant="outline">{d.task_type}</Badge>
          </>
        }
        description={d.description || undefined}
        actions={
          <>
            <ImportButton projectId={d.project_id} targetDataset={{ id: d.id, name: d.name }} onImported={(nd) => setSelected(nd.latest_version)} />
            <Button variant="secondary" disabled={!version} title={!version ? "Import a version first" : undefined} onClick={() => setSplitOpen(true)}>
              <Split /> Split…
            </Button>
          </>
        }
      />

      {!version ? (
        <Card>
          <EmptyState title="This dataset has no versions yet" description="Import a CSV, JSON or JSONL file to create version 1." />
        </Card>
      ) : (
        <div className="space-y-5">
          <Card>
            <CardContent className="grid gap-5 pt-4 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.2fr)]">
              <div className="space-y-4">
                <div className="flex flex-wrap items-end gap-3">
                  <FilterField label="Version">
                    <Select value={versionNumber} onChange={(e) => setSelected(Number(e.target.value))} className="w-60" data-testid="version-select">
                      {[...d.versions]
                        .sort((a, b) => b.version - a.version)
                        .map((v) => (
                          <option key={v.id} value={v.version}>
                            v{v.version}
                            {v.version === d.latest_version ? " (latest)" : ""} · {v.sample_count} samples
                          </option>
                        ))}
                    </Select>
                  </FilterField>
                  <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label={`Export version ${version.version}`}>
                    <span className="text-xs text-muted-foreground">Export</span>
                    {(["csv", "json", "jsonl"] as const).map((f) => (
                      <DownloadButton key={f} path={`/datasets/${d.id}/versions/${version.version}/export`} query={{ format: f }} fallbackName={`${d.name}-v${version.version}.${f}`} data-testid={`export-${f}`}>
                        {f.toUpperCase()}
                      </DownloadButton>
                    ))}
                  </div>
                </div>
                <KeyValue
                  columns={2}
                  items={[
                    { label: "Fingerprint (SHA-256)", value: <Mono value={version.fingerprint} truncate={20} /> },
                    { label: "Samples", value: <span className="font-mono tabular">{version.sample_count}</span> },
                    { label: "Created", value: <TimeAgo value={version.created_at} /> },
                    { label: "Source file", value: version.source_filename ? <span className="font-mono text-xs">{version.source_filename}</span> : "n/a" },
                    { label: "Changelog", value: version.changelog || "—" },
                    { label: "Splits", value: <CountChips counts={version.stats.splits} empty="not split" /> },
                  ]}
                />
                <div className="space-y-1.5">
                  <p className="text-2xs font-medium tracking-wide text-subtle-foreground uppercase">Categories</p>
                  <CountChips counts={version.stats.categories} />
                </div>
                <div className="space-y-1.5">
                  <p className="text-2xs font-medium tracking-wide text-subtle-foreground uppercase">Difficulties</p>
                  <CountChips counts={version.stats.difficulties} />
                </div>
              </div>
              <div className="space-y-2">
                <p className="text-2xs font-medium tracking-wide text-subtle-foreground uppercase">Field coverage (share of samples with the field)</p>
                {version.stats.field_coverage ? <CoverageBars coverage={version.stats.field_coverage} /> : <p className="text-sm text-muted-foreground">n/a</p>}
                {Array.isArray(version.stats.warnings) && version.stats.warnings.length ? (
                  <Alert tone="warning" title={`${version.stats.warnings.length} validation warning${version.stats.warnings.length > 1 ? "s" : ""} stored with this version`}>
                    <ul className="list-disc pl-4">
                      {(version.stats.warnings as { message?: string }[]).map((w, i) => (
                        <li key={i}>{w.message ?? JSON.stringify(w)}</li>
                      ))}
                    </ul>
                  </Alert>
                ) : null}
              </div>
            </CardContent>
          </Card>

          <Tabs value={tab} onValueChange={setTab}>
            <TabsList aria-label="Dataset sections">
              <TabsTrigger value="samples">Samples</TabsTrigger>
              <TabsTrigger value="edit">
                <Pencil className="size-3.5" /> Edit
              </TabsTrigger>
              <TabsTrigger value="versions">
                <GitBranch className="size-3.5" /> Versions <Badge variant="neutral">{d.versions.length}</Badge>
              </TabsTrigger>
              <TabsTrigger value="diff">Diff</TabsTrigger>
            </TabsList>
            <TabsContent value="samples">
              <SamplesPanel key={`view-${version.version}`} dataset={d} version={version} editable={false} onSaved={() => undefined} />
            </TabsContent>
            <TabsContent value="edit">
              <SamplesPanel
                key={`edit-${version.version}`}
                dataset={d}
                version={version}
                editable
                onSaved={(v) => {
                  setSelected(v.version);
                  setTab("samples");
                }}
              />
            </TabsContent>
            <TabsContent value="versions">
              <VersionsPanel dataset={d} selected={version.version} onSelect={setSelected} />
            </TabsContent>
            <TabsContent value="diff">
              <DiffPanel key={version.version} dataset={d} selected={version.version} />
            </TabsContent>
          </Tabs>
          {splitOpen ? <SplitDialog dataset={d} version={version} open onOpenChange={setSplitOpen} onCreated={(v) => setSelected(v.version)} /> : null}
        </div>
      )}
    </>
  );
}
