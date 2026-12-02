"use client";

import { Play, Plus } from "lucide-react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import * as React from "react";

import { DataTable, type Column } from "@/components/shared/data-table";
import { JsonViewer } from "@/components/shared/json-viewer";
import { MetricValue } from "@/components/shared/metric-value";
import { KeyValue, TimeAgo } from "@/components/shared/misc";
import { PageHeader } from "@/components/shared/page-header";
import { SyntheticBadge } from "@/components/shared/provenance";
import { EmptyState, ErrorState, LoadingState, QueryBoundary } from "@/components/shared/states";
import { StatusBadge } from "@/components/shared/status-badge";
import { Alert } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Field, FormSection } from "@/components/ui/form";
import { Input, Select } from "@/components/ui/input";
import { Progress } from "@/components/ui/progress";
import { api } from "@/lib/api/client";
import { isActiveStatus, useApiMutation } from "@/lib/api/hooks";
import { useFtCapabilities, useFtDefaultConfig, useFtRuns, type FtDefaultConfig, type FtRun, type FtRunDetail } from "@/lib/api/labs/finetuning";
import { formatNumber, formatScore, formatSeconds } from "@/lib/format";
import { ProjectScope } from "@/lib/project";

import { MiniTable, MutationError, NaReason, NotesList, Section } from "../labs/common";

const PAGE = 25;

export function ExecutedOn({ device }: { device: string | null | undefined }) {
  return device ? (
    <Badge variant="outline" data-testid="executed-on">
      executed on {device}
    </Badge>
  ) : (
    <Badge variant="outline">not executed yet</Badge>
  );
}

function Capabilities() {
  const q = useFtCapabilities();
  return (
    <Section title="Capabilities of this deployment" testId="ft-capabilities" description="Which fine-tuning methods can run here. Unavailable methods stay visible with the server's explanation.">
      <QueryBoundary query={q}>
        {(c) => (
          <>
            <KeyValue
              columns={3}
              items={[
                { label: "Training device", value: <span className="font-mono">{c.device}</span> },
                { label: "GPU", value: c.gpu.available ? <Badge variant="success">{c.cuda_device_count} CUDA device(s)</Badge> : <NaReason reason={c.gpu.reason ?? "no GPU"} /> },
                { label: "Mixed precision", value: c.mixed_precision.supported ? <Badge variant="success">supported</Badge> : <NaReason reason={c.mixed_precision.reason} /> },
              ]}
            />
            <MiniTable
              caption="Fine-tuning methods"
              head={["Method", "Status", "What it does", "Requirements", "Tested in this environment"]}
              rows={Object.values(c.methods).map((m) => [
                <span key="m" className="font-mono font-medium uppercase">{m.method}</span>,
                <div key="s" data-method={m.method} data-runnable={m.runnable}>
                  {m.runnable ? <Badge variant="success">runnable</Badge> : <Badge variant="warning">unavailable</Badge>}
                  {m.reason ? <p className="mt-1 max-w-sm text-muted-foreground">{m.reason}</p> : null}
                </div>,
                <span key="d" className="text-muted-foreground">{m.description}</span>,
                <ul key="r" className="list-disc pl-4 text-muted-foreground">
                  {m.requirements.map((r) => (
                    <li key={r}>{r}</li>
                  ))}
                </ul>,
                m.tested_here ? "yes" : <span key="t" className="text-warning">no — untested path</span>,
              ])}
            />
            <NotesList notes={c.notes} title="Notes" tone="warning" />
            <p className="text-2xs text-subtle-foreground">Library versions: {Object.entries(c.versions).map(([k, v]) => `${k} ${v ?? "not installed"}`).join(" · ")}</p>
          </>
        )}
      </QueryBoundary>
    </Section>
  );
}

function RunsTable({ projectId }: { projectId: string }) {
  const [offset, setOffset] = React.useState(0);
  const q = useFtRuns(projectId, { limit: PAGE, offset });
  const columns: Column<FtRun>[] = [
    {
      id: "name",
      header: "Run",
      cell: (r) => (
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <Link href={`/finetuning/runs/${r.id}`} className="font-medium hover:text-accent-text hover:underline">
              {r.name}
            </Link>
            {r.is_synthetic_demo ? <SyntheticBadge what="dataset" /> : null}
          </div>
          <p className="max-w-xs truncate font-mono text-xs text-muted-foreground" title={r.base_model ?? undefined}>{r.base_model ?? "base model n/a"}</p>
        </div>
      ),
    },
    { id: "method", header: "Method", cell: (r) => <Badge variant="outline" className="uppercase">{r.method}</Badge> },
    {
      id: "status",
      header: "Status",
      cell: (r) => (
        <div className="space-y-1">
          <StatusBadge status={r.status} />
          {isActiveStatus(r.status) ? <Progress value={r.progress?.percent ?? 0} label={`Progress of ${r.name}`} className="w-28" /> : null}
        </div>
      ),
    },
    { id: "device", header: "Executed on", cell: (r) => <ExecutedOn device={r.executed_on} /> },
    { id: "loss", header: "Best validation loss", align: "right", cell: (r) => <MetricValue align="right" value={r.summary?.best_eval_loss} reason="No evaluation step has completed." /> },
    { id: "params", header: "Trainable / total params", align: "right", cell: (r) => <span className="font-mono text-xs tabular">{r.summary?.trainable_parameters !== undefined ? `${formatNumber(r.summary.trainable_parameters)} / ${formatNumber(r.summary.total_parameters)}` : "n/a"}</span> },
    { id: "dur", header: "Training time", align: "right", cell: (r) => <span className="font-mono text-xs tabular">{formatSeconds(r.summary?.train_duration_s)}</span> },
    { id: "created", header: "Created", align: "right", cell: (r) => <TimeAgo value={r.created_at} className="text-xs text-muted-foreground" /> },
  ];
  return (
    <DataTable
      caption="Fine-tuning runs"
      columns={columns}
      rows={q.data?.items}
      rowKey={(r) => r.id}
      isLoading={q.isPending}
      isFetching={q.isPlaceholderData}
      error={q.error}
      onRetry={() => void q.refetch()}
      pagination={q.data ? { total: q.data.total, limit: PAGE, offset, onChange: setOffset, noun: "runs" } : undefined}
      empty={
        <EmptyState
          title="No fine-tuning runs yet"
          description="A run trains the tiny synthetic demo model with SFT, LoRA or DPO and compares base and fine-tuned model on the same held-out set."
          action={
            <Button asChild size="sm">
              <Link href="/finetuning/new">
                <Plus /> New run
              </Link>
            </Button>
          }
        />
      }
    />
  );
}

export function FinetuningPage() {
  return (
    <div className="space-y-5">
      <PageHeader
        className="mb-0"
        title="Fine-Tuning"
        description="Supervised fine-tuning, LoRA / QLoRA adapters and DPO with data checks, checkpoints and a paired base-vs-fine-tuned evaluation. The bundled demo is a tiny synthetic model: it demonstrates the pipeline, not model quality."
        actions={
          <Button asChild>
            <Link href="/finetuning/new">
              <Plus /> New run
            </Link>
          </Button>
        }
      />
      <Capabilities />
      <ProjectScope>{(projectId) => <RunsTable projectId={projectId} />}</ProjectScope>
    </div>
  );
}

// ---------------------------------------------------------------- create

type Edits = Record<string, string>;
const FIELDS: { key: string; path: string[]; label: string; hint?: string; methods?: string[]; nullable?: boolean; int?: boolean; choices?: string[] }[] = [
  { key: "seed", path: ["seed"], label: "Seed", int: true },
  { key: "learning_rate", path: ["training", "learning_rate"], label: "Learning rate" },
  { key: "batch_size", path: ["training", "batch_size"], label: "Batch size", int: true },
  { key: "num_epochs", path: ["training", "num_epochs"], label: "Epochs" },
  { key: "max_steps", path: ["training", "max_steps"], label: "Max steps", hint: "Empty = derived from epochs.", nullable: true, int: true },
  { key: "lr_scheduler", path: ["training", "lr_scheduler"], label: "LR schedule", choices: ["constant", "linear", "cosine"] },
  { key: "warmup_ratio", path: ["training", "warmup_ratio"], label: "Warm-up ratio" },
  { key: "weight_decay", path: ["training", "weight_decay"], label: "Weight decay" },
  { key: "eval_steps", path: ["training", "eval_steps"], label: "Evaluate every N steps", int: true },
  { key: "save_steps", path: ["training", "save_steps"], label: "Checkpoint every N steps", int: true },
  { key: "early_stopping_patience", path: ["training", "early_stopping_patience"], label: "Early-stopping patience", hint: "Evaluations without improvement; empty = off.", nullable: true, int: true },
  { key: "mixed_precision", path: ["training", "mixed_precision"], label: "Mixed precision", hint: "Applied on CUDA only; reported as not applied on CPU.", choices: ["off", "fp16", "bf16"] },
  { key: "max_length", path: ["data", "max_length"], label: "Max sequence length (tokens)", int: true },
  { key: "pretrain_steps", path: ["model", "tiny", "pretrain_steps"], label: "Tiny-model pre-training steps", hint: "The synthetic base model is pre-trained in-process first.", int: true },
  { key: "lora_r", path: ["lora", "r"], label: "LoRA rank r", methods: ["lora", "qlora"], int: true },
  { key: "lora_alpha", path: ["lora", "alpha"], label: "LoRA alpha", methods: ["lora", "qlora"] },
  { key: "lora_dropout", path: ["lora", "dropout"], label: "LoRA dropout", methods: ["lora", "qlora"] },
  { key: "dpo_beta", path: ["dpo", "beta"], label: "DPO beta", methods: ["dpo"] },
];

function getPath(obj: unknown, path: string[]): unknown {
  return path.reduce<unknown>((o, k) => (o && typeof o === "object" ? (o as Record<string, unknown>)[k] : undefined), obj);
}

function ConfigFields({ method, defaults, projectId }: { method: string; defaults: FtDefaultConfig; projectId: string }) {
  const router = useRouter();
  const [name, setName] = React.useState("");
  const [edits, setEdits] = React.useState<Edits>({});
  const fields = FIELDS.filter((f) => !f.methods || f.methods.includes(method));
  const raw = (f: (typeof FIELDS)[number]) => {
    if (f.key in edits) return edits[f.key];
    const d = getPath(defaults.config, f.path);
    return d === null || d === undefined ? "" : String(d);
  };
  const errorOf = (f: (typeof FIELDS)[number]): string | null => {
    const v = raw(f).trim();
    if (f.choices) return null;
    if (v === "") return f.nullable ? null : `${f.label} is required`;
    const n = Number(v);
    if (!Number.isFinite(n) || n < 0) return `${f.label} must be a non-negative number`;
    if (f.int && !Number.isInteger(n)) return `${f.label} must be a whole number`;
    return null;
  };
  const overrides = React.useMemo(() => {
    const out: Record<string, unknown> = {};
    for (const f of FIELDS) {
      if (!(f.key in edits)) continue;
      const v = edits[f.key].trim();
      const value = f.choices ? v : v === "" ? null : Number(v);
      let node = out;
      f.path.slice(0, -1).forEach((k) => {
        node[k] = (node[k] as Record<string, unknown>) ?? {};
        node = node[k] as Record<string, unknown>;
      });
      node[f.path[f.path.length - 1]] = value;
    }
    return out;
  }, [edits]);
  const invalid = fields.some((f) => errorOf(f));
  const create = useApiMutation(() => api<FtRunDetail>("/finetuning/runs", { method: "POST", body: { project_id: projectId, name: name.trim(), method, config: overrides } }), {
    invalidate: [["finetuning"], ["overview"]],
    toastError: false,
    successMessage: "Fine-tuning run started",
    onSuccess: (r) => router.push(`/finetuning/runs/${r.id}`),
  });
  return (
    <form
      noValidate
      onSubmit={(e) => {
        e.preventDefault();
        if (!invalid) create.mutate();
      }}
    >
      <FormSection title="Run" description="Defaults come from GET /finetuning/default-config for the chosen method; only the fields you change are sent as overrides.">
        {defaults.is_synthetic_demo ? (
          <Alert tone="warning" title="Synthetic tiny-model demonstration">
            {defaults.disclaimer}
          </Alert>
        ) : null}
        <Field label="Name" hint="Optional; the API generates one when empty.">
          <Input value={name} onChange={(e) => setName(e.target.value)} autoComplete="off" />
        </Field>
      </FormSection>
      <FormSection title="Hyperparameters" description="The main training settings. Everything else keeps the server default shown below.">
        <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-3">
          {fields.map((f) => (
            <Field key={f.key} label={f.label} hint={f.hint} error={errorOf(f)}>
              {f.choices ? (
                <Select value={raw(f)} onChange={(e) => setEdits((m) => ({ ...m, [f.key]: e.target.value }))}>
                  {f.choices.map((c) => (
                    <option key={c}>{c}</option>
                  ))}
                </Select>
              ) : (
                <Input inputMode="decimal" className="font-mono" value={raw(f)} onChange={(e) => setEdits((m) => ({ ...m, [f.key]: e.target.value }))} />
              )}
            </Field>
          ))}
        </div>
      </FormSection>
      <FormSection title="Full default configuration" description="Read-only view of the server defaults your overrides are merged into.">
        <JsonViewer value={defaults.config} expandDepth={1} label="Default configuration" />
        <div>
          <p className="mb-1 text-xs font-medium">Overrides that will be sent</p>
          <JsonViewer value={overrides} expandDepth={3} label="Overrides" maxHeight={false} />
        </div>
      </FormSection>
      <MutationError error={create.error} className="mb-4" />
      <div className="flex justify-end gap-2 border-t border-border pt-4">
        <Button asChild variant="secondary">
          <Link href="/finetuning">Cancel</Link>
        </Button>
        <Button type="submit" disabled={create.isPending || invalid}>
          <Play /> {create.isPending ? "Starting…" : "Start training"}
        </Button>
      </div>
    </form>
  );
}

function NewForm({ projectId }: { projectId: string }) {
  const caps = useFtCapabilities();
  const [method, setMethod] = React.useState("sft");
  const defaults = useFtDefaultConfig(method);
  if (caps.error) return <ErrorState error={caps.error} onRetry={() => void caps.refetch()} />;
  if (!caps.data) return <LoadingState variant="form" />;
  const m = caps.data.methods[method];
  return (
    <Card>
      <CardContent className="space-y-4 pt-4">
        <Field label="Method" className="max-w-md" hint={m?.description}>
          <Select value={method} onChange={(e) => setMethod(e.target.value)}>
            {Object.values(caps.data.methods).map((x) => (
              <option key={x.method} value={x.method}>
                {x.method.toUpperCase()}
                {x.runnable ? "" : " — unavailable here"}
              </option>
            ))}
          </Select>
        </Field>
        {m && !m.runnable ? (
          <Alert tone="warning" title={`${method.toUpperCase()} cannot run in this deployment`}>
            <p data-testid="method-unavailable">{m.reason}</p>
            <p className="mt-1">You can still submit the form: the API answers with the same explanation (HTTP 503) and nothing is started.</p>
          </Alert>
        ) : null}
        <p className="text-xs text-muted-foreground">
          Runs execute on <span className="font-mono text-foreground">{caps.data.device}</span>
          {caps.data.gpu.available ? "" : ` — GPU: ${caps.data.gpu.reason ?? "unavailable"}`}. Each run records the device it actually executed on.
        </p>
        {defaults.error ? <ErrorState compact error={defaults.error} onRetry={() => void defaults.refetch()} /> : defaults.data ? <ConfigFields key={method} method={method} defaults={defaults.data} projectId={projectId} /> : <LoadingState variant="form" />}
      </CardContent>
    </Card>
  );
}

export function FinetuningNewPage() {
  return (
    <>
      <PageHeader title="New fine-tuning run" breadcrumbs={[{ label: "Fine-Tuning", href: "/finetuning" }, { label: "New run" }]} description="Runs as a background job with live loss curves; it can be cancelled from its page." />
      <ProjectScope loading={<LoadingState variant="form" />}>{(projectId) => <NewForm projectId={projectId} />}</ProjectScope>
    </>
  );
}

export const ftScore = (v: number | null | undefined) => formatScore(v, 4);
