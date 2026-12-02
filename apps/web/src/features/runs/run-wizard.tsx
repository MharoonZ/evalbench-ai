"use client";

import { zodResolver } from "@hookform/resolvers/zod";
import { ArrowLeft, ArrowRight, Check, Loader, Play, Plus, Trash2 } from "lucide-react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import * as React from "react";
import { useFieldArray, useForm, useWatch } from "react-hook-form";
import { z } from "zod";

import { KeyValue, Mono, TextBlock } from "@/components/shared/misc";
import { PageHeader } from "@/components/shared/page-header";
import { MetricKindBadge, MockBadge, SyntheticBadge } from "@/components/shared/provenance";
import { EmptyState, ErrorState, LoadingState } from "@/components/shared/states";
import { StatusBadge } from "@/components/shared/status-badge";
import { Alert } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Checkbox } from "@/components/ui/checkbox";
import { Field } from "@/components/ui/form";
import { Input, Select } from "@/components/ui/input";
import { api, errorMessage } from "@/lib/api/client";
import { useApiMutation, useDataset, useDatasets, useModels, useRuns, useScorers, useTasks } from "@/lib/api/hooks";
import type { EvaluationTask, RunDetail, RunIn } from "@/lib/api/types";
import { numberField, toNullableNumber, toNumber } from "@/lib/form";
import { ProjectScope } from "@/lib/project";
import { cn } from "@/lib/utils";

import { TaskCreator } from "./task-creator";

const schema = z.object({
  dataset_id: z.string().min(1, "Choose a dataset"),
  dataset_version: z.string(),
  task_id: z.string().min(1, "Choose or create a task"),
  model_ids: z.array(z.string()).min(1, "Select at least one model").max(20, "At most 20 models per run"),
  name: z.string().max(300, "At most 300 characters"),
  seed: numberField({ int: true, required: true, label: "Seed" }),
  concurrency: numberField({ min: 1, int: true, label: "Concurrency" }),
  max_sample_retries: numberField({ min: 0, max: 5, int: true, required: true, label: "Per-sample retries" }),
  max_cost_usd: numberField({ min: 0, label: "Cost budget" }),
  max_total_tokens: numberField({ min: 0, int: true, label: "Token budget" }),
  sample_limit: numberField({ min: 1, int: true, label: "Sample limit" }),
  baseline_run_id: z.string(),
  thresholds: z.array(z.object({ metric: z.string().min(1, "Choose a metric"), max_drop: numberField({ min: 0, label: "Max drop" }), min_value: numberField({ label: "Min value" }) })),
});
type FormValues = z.infer<typeof schema>;

const STEPS = [
  { key: "dataset", label: "Dataset", fields: ["dataset_id", "dataset_version"] },
  { key: "task", label: "Task", fields: ["task_id"] },
  { key: "models", label: "Models", fields: ["model_ids"] },
  { key: "settings", label: "Settings", fields: ["name", "seed", "concurrency", "max_sample_retries", "max_cost_usd", "max_total_tokens", "sample_limit", "baseline_run_id", "thresholds"] },
  { key: "review", label: "Review", fields: [] },
] as const;

function Stepper({ step, maxReached, onGo }: { step: number; maxReached: number; onGo: (i: number) => void }) {
  return (
    <nav aria-label="Wizard steps">
      <ol className="flex gap-1 overflow-x-auto lg:flex-col lg:gap-0.5">
        {STEPS.map((s, i) => {
          const done = i < step;
          const reachable = i <= maxReached;
          return (
            <li key={s.key}>
              <button
                type="button"
                disabled={!reachable}
                aria-current={i === step ? "step" : undefined}
                onClick={() => onGo(i)}
                className={cn(
                  "flex w-full items-center gap-2.5 rounded-md px-2.5 py-2 text-left text-sm whitespace-nowrap transition-colors",
                  i === step ? "bg-accent-soft font-medium text-accent-text" : reachable ? "text-foreground hover:bg-surface-2" : "cursor-not-allowed text-subtle-foreground",
                )}
              >
                <span className={cn("flex size-5 shrink-0 items-center justify-center rounded-full border text-2xs font-semibold", done ? "border-success bg-success-soft text-success" : i === step ? "border-accent" : "border-border-strong")}>
                  {done ? <Check className="size-3" aria-hidden /> : i + 1}
                </span>
                {s.label}
                {done ? <span className="sr-only"> (completed)</span> : null}
              </button>
            </li>
          );
        })}
      </ol>
    </nav>
  );
}

function TaskSummary({ task }: { task: EvaluationTask }) {
  const scorers = useScorers();
  const kind = (name: string) => scorers.data?.find((s) => s.name === name)?.kind;
  const def = task.definition;
  return (
    <div className="space-y-3 rounded-md border border-border p-3" data-testid="task-summary">
      <KeyValue
        columns={3}
        items={[
          { label: "Task", value: <span className="font-medium">{task.name} <span className="font-mono text-xs text-muted-foreground">v{task.version}</span></span> },
          { label: "Pass threshold", value: <span className="font-mono">{def.pass_threshold}</span> },
          { label: "Primary metric", value: <span className="font-mono">{def.primary_metric ?? def.scorers[0]?.alias ?? def.scorers[0]?.name ?? "n/a"}</span> },
        ]}
      />
      <div>
        <p className="mb-1 text-2xs font-medium tracking-wide text-subtle-foreground uppercase">Prompt template</p>
        <TextBlock>{def.prompt_template}</TextBlock>
      </div>
      <div>
        <p className="mb-1 text-2xs font-medium tracking-wide text-subtle-foreground uppercase">Scorers</p>
        <ul className="flex flex-wrap gap-1.5">
          {def.scorers.map((s) => (
            <li key={s.alias ?? s.name} className="flex items-center gap-1 rounded-md border border-border px-1.5 py-1 text-xs">
              <code className="font-mono">{s.alias ?? s.name}</code>
              <span className="text-muted-foreground">×{s.weight}</span>
              <MetricKindBadge kind={kind(s.name)} compact />
            </li>
          ))}
        </ul>
      </div>
    </div>
  );
}

function Wizard({ projectId }: { projectId: string }) {
  const router = useRouter();
  const datasets = useDatasets(projectId);
  const tasks = useTasks(projectId);
  const models = useModels(projectId);
  const runs = useRuns(projectId, { limit: 100, offset: 0 });
  // One key per wizard session: a double click or a retried request can never create two runs.
  const [idempotencyKey] = React.useState(() => (typeof crypto !== "undefined" && "randomUUID" in crypto ? crypto.randomUUID() : `web-${Date.now()}-${Math.random().toString(36).slice(2)}`));

  const form = useForm<FormValues>({
    resolver: zodResolver(schema),
    mode: "onChange",
    defaultValues: { dataset_id: "", dataset_version: "", task_id: "", model_ids: [], name: "", seed: "0", concurrency: "", max_sample_retries: "1", max_cost_usd: "", max_total_tokens: "", sample_limit: "", baseline_run_id: "", thresholds: [] },
  });
  const { register, control, setValue, formState } = form;
  const e = formState.errors;
  const v = useWatch({ control }) as FormValues;
  const thresholds = useFieldArray({ control, name: "thresholds" });

  const [step, setStep] = React.useState(0);
  const [maxReached, setMaxReached] = React.useState(0);
  const [creatingTask, setCreatingTask] = React.useState(false);

  const dataset = useDataset(v.dataset_id);
  const versions = [...(dataset.data?.versions ?? [])].sort((a, b) => b.version - a.version);
  const versionNumber = v.dataset_version ? Number(v.dataset_version) : (dataset.data?.latest_version ?? 0);
  const version = versions.find((x) => x.version === versionNumber) ?? null;
  const task = tasks.data?.items.find((t) => t.id === v.task_id) ?? null;
  const selectedModels = (models.data?.items ?? []).filter((m) => v.model_ids.includes(m.id));
  const metricKeys = task ? task.definition.scorers.map((s) => s.alias ?? s.name) : [];
  const baseline = runs.data?.items.find((r) => r.id === v.baseline_run_id) ?? null;
  const nSamples = version ? Math.min(version.sample_count, toNullableNumber(v.sample_limit) ?? version.sample_count) : null;
  const cells = nSamples !== null ? nSamples * selectedModels.length : null;

  const create = useApiMutation(
    (body: RunIn) => api<RunDetail>("/runs", { method: "POST", body, headers: { "Idempotency-Key": idempotencyKey } }),
    {
      invalidate: [["runs"], ["overview"]],
      toastError: false,
      successMessage: "Evaluation run created",
      onSuccess: (run) => router.push(`/runs/${run.id}`),
    },
  );

  const next = async () => {
    const ok = await form.trigger(STEPS[step].fields as unknown as (keyof FormValues)[]);
    if (!ok) return;
    if (step === 0 && dataset.data && dataset.data.latest_version === 0) return;
    const n = Math.min(step + 1, STEPS.length - 1);
    setStep(n);
    setMaxReached((m) => Math.max(m, n));
  };

  const submit = form.handleSubmit((f) =>
    create.mutate({
      project_id: projectId,
      name: f.name.trim(),
      task_id: f.task_id,
      dataset_id: f.dataset_id,
      dataset_version: f.dataset_version ? Number(f.dataset_version) : null,
      model_config_ids: f.model_ids,
      seed: toNumber(f.seed, 0),
      concurrency: toNullableNumber(f.concurrency),
      max_sample_retries: toNumber(f.max_sample_retries, 1),
      budget: { max_cost_usd: toNullableNumber(f.max_cost_usd), max_total_tokens: toNullableNumber(f.max_total_tokens) },
      sample_limit: toNullableNumber(f.sample_limit),
      baseline_run_id: f.baseline_run_id || null,
      regression_thresholds: f.baseline_run_id ? f.thresholds.map((t) => ({ metric: t.metric, max_drop: toNullableNumber(t.max_drop), min_value: toNullableNumber(t.min_value) })) : [],
    }),
  );

  const toggleModel = (id: string, on: boolean) => setValue("model_ids", on ? [...v.model_ids, id] : v.model_ids.filter((x) => x !== id), { shouldValidate: true, shouldDirty: true });

  return (
    <div className="grid items-start gap-6 lg:grid-cols-[13rem_minmax(0,1fr)]" data-testid="run-wizard">
      <div className="lg:sticky lg:top-16">
        <Stepper step={step} maxReached={maxReached} onGo={setStep} />
      </div>
      <Card>
        <CardHeader className="border-b border-border pb-3">
          <div>
            <CardTitle className="text-base">
              Step {step + 1} of {STEPS.length}: {STEPS[step].label}
            </CardTitle>
            <CardDescription>
              {
                [
                  "Which samples to evaluate. The run pins the exact dataset version and its fingerprint.",
                  "How outputs are produced and scored: prompt template, scorers and pass rule.",
                  "Which model configurations to evaluate. Each model runs on every sample.",
                  "Execution limits, reproducibility and an optional baseline for a regression gate.",
                  "Check everything before the run is queued. The configuration is snapshotted at creation.",
                ][step]
              }
            </CardDescription>
          </div>
        </CardHeader>
        <CardContent className="space-y-5 pt-4">
          {/* ------------------------------------------------ 1 dataset */}
          {step === 0 ? (
            datasets.isError && !datasets.data ? (
              <ErrorState compact error={datasets.error} onRetry={() => void datasets.refetch()} />
            ) : !datasets.data ? (
              <LoadingState variant="form" rows={2} />
            ) : datasets.data.items.length === 0 ? (
              <EmptyState compact title="No datasets in this project" description="Import a dataset before creating an evaluation." action={<Button asChild size="sm"><Link href="/datasets">Go to Datasets</Link></Button>} />
            ) : (
              <>
                <div className="grid gap-4 sm:grid-cols-2">
                  <Field label="Dataset" required error={e.dataset_id?.message}>
                    <Select
                      {...register("dataset_id", {
                        onChange: () => setValue("dataset_version", ""),
                      })}
                    >
                      <option value="">Select a dataset…</option>
                      {datasets.data.items.map((d) => (
                        <option key={d.id} value={d.id}>
                          {d.name}
                          {d.is_synthetic ? " (synthetic)" : ""}
                        </option>
                      ))}
                    </Select>
                  </Field>
                  <Field label="Version" hint="Defaults to the latest version at creation time. Pin an older version to reproduce earlier runs.">
                    <Select {...register("dataset_version")} disabled={!dataset.data}>
                      <option value="">{dataset.data ? `Latest (v${dataset.data.latest_version})` : "Latest"}</option>
                      {versions.map((x) => (
                        <option key={x.id} value={x.version}>
                          v{x.version} · {x.sample_count} samples
                        </option>
                      ))}
                    </Select>
                  </Field>
                </div>
                {dataset.data && dataset.data.latest_version === 0 ? (
                  <Alert tone="danger" title="This dataset has no versions yet">
                    Import a file into it before using it in a run.
                  </Alert>
                ) : null}
                {dataset.data && version ? (
                  <div className="rounded-md border border-border p-3">
                    <KeyValue
                      columns={4}
                      items={[
                        { label: "Dataset", value: <span className="flex items-center gap-1.5">{dataset.data.name}{dataset.data.is_synthetic ? <SyntheticBadge /> : null}</span> },
                        { label: "Version", value: <span className="font-mono">v{version.version}</span> },
                        { label: "Samples", value: <span className="font-mono tabular">{version.sample_count}</span> },
                        { label: "Fingerprint", value: <Mono value={version.fingerprint} truncate={14} /> },
                      ]}
                    />
                  </div>
                ) : null}
              </>
            )
          ) : null}

          {/* ------------------------------------------------ 2 task */}
          {step === 1 ? (
            tasks.isError && !tasks.data ? (
              <ErrorState compact error={tasks.error} onRetry={() => void tasks.refetch()} />
            ) : !tasks.data ? (
              <LoadingState variant="form" rows={2} />
            ) : (
              <>
                {!creatingTask ? (
                  <div className="flex flex-wrap items-end gap-2">
                    <Field label="Evaluation task" required error={e.task_id?.message} className="min-w-64 flex-1">
                      <Select {...register("task_id")}>
                        <option value="">{tasks.data.items.length ? "Select a task…" : "No tasks yet — create one"}</option>
                        {tasks.data.items.map((t) => (
                          <option key={t.id} value={t.id}>
                            {t.name} (v{t.version})
                          </option>
                        ))}
                      </Select>
                    </Field>
                    <Button variant="secondary" onClick={() => setCreatingTask(true)}>
                      <Plus /> Create new task
                    </Button>
                  </div>
                ) : (
                  <TaskCreator
                    projectId={projectId}
                    onCancel={() => setCreatingTask(false)}
                    onCreated={(t) => {
                      setValue("task_id", t.id, { shouldValidate: true, shouldDirty: true });
                      setCreatingTask(false);
                    }}
                  />
                )}
                {task && !creatingTask ? <TaskSummary task={task} /> : null}
              </>
            )
          ) : null}

          {/* ------------------------------------------------ 3 models */}
          {step === 2 ? (
            models.isError && !models.data ? (
              <ErrorState compact error={models.error} onRetry={() => void models.refetch()} />
            ) : !models.data ? (
              <LoadingState variant="table" rows={3} />
            ) : models.data.items.length === 0 ? (
              <EmptyState compact title="No model configurations" description="Register at least one model before creating an evaluation." action={<Button asChild size="sm"><Link href="/models/new">Add model</Link></Button>} />
            ) : (
              <fieldset>
                <legend className="mb-2 text-xs font-medium">
                  Models to evaluate <span className="text-muted-foreground">({v.model_ids.length} selected, 1–20)</span>
                </legend>
                <ul className="divide-y divide-border rounded-md border border-border">
                  {models.data.items.map((m) => {
                    const errors = m.issues.filter((i) => i.level === "error");
                    const checked = v.model_ids.includes(m.id);
                    return (
                      <li key={m.id} className="flex items-start gap-3 px-3 py-2.5">
                        <Checkbox id={`model-${m.id}`} checked={checked} onCheckedChange={(c) => toggleModel(m.id, c === true)} className="mt-0.5" aria-describedby={`model-${m.id}-desc`} />
                        <div className="min-w-0 flex-1">
                          <label htmlFor={`model-${m.id}`} className="flex flex-wrap items-center gap-2 text-sm font-medium">
                            {m.name}
                            {m.is_mock ? <MockBadge /> : null}
                          </label>
                          <p id={`model-${m.id}-desc`} className="font-mono text-xs text-muted-foreground">
                            {m.provider} · {m.model_id} · T={m.params.temperature ?? "n/a"} · max {m.params.max_output_tokens} tokens
                          </p>
                          {errors.length ? (
                            <p className="mt-1 flex items-start gap-1.5 text-xs text-danger">
                              <StatusBadge status="ERROR" /> {errors.map((i) => i.message).join("; ")} — calls to this model are expected to fail and will be recorded as failed cells.
                            </p>
                          ) : null}
                        </div>
                      </li>
                    );
                  })}
                </ul>
                {e.model_ids?.message ? (
                  <p role="alert" className="mt-2 text-xs text-danger">
                    {e.model_ids.message}
                  </p>
                ) : null}
              </fieldset>
            )
          ) : null}

          {/* ------------------------------------------------ 4 settings */}
          {step === 3 ? (
            <>
              <Field label="Run name" error={e.name?.message} hint="Optional. Defaults to “<task> · <dataset> v<version>”.">
                <Input autoComplete="off" {...register("name")} />
              </Field>
              <div className="grid gap-4 sm:grid-cols-3">
                <Field label="Seed" required error={e.seed?.message} hint="Recorded in the manifest; used for sampling and bootstraps.">
                  <Input inputMode="numeric" className="font-mono" {...register("seed")} />
                </Field>
                <Field label="Concurrency" error={e.concurrency?.message} hint="Parallel cells. Empty = server default (capped by the server).">
                  <Input inputMode="numeric" className="font-mono" {...register("concurrency")} />
                </Field>
                <Field label="Per-sample retries" required error={e.max_sample_retries?.message} hint="0 – 5 extra attempts for a failed cell.">
                  <Input inputMode="numeric" className="font-mono" {...register("max_sample_retries")} />
                </Field>
              </div>
              <div className="grid gap-4 sm:grid-cols-3">
                <Field label="Cost budget (USD)" error={e.max_cost_usd?.message} hint="Stop scheduling new cells once exceeded. Empty = no limit.">
                  <Input inputMode="decimal" className="font-mono" {...register("max_cost_usd")} />
                </Field>
                <Field label="Token budget" error={e.max_total_tokens?.message} hint="Total input + output tokens. Empty = no limit.">
                  <Input inputMode="numeric" className="font-mono" {...register("max_total_tokens")} />
                </Field>
                <Field label="Sample limit" error={e.sample_limit?.message} hint={version ? `Evaluate only the first N of ${version.sample_count} samples. Empty = all.` : "Evaluate only the first N samples."}>
                  <Input inputMode="numeric" className="font-mono" {...register("sample_limit")} />
                </Field>
              </div>
              <p className="text-xs text-muted-foreground">When a budget is exhausted the run ends as “Partially completed”; cells that never ran are reported as skipped, not as failures or zeros.</p>

              <div className="space-y-3 border-t border-border pt-4">
                <Field label="Baseline run (optional)" hint="Compare this run against an earlier run on their shared samples and evaluate regression thresholds (useful as a CI gate).">
                  <Select
                    {...register("baseline_run_id", {
                      onChange: (ev: React.ChangeEvent<HTMLSelectElement>) => {
                        if (!ev.target.value) thresholds.replace([]);
                      },
                    })}
                  >
                    <option value="">No baseline</option>
                    {(runs.data?.items ?? [])
                      .filter((r) => ["COMPLETED", "PARTIALLY_COMPLETED"].includes(r.status))
                      .map((r) => (
                        <option key={r.id} value={r.id}>
                          {r.name} · {r.id.slice(0, 8)} · {r.status.toLowerCase().replace(/_/g, " ")}
                        </option>
                      ))}
                  </Select>
                </Field>
                {v.baseline_run_id ? (
                  <div className="space-y-2">
                    <div className="flex items-center justify-between">
                      <p className="text-xs font-medium">Regression thresholds</p>
                      <Button variant="secondary" size="sm" disabled={metricKeys.length === 0} title={metricKeys.length === 0 ? "Choose a task first" : undefined} onClick={() => thresholds.append({ metric: metricKeys[0] ?? "", max_drop: "0.05", min_value: "" })}>
                        <Plus /> Add threshold
                      </Button>
                    </div>
                    {thresholds.fields.length === 0 ? <p className="text-xs text-muted-foreground">No thresholds: the comparison is still computed, but the gate has nothing to check.</p> : null}
                    {thresholds.fields.map((f, i) => (
                      <div key={f.id} className="grid items-start gap-3 sm:grid-cols-[minmax(0,1fr)_9rem_9rem_auto]">
                        <Field label="Metric" error={e.thresholds?.[i]?.metric?.message}>
                          <Select {...register(`thresholds.${i}.metric`)}>
                            {metricKeys.map((k) => (
                              <option key={k} value={k}>
                                {k}
                              </option>
                            ))}
                          </Select>
                        </Field>
                        <Field label="Max drop" error={e.thresholds?.[i]?.max_drop?.message} hint="Absolute worsening allowed.">
                          <Input inputMode="decimal" className="font-mono" {...register(`thresholds.${i}.max_drop`)} />
                        </Field>
                        <Field label="Min value" error={e.thresholds?.[i]?.min_value?.message} hint="Absolute floor.">
                          <Input inputMode="decimal" className="font-mono" {...register(`thresholds.${i}.min_value`)} />
                        </Field>
                        <Button variant="ghost" size="icon" className="sm:mt-6" aria-label={`Remove threshold ${i + 1}`} onClick={() => thresholds.remove(i)}>
                          <Trash2 />
                        </Button>
                      </div>
                    ))}
                  </div>
                ) : null}
              </div>
            </>
          ) : null}

          {/* ------------------------------------------------ 5 review */}
          {step === 4 ? (
            <div className="space-y-4" data-testid="wizard-review">
              {selectedModels.some((m) => m.is_mock) ? (
                <Alert tone="warning" title="This run includes mock models">
                  Results of mock models are synthetic and will be badged “Mock” everywhere.
                </Alert>
              ) : null}
              <KeyValue
                columns={3}
                items={[
                  { label: "Run name", value: v.name.trim() || <span className="text-muted-foreground">default: {task?.name ?? "task"} · {dataset.data?.name ?? "dataset"} v{versionNumber}</span> },
                  {
                    label: "Dataset",
                    value: (
                      <span className="flex flex-wrap items-center gap-1.5">
                        {dataset.data?.name ?? "n/a"} <span className="font-mono text-xs">v{versionNumber}{v.dataset_version ? "" : " (latest)"}</span>
                        {dataset.data?.is_synthetic ? <SyntheticBadge /> : null}
                      </span>
                    ),
                  },
                  { label: "Dataset fingerprint", value: <Mono value={version?.fingerprint} truncate={14} /> },
                  { label: "Task", value: task ? `${task.name} (v${task.version})` : "n/a" },
                  { label: "Scorers", value: <span className="font-mono text-xs">{metricKeys.join(", ") || "n/a"}</span> },
                  {
                    label: "Models",
                    value: (
                      <span className="flex flex-wrap gap-1.5">
                        {selectedModels.map((m) => (
                          <span key={m.id} className="inline-flex items-center gap-1 font-mono text-xs">
                            {m.name}
                            {m.is_mock ? <MockBadge /> : null}
                          </span>
                        ))}
                      </span>
                    ),
                  },
                  { label: "Cells (models × samples)", value: <span className="font-mono tabular">{cells !== null ? `${selectedModels.length} × ${nSamples} = ${cells}` : "n/a"}</span> },
                  { label: "Seed / concurrency / retries", value: <span className="font-mono">{v.seed} / {v.concurrency || "server default"} / {v.max_sample_retries}</span> },
                  { label: "Budgets", value: <span className="font-mono text-xs">cost: {v.max_cost_usd ? `$${v.max_cost_usd}` : "no limit"} · tokens: {v.max_total_tokens || "no limit"}</span> },
                  { label: "Baseline", value: baseline ? `${baseline.name} (${baseline.id.slice(0, 8)})` : "none" },
                  { label: "Regression thresholds", value: v.baseline_run_id && v.thresholds.length ? <span className="font-mono text-xs">{v.thresholds.map((t) => `${t.metric}${t.max_drop ? ` drop≤${t.max_drop}` : ""}${t.min_value ? ` min≥${t.min_value}` : ""}`).join("; ")}</span> : "none" },
                  { label: "Idempotency-Key", value: <Mono value={idempotencyKey} truncate={18} /> },
                ]}
              />
              {create.error ? (
                <Alert tone="danger" title="The run could not be created">
                  {errorMessage(create.error)}
                  {create.error.detailLines.length ? (
                    <ul className="mt-1 list-disc pl-4">
                      {create.error.detailLines.map((l, i) => (
                        <li key={i}>{l}</li>
                      ))}
                    </ul>
                  ) : null}
                </Alert>
              ) : null}
            </div>
          ) : null}

          <div className="flex items-center gap-2 border-t border-border pt-4">
            <Button variant="secondary" disabled={step === 0} onClick={() => setStep((s) => Math.max(0, s - 1))}>
              <ArrowLeft /> Back
            </Button>
            {step < STEPS.length - 1 ? (
              <Button onClick={() => void next()} disabled={step === 1 && creatingTask} title={step === 1 && creatingTask ? "Finish or cancel creating the task first" : undefined} data-testid="wizard-next">
                Next <ArrowRight />
              </Button>
            ) : (
              <Button onClick={() => void submit()} disabled={create.isPending} data-testid="wizard-create">
                {create.isPending ? <Loader className="animate-spin" /> : <Play />} Create and queue run
              </Button>
            )}
            {step === STEPS.length - 1 && !formState.isValid ? <Badge variant="danger">Some earlier steps have errors</Badge> : null}
          </div>
        </CardContent>
      </Card>
    </div>
  );
}

export function RunWizardPage() {
  return (
    <>
      <PageHeader title="New evaluation" breadcrumbs={[{ label: "Evaluation Runs", href: "/runs" }, { label: "New" }]} description="Evaluate one or more models on a dataset version. Every choice is stored in the run's configuration snapshot." />
      <ProjectScope>{(projectId) => <Wizard key={projectId} projectId={projectId} />}</ProjectScope>
    </>
  );
}
