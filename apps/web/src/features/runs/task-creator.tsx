"use client";

import { zodResolver } from "@hookform/resolvers/zod";
import { Loader, Plus, Trash2 } from "lucide-react";
import * as React from "react";
import { useFieldArray, useForm, useWatch } from "react-hook-form";
import { z } from "zod";

import { MetricKindBadge, MockBadge } from "@/components/shared/provenance";
import { ErrorState, LoadingState } from "@/components/shared/states";
import { Alert } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Field } from "@/components/ui/form";
import { Input, Select, Textarea } from "@/components/ui/input";
import { api, errorMessage } from "@/lib/api/client";
import { useApiMutation, useModels, useScorers } from "@/lib/api/hooks";
import type { EvaluationTask } from "@/lib/api/types";
import { jsonObjectField, numberField, parseJsonObject, toNumber } from "@/lib/form";

const schema = z
  .object({
    name: z.string().trim().min(1, "Task name is required").max(200),
    description: z.string(),
    prompt_template: z.string().refine((v) => v.trim() !== "", "Prompt template is required"),
    scorers: z
      .array(
        z.object({
          name: z.string().min(1),
          weight: numberField({ min: 0, required: true, label: "Weight" }),
          alias: z.string().trim().refine((v) => v === "" || /^[A-Za-z0-9_.-]+$/.test(v), "Letters, digits, _ . - only"),
          params: jsonObjectField(),
        }),
      )
      .min(1, "Add at least one scorer"),
    judge_model_config_id: z.string(),
    pass_threshold: numberField({ min: 0, max: 1, required: true, label: "Pass threshold" }),
    primary_metric: z.string(),
  })
  .superRefine((v, ctx) => {
    const keys = v.scorers.map((s) => s.alias || s.name);
    keys.forEach((k, i) => {
      if (keys.indexOf(k) !== i) ctx.addIssue({ code: "custom", path: ["scorers", i, "alias"], message: `Metric key "${k}" is used twice; give one of them an alias` });
    });
    if (v.primary_metric && !keys.includes(v.primary_metric)) ctx.addIssue({ code: "custom", path: ["primary_metric"], message: "Choose one of the scorer keys" });
  });
type FormValues = z.infer<typeof schema>;

/** Inline form that creates a versioned evaluation task (POST /tasks) and hands it back to the wizard. */
export function TaskCreator({ projectId, onCreated, onCancel }: { projectId: string; onCreated: (t: EvaluationTask) => void; onCancel: () => void }) {
  const scorers = useScorers();
  const models = useModels(projectId);
  const form = useForm<FormValues>({
    resolver: zodResolver(schema),
    defaultValues: { name: "", description: "", prompt_template: "{input}", scorers: [], judge_model_config_id: "", pass_threshold: "0.5", primary_metric: "" },
  });
  const list = useFieldArray({ control: form.control, name: "scorers" });
  const watched = useWatch({ control: form.control, name: "scorers" }) ?? [];
  const e = form.formState.errors;
  const [pick, setPick] = React.useState("");

  const meta = React.useMemo(() => new Map((scorers.data ?? []).map((s) => [s.name, s])), [scorers.data]);
  const needsJudge = watched.some((s) => meta.get(s.name)?.kind === "model_based");
  const keys = watched.map((s) => s.alias || s.name);

  const create = useApiMutation(
    (v: FormValues) =>
      api<EvaluationTask>("/tasks", {
        method: "POST",
        body: {
          project_id: projectId,
          name: v.name.trim(),
          description: v.description,
          prompt_template: v.prompt_template,
          scorers: v.scorers.map((s) => ({ name: s.name, weight: toNumber(s.weight, 1), alias: s.alias || null, params: parseJsonObject(s.params) ?? {} })),
          pass_threshold: toNumber(v.pass_threshold, 0.5),
          primary_metric: v.primary_metric || null,
          judge_model_config_id: v.judge_model_config_id || null,
        },
      }),
    { invalidate: [["tasks"]], toastError: false, successMessage: (t) => `Task "${t.name}" v${t.version} created`, onSuccess: onCreated },
  );

  if (scorers.isError && !scorers.data) return <ErrorState compact error={scorers.error} onRetry={() => void scorers.refetch()} title="Could not load scorers" />;
  if (!scorers.data) return <LoadingState variant="form" rows={4} />;

  return (
    <form
      noValidate
      aria-label="Create evaluation task"
      className="space-y-4 rounded-lg border border-border bg-surface-2/40 p-4"
      onSubmit={(ev) => {
        ev.stopPropagation();
        void form.handleSubmit((v) => {
          if (needsJudge && !v.judge_model_config_id) {
            form.setError("judge_model_config_id", { message: "Model-based scorers need a judge model" });
            return;
          }
          create.mutate(v);
        })(ev);
      }}
    >
      <div className="grid gap-4 sm:grid-cols-2">
        <Field label="Task name" required error={e.name?.message} hint="Re-using an existing name creates its next version; old versions stay intact.">
          <Input autoComplete="off" {...form.register("name")} />
        </Field>
        <Field label="Description" error={e.description?.message}>
          <Input autoComplete="off" {...form.register("description")} />
        </Field>
      </div>
      <Field
        label="Prompt template"
        required
        error={e.prompt_template?.message}
        hint={
          <>
            Placeholders: <code className="font-mono">{"{input}"}</code> (sample input) and <code className="font-mono">{"{context}"}</code> (joined context documents).
          </>
        }
      >
        <Textarea rows={3} spellCheck={false} className="font-mono text-[13px]" {...form.register("prompt_template")} />
      </Field>

      <div className="space-y-2">
        <div className="flex flex-wrap items-end gap-2">
          <Field label="Add scorer" className="min-w-64 flex-1">
            <Select value={pick} onChange={(ev) => setPick(ev.target.value)} data-testid="scorer-pick">
              <option value="">Select a scorer…</option>
              <optgroup label="Deterministic">
                {scorers.data.filter((s) => s.kind === "deterministic").map((s) => (
                  <option key={s.name} value={s.name}>
                    {s.name}
                  </option>
                ))}
              </optgroup>
              <optgroup label="Model-based (LLM judge estimates)">
                {scorers.data.filter((s) => s.kind === "model_based").map((s) => (
                  <option key={s.name} value={s.name}>
                    {s.name}
                  </option>
                ))}
              </optgroup>
            </Select>
          </Field>
          <Button
            variant="secondary"
            disabled={!pick}
            onClick={() => {
              list.append({ name: pick, weight: "1", alias: "", params: "" });
              setPick("");
            }}
          >
            <Plus /> Add
          </Button>
        </div>
        {pick && meta.get(pick) ? <p className="text-xs text-muted-foreground">{meta.get(pick)?.description}</p> : null}
        {typeof e.scorers?.message === "string" || e.scorers?.root?.message ? (
          <p role="alert" className="text-xs text-danger">
            {e.scorers?.message ?? e.scorers?.root?.message}
          </p>
        ) : null}
        <ul className="space-y-2" aria-label="Selected scorers">
          {list.fields.map((f, i) => {
            const m = meta.get(f.name);
            const paramNames = Object.entries(m?.params ?? {});
            return (
              <li key={f.id} className="rounded-md border border-border bg-surface p-3">
                <div className="flex flex-wrap items-center gap-2">
                  <code className="font-mono text-sm font-medium">{f.name}</code>
                  <MetricKindBadge kind={m?.kind} />
                  {m && !m.normalized ? <Badge variant="outline">not normalized · excluded from composite</Badge> : null}
                  {m?.requires.length ? <span className="text-xs text-muted-foreground">requires: {m.requires.join(", ")}</span> : null}
                  <Button variant="ghost" size="icon-sm" className="ml-auto" aria-label={`Remove scorer ${f.name}`} onClick={() => list.remove(i)}>
                    <Trash2 />
                  </Button>
                </div>
                <p className="mt-1 text-xs text-muted-foreground">{m?.description}</p>
                <div className="mt-3 grid gap-3 sm:grid-cols-[7rem_10rem_minmax(0,1fr)]">
                  <Field label="Weight" error={e.scorers?.[i]?.weight?.message} hint="In the composite score.">
                    <Input inputMode="decimal" className="font-mono" {...form.register(`scorers.${i}.weight`)} />
                  </Field>
                  <Field label="Alias" error={e.scorers?.[i]?.alias?.message} hint="Metric key override.">
                    <Input className="font-mono" autoComplete="off" {...form.register(`scorers.${i}.alias`)} />
                  </Field>
                  <Field
                    label="Parameters (JSON object)"
                    error={e.scorers?.[i]?.params?.message}
                    hint={
                      paramNames.length ? (
                        <span>
                          {paramNames.map(([k, d]) => (
                            <span key={k} className="block">
                              <code className="font-mono">{k}</code>: {d}
                            </span>
                          ))}
                        </span>
                      ) : (
                        "This scorer has no parameters."
                      )
                    }
                  >
                    <Textarea rows={2} spellCheck={false} className="font-mono text-xs" placeholder="{}" {...form.register(`scorers.${i}.params`)} />
                  </Field>
                </div>
              </li>
            );
          })}
        </ul>
      </div>

      <div className="grid gap-4 sm:grid-cols-3">
        <Field label="Judge model" required={needsJudge} error={e.judge_model_config_id?.message} hint={needsJudge ? "Used by the model-based scorers. Its scores are estimates." : "Only needed for model-based scorers."}>
          <Select {...form.register("judge_model_config_id")}>
            <option value="">{needsJudge ? "Select a judge model…" : "None"}</option>
            {(models.data?.items ?? []).map((m) => (
              <option key={m.id} value={m.id}>
                {m.name}
                {m.is_mock ? " (mock)" : ""}
              </option>
            ))}
          </Select>
        </Field>
        <Field label="Pass threshold" required error={e.pass_threshold?.message} hint="0 – 1. A sample passes when its primary metric reaches this value.">
          <Input inputMode="decimal" className="font-mono" {...form.register("pass_threshold")} />
        </Field>
        <Field label="Primary metric" error={e.primary_metric?.message} hint="Decides pass / fail per sample. Defaults to the first scorer.">
          <Select {...form.register("primary_metric")}>
            <option value="">Default (first scorer)</option>
            {Array.from(new Set(keys)).map((k) => (
              <option key={k} value={k}>
                {k}
              </option>
            ))}
          </Select>
        </Field>
      </div>
      {needsJudge && models.data?.items.find((m) => m.id === form.getValues("judge_model_config_id"))?.is_mock ? (
        <p className="flex items-center gap-1.5 text-xs text-muted-foreground">
          <MockBadge what="judge" /> The selected judge is a mock: its scores only demonstrate the pipeline.
        </p>
      ) : null}

      {create.error ? (
        <Alert tone="danger" title="The task was rejected">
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
      <div className="flex gap-2">
        <Button type="submit" disabled={create.isPending}>
          {create.isPending ? <Loader className="animate-spin" /> : null} Create task
        </Button>
        <Button variant="secondary" onClick={onCancel}>
          Cancel
        </Button>
      </div>
    </form>
  );
}
