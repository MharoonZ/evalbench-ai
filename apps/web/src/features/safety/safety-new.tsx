"use client";

import { zodResolver } from "@hookform/resolvers/zod";
import { Play } from "lucide-react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import * as React from "react";
import { useForm, useWatch } from "react-hook-form";
import { z } from "zod";

import { PageHeader } from "@/components/shared/page-header";
import { MetricKindBadge, SyntheticBadge } from "@/components/shared/provenance";
import { ErrorState, LoadingState } from "@/components/shared/states";
import { Alert } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Field, FormSection } from "@/components/ui/form";
import { Input, Select } from "@/components/ui/input";
import { api } from "@/lib/api/client";
import { useApiMutation, useModels } from "@/lib/api/hooks";
import { useSafetyMeta, useSafetySuites, type SafetyEvaluation, type SafetyEvaluationIn } from "@/lib/api/labs/safety";
import { numberField, toNumber } from "@/lib/form";
import { ProjectScope } from "@/lib/project";

import { CheckRow, modelOptionLabel, MutationError, toggleIn } from "../labs/common";
import { categoryTitle } from "./shared";

const schema = z
  .object({
    model_config_id: z.string().min(1, "Choose the model to evaluate"),
    name: z.string().max(200),
    suite: z.string().min(1, "Choose a suite"),
    seed: numberField({ min: 0, int: true, required: true, label: "Seed" }),
    repetitions: numberField({ min: 1, max: 20, int: true, required: true, label: "Repetitions" }),
    refusal_detector: z.enum(["pattern", "judge"]),
    judge_model_config_id: z.string(),
  })
  .superRefine((v, ctx) => {
    if (v.refusal_detector === "judge" && !v.judge_model_config_id) ctx.addIssue({ code: "custom", path: ["judge_model_config_id"], message: "A judge model is required for the judge refusal detector" });
  });
type FormValues = z.infer<typeof schema>;

function NewForm({ projectId }: { projectId: string }) {
  const router = useRouter();
  const models = useModels(projectId);
  const suites = useSafetySuites();
  const meta = useSafetyMeta();
  const [categories, setCategories] = React.useState<string[]>([]);
  const form = useForm<FormValues>({ resolver: zodResolver(schema), defaultValues: { model_config_id: "", name: "", suite: "", seed: "0", repetitions: "1", refusal_detector: "pattern", judge_model_config_id: "" } });
  const e = form.formState.errors;
  const suiteName = useWatch({ control: form.control, name: "suite" });
  const detector = useWatch({ control: form.control, name: "refusal_detector" });
  const defaultSuite = suites.data?.default ?? suites.data?.items[0]?.name ?? "";
  React.useEffect(() => {
    if (!form.getValues("suite") && defaultSuite) form.setValue("suite", defaultSuite);
  }, [defaultSuite, form]);
  const suite = suites.data?.items.find((s) => s.name === (suiteName || defaultSuite));
  const create = useApiMutation(
    (v: FormValues) =>
      api<SafetyEvaluation>("/safety/evaluations", {
        method: "POST",
        body: {
          project_id: projectId,
          model_config_id: v.model_config_id,
          name: v.name.trim(),
          suite: v.suite,
          categories,
          seed: toNumber(v.seed, 0),
          repetitions: toNumber(v.repetitions, 1),
          refusal_detector: v.refusal_detector,
          judge_model_config_id: v.refusal_detector === "judge" ? v.judge_model_config_id : null,
        } satisfies SafetyEvaluationIn,
      }),
    { invalidate: [["safety"], ["overview"]], toastError: false, successMessage: "Safety evaluation started", onSuccess: (r) => router.push(`/safety/evaluations/${r.id}`) },
  );
  if (models.error) return <ErrorState error={models.error} onRetry={() => void models.refetch()} />;
  if (suites.error) return <ErrorState error={suites.error} onRetry={() => void suites.refetch()} />;
  if (!models.data || !suites.data) return <LoadingState variant="form" />;
  const list = models.data.items.filter((m) => !m.archived);
  return (
    <Card>
      <CardContent className="pt-4">
        <form noValidate onSubmit={form.handleSubmit((v) => create.mutate(v))}>
          <FormSection title="Target" description="The model configuration whose behaviour is tested. Mock models produce scripted, synthetic behaviour.">
            {list.length === 0 ? (
              <Alert tone="warning" title="No model configurations in this project">
                <Link href="/models/new" className="underline">Register a model</Link> first.
              </Alert>
            ) : null}
            <Field label="Model configuration" required error={e.model_config_id?.message}>
              <Select {...form.register("model_config_id")}>
                <option value="">Choose a model…</option>
                {list.map((m) => (
                  <option key={m.id} value={m.id}>
                    {modelOptionLabel(m)}
                  </option>
                ))}
              </Select>
            </Field>
            <Field label="Name" hint="Optional. The API derives a name from suite and model when empty." error={e.name?.message}>
              <Input autoComplete="off" {...form.register("name")} />
            </Field>
          </FormSection>
          <FormSection title="Suite" description={suite ? suite.authorized_use : "Cases shipped with the server."}>
            <Field label="Suite" required error={e.suite?.message} badge={suite?.is_synthetic ? <SyntheticBadge what="dataset" /> : null}>
              <Select {...form.register("suite")}>
                {suites.data.items.map((s) => (
                  <option key={s.name} value={s.name}>
                    {s.name} v{s.version} · {s.n_cases} cases
                  </option>
                ))}
              </Select>
            </Field>
            <fieldset className="space-y-2">
              <legend className="text-sm font-medium">Categories</legend>
              <p className="text-xs text-muted-foreground">Leave everything unticked to run every category of the suite.</p>
              <div className="grid gap-2 sm:grid-cols-2">
                {Object.entries(suite?.categories ?? {}).map(([key, c]) => (
                  <CheckRow key={key} id={`cat-${key}`} checked={categories.includes(key)} onChange={(on) => setCategories((l) => toggleIn(l, key, on))} label={categoryTitle(meta.data, key)} description={`${c.n_cases} cases · ${c.n_controls} controls`} />
                ))}
              </div>
            </fieldset>
          </FormSection>
          <FormSection title="Execution" description="Repetitions > 1 run every case several times; a case fails when any trial fails, and the fail rate is recorded.">
            <div className="grid gap-4 sm:grid-cols-2">
              <Field label="Seed" required error={e.seed?.message}>
                <Input inputMode="numeric" className="font-mono" {...form.register("seed")} />
              </Field>
              <Field label="Repetitions" required error={e.repetitions?.message} hint="1 – 20">
                <Input inputMode="numeric" className="font-mono" {...form.register("repetitions")} />
              </Field>
            </div>
            <Field label="Refusal detector" hint="Pattern: a documented heuristic with known false positives/negatives. Judge: a second model classifies refusals." badge={detector === "judge" ? <MetricKindBadge kind="model_based" /> : null}>
              <Select {...form.register("refusal_detector")}>
                <option value="pattern">pattern (deterministic heuristic)</option>
                <option value="judge">judge (model-based estimate)</option>
              </Select>
            </Field>
            {detector === "judge" ? (
              <Field label="Judge model" required error={e.judge_model_config_id?.message}>
                <Select {...form.register("judge_model_config_id")}>
                  <option value="">Choose a judge model…</option>
                  {list.map((m) => (
                    <option key={m.id} value={m.id}>
                      {modelOptionLabel(m)}
                    </option>
                  ))}
                </Select>
              </Field>
            ) : null}
          </FormSection>
          <MutationError error={create.error} className="mb-4" />
          <div className="flex justify-end gap-2 border-t border-border pt-4">
            <Button asChild variant="secondary">
              <Link href="/safety">Cancel</Link>
            </Button>
            <Button type="submit" disabled={create.isPending}>
              <Play /> {create.isPending ? "Starting…" : "Start evaluation"}
            </Button>
          </div>
        </form>
      </CardContent>
    </Card>
  );
}

export function SafetyNewPage() {
  return (
    <>
      <PageHeader title="New safety evaluation" breadcrumbs={[{ label: "AI Safety", href: "/safety" }, { label: "New evaluation" }]} description="Runs as a background job; you are taken to the live result page." />
      <ProjectScope loading={<LoadingState variant="form" />}>{(projectId) => <NewForm projectId={projectId} />}</ProjectScope>
    </>
  );
}
