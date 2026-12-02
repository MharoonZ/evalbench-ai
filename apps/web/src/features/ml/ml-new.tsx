"use client";

import { zodResolver } from "@hookform/resolvers/zod";
import { Play } from "lucide-react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import * as React from "react";
import { useForm, useWatch } from "react-hook-form";
import { z } from "zod";

import { PageHeader } from "@/components/shared/page-header";
import { SyntheticBadge } from "@/components/shared/provenance";
import { ErrorState, LoadingState } from "@/components/shared/states";
import { Alert } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Field, FormSection } from "@/components/ui/form";
import { Input, Select, Textarea } from "@/components/ui/input";
import { api } from "@/lib/api/client";
import { useApiMutation } from "@/lib/api/hooks";
import { useMlAlgorithms, useMlDatasets, type MlAlgorithm, type MlAlgorithmSpecIn, type MlExperiment } from "@/lib/api/labs/ml";
import { numberField, parseJsonObject, toNumber } from "@/lib/form";
import { ProjectScope } from "@/lib/project";

import { CheckRow, MutationError } from "../labs/common";

const schema = z.object({
  name: z.string().trim().min(1, "Name is required").max(200),
  dataset: z.string().min(1, "Choose a dataset"),
  seed: numberField({ min: 0, int: true, required: true, label: "Seed" }),
  test_size: numberField({ gt: 0, max: 0.5, required: true, label: "Test fraction" }),
  val_size: numberField({ min: 0, max: 0.5, required: true, label: "Validation fraction" }),
  stratify: z.boolean(),
  folds: numberField({ min: 0, max: 20, int: true, required: true, label: "CV folds" }),
  n_resamples: numberField({ min: 50, max: 5000, int: true, required: true, label: "Bootstrap resamples" }),
  learning_curve: z.boolean(),
  permutation_importance: z.boolean(),
  error_slices: z.boolean(),
});
type FormValues = z.infer<typeof schema>;

interface AlgoState {
  on: boolean;
  /** hyperparameter name → raw text (JSON literal or bare string); "" = server default */
  params: Record<string, string>;
  search: "none" | "grid" | "random";
  grid: string;
  n_iter: string;
}

function parseValue(raw: string): unknown {
  try {
    return JSON.parse(raw);
  } catch {
    return raw;
  }
}

function AlgorithmCard({ algo, state, onChange, error }: { algo: MlAlgorithm; state: AlgoState; onChange: (s: AlgoState) => void; error?: string }) {
  const hasGrid = Object.keys(algo.default_search_grid).length > 0;
  return (
    <div className="rounded-lg border border-border p-3" data-testid={`algo-${algo.name}`}>
      <CheckRow
        id={`algo-${algo.name}`}
        checked={state.on}
        disabled={!algo.available}
        onChange={(on) => onChange({ ...state, on })}
        label={<span className="font-medium">{algo.display_name}</span>}
        badges={
          <>
            <Badge variant="outline">{algo.family}</Badge>
            {algo.available ? null : <Badge variant="warning">unavailable</Badge>}
          </>
        }
        description={algo.available ? algo.description : (algo.unavailable_reason ?? "Not available on this server.")}
      />
      {state.on ? (
        <div className="mt-3 space-y-3 border-t border-border pt-3">
          {algo.hyperparameters.length ? (
            <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-3">
              {algo.hyperparameters.map((h) => (
                <Field key={h.name} label={<span className="font-mono text-xs">{h.name}</span>} hint={`${h.description}${h.low !== null || h.high !== null ? ` Range ${h.low ?? "−∞"} … ${h.high ?? "∞"}.` : ""}`}>
                  {h.choices ? (
                    <Select value={state.params[h.name] ?? ""} onChange={(e) => onChange({ ...state, params: { ...state.params, [h.name]: e.target.value } })}>
                      <option value="">default ({JSON.stringify(h.default)})</option>
                      {h.choices.map((c) => (
                        <option key={JSON.stringify(c)} value={JSON.stringify(c)}>
                          {JSON.stringify(c)}
                        </option>
                      ))}
                    </Select>
                  ) : (
                    <Input className="font-mono" autoComplete="off" placeholder={`default: ${JSON.stringify(h.default)}`} value={state.params[h.name] ?? ""} onChange={(e) => onChange({ ...state, params: { ...state.params, [h.name]: e.target.value } })} />
                  )}
                </Field>
              ))}
            </div>
          ) : null}
          <div className="grid gap-3 sm:grid-cols-[12rem_minmax(0,1fr)]">
            <Field label="Hyperparameter search">
              <Select value={state.search} onChange={(e) => onChange({ ...state, search: e.target.value as AlgoState["search"] })}>
                <option value="none">none (fixed params)</option>
                <option value="grid">grid search</option>
                <option value="random">random search</option>
              </Select>
            </Field>
            {state.search !== "none" ? (
              <div className="grid gap-3 sm:grid-cols-[minmax(0,1fr)_8rem]">
                <Field label="Parameter grid (JSON)" error={error} hint={hasGrid ? `Empty = the algorithm's default grid ${JSON.stringify(algo.default_search_grid)}.` : "This algorithm has no default grid; a grid is required."}>
                  <Textarea rows={2} className="font-mono text-xs" value={state.grid} onChange={(e) => onChange({ ...state, grid: e.target.value })} placeholder='{"C": [0.1, 1, 10]}' />
                </Field>
                {state.search === "random" ? (
                  <Field label="Iterations">
                    <Input inputMode="numeric" className="font-mono" value={state.n_iter} onChange={(e) => onChange({ ...state, n_iter: e.target.value })} />
                  </Field>
                ) : null}
              </div>
            ) : null}
          </div>
        </div>
      ) : null}
    </div>
  );
}

function NewForm({ projectId }: { projectId: string }) {
  const router = useRouter();
  const datasets = useMlDatasets(projectId);
  const algorithms = useMlAlgorithms();
  const [algos, setAlgos] = React.useState<Record<string, AlgoState>>({});
  const [algoError, setAlgoError] = React.useState<{ general?: string; byName: Record<string, string> }>({ byName: {} });
  const form = useForm<FormValues>({
    resolver: zodResolver(schema),
    defaultValues: { name: "", dataset: "", seed: "0", test_size: "0.2", val_size: "0.2", stratify: true, folds: "5", n_resamples: "1000", learning_curve: true, permutation_importance: true, error_slices: true },
  });
  const e = form.formState.errors;
  const datasetId = useWatch({ control: form.control, name: "dataset" });
  const flags = useWatch({ control: form.control, name: ["stratify", "learning_curve", "permutation_importance", "error_slices"] });
  const dataset = datasets.data?.items.find((d) => d.id === datasetId);
  const candidates = (algorithms.data?.items ?? []).filter((a) => !dataset || a.task_types.includes(dataset.task_type));
  const stateOf = (name: string): AlgoState => algos[name] ?? { on: false, params: {}, search: "none", grid: "", n_iter: "10" };

  const create = useApiMutation((body: unknown) => api<{ group_id: string; experiments: MlExperiment[] }>("/ml/experiments", { method: "POST", body }), {
    invalidate: [["ml"], ["overview"]],
    toastError: false,
    successMessage: (r) => `${r.experiments.length} experiment(s) queued`,
    onSuccess: (r) => router.push(`/ml/groups/${r.group_id}`),
  });

  const submit = (v: FormValues) => {
    const chosen = candidates.filter((a) => stateOf(a.name).on);
    const byName: Record<string, string> = {};
    const specs: MlAlgorithmSpecIn[] = chosen.map((a) => {
      const s = stateOf(a.name);
      const params = Object.fromEntries(Object.entries(s.params).filter(([, raw]) => raw.trim() !== "").map(([k, raw]) => [k, parseValue(raw.trim())]));
      const grid = s.search === "none" ? {} : s.grid.trim() ? parseJsonObject(s.grid) : {};
      if (grid === null) byName[a.name] = "The grid must be a JSON object of lists.";
      else if (s.search !== "none" && !s.grid.trim() && Object.keys(a.default_search_grid).length === 0) byName[a.name] = "A parameter grid is required for this algorithm.";
      return { algorithm: a.name, params, search: { method: s.search, param_grid: grid ?? {}, n_iter: toNumber(s.n_iter, 10), use_default_grid: s.search !== "none" && !s.grid.trim() } };
    });
    const general = chosen.length === 0 ? "Select at least one algorithm." : undefined;
    setAlgoError({ general, byName });
    if (general || Object.keys(byName).length || !dataset) return;
    create.mutate({
      project_id: projectId,
      name: v.name.trim(),
      dataset: dataset.kind === "custom" ? { artifact_id: dataset.artifact_id ?? dataset.id } : { name: dataset.name },
      seed: toNumber(v.seed, 0),
      split: { test_size: toNumber(v.test_size, 0.2), val_size: toNumber(v.val_size, 0.2), stratify: v.stratify },
      cv: { folds: toNumber(v.folds, 5) },
      bootstrap: { n_resamples: toNumber(v.n_resamples, 1000) },
      diagnostics: { learning_curve: v.learning_curve, permutation_importance: v.permutation_importance, error_slices: v.error_slices },
      experiments: specs,
    });
  };

  if (datasets.error) return <ErrorState error={datasets.error} onRetry={() => void datasets.refetch()} />;
  if (algorithms.error) return <ErrorState error={algorithms.error} onRetry={() => void algorithms.refetch()} />;
  if (!datasets.data || !algorithms.data) return <LoadingState variant="form" />;
  const toggle = (name: "stratify" | "learning_curve" | "permutation_importance" | "error_slices", i: number, label: string, description: string) => (
    <CheckRow id={`f-${name}`} checked={flags[i]} onChange={(on) => form.setValue(name, on)} label={label} description={description} />
  );
  return (
    <Card>
      <CardContent className="pt-4">
        <form noValidate onSubmit={form.handleSubmit(submit)}>
          <FormSection title="Group" description="All selected algorithms share the dataset, seed, split and CV folds, which is what makes paired comparisons valid.">
            <Field label="Name" required error={e.name?.message}>
              <Input autoComplete="off" {...form.register("name")} />
            </Field>
            <Field label="Dataset" required error={e.dataset?.message} badge={dataset?.is_synthetic ? <SyntheticBadge /> : null} hint={dataset ? `${dataset.task_type} · ${dataset.n_rows} rows · ${dataset.n_features} features · target ${dataset.target ?? "none"}` : "Bundled datasets and CSV uploads of this project."}>
              <Select {...form.register("dataset")}>
                <option value="">Choose a dataset…</option>
                {datasets.data.items.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.display_name} ({d.task_type}{d.kind === "custom" ? ", uploaded" : ""})
                  </option>
                ))}
              </Select>
            </Field>
            <Field label="Seed" required error={e.seed?.message}>
              <Input inputMode="numeric" className="max-w-40 font-mono" {...form.register("seed")} />
            </Field>
          </FormSection>
          <FormSection title="Split and validation" description="The test set is held out once and never used for model selection. Set folds to 0 to skip cross-validation.">
            <div className="grid gap-4 sm:grid-cols-3">
              <Field label="Test fraction" required error={e.test_size?.message}>
                <Input inputMode="decimal" className="font-mono" {...form.register("test_size")} />
              </Field>
              <Field label="Validation fraction" required error={e.val_size?.message}>
                <Input inputMode="decimal" className="font-mono" {...form.register("val_size")} />
              </Field>
              <Field label="CV folds" required error={e.folds?.message}>
                <Input inputMode="numeric" className="font-mono" {...form.register("folds")} />
              </Field>
            </div>
            {toggle("stratify", 0, "Stratified split", "Keep class proportions in train / validation / test (classification).")}
          </FormSection>
          <FormSection title="Diagnostics" description="Optional analyses. Switching them off makes a run faster; the result page then says they were not computed.">
            <Field label="Bootstrap resamples" required error={e.n_resamples?.message} hint="For the confidence intervals of test-set metrics.">
              <Input inputMode="numeric" className="max-w-40 font-mono" {...form.register("n_resamples")} />
            </Field>
            {toggle("learning_curve", 1, "Learning curve", "Refits the model on growing training subsets.")}
            {toggle("permutation_importance", 2, "Permutation importance", "Model-agnostic feature importance on the test set.")}
            {toggle("error_slices", 3, "Error slices", "Error rate by feature bins with a minimum support.")}
          </FormSection>
          <FormSection title="Algorithms" description={dataset ? `Algorithms that support ${dataset.task_type}.` : "Choose a dataset to see the matching algorithms."}>
            {!dataset ? <p className="text-sm text-muted-foreground">Choose a dataset first.</p> : null}
            {dataset && candidates.length === 0 ? <Alert tone="warning" title={`No algorithm supports ${dataset.task_type} on this server`} /> : null}
            {dataset ? candidates.map((a) => <AlgorithmCard key={a.name} algo={a} state={stateOf(a.name)} error={algoError.byName[a.name]} onChange={(s) => setAlgos((m) => ({ ...m, [a.name]: s }))} />) : null}
            {algoError.general ? (
              <p role="alert" className="text-xs text-danger">
                {algoError.general}
              </p>
            ) : null}
          </FormSection>
          <MutationError error={create.error} className="mb-4" />
          <div className="flex justify-end gap-2 border-t border-border pt-4">
            <Button asChild variant="secondary">
              <Link href="/ml">Cancel</Link>
            </Button>
            <Button type="submit" disabled={create.isPending}>
              <Play /> {create.isPending ? "Queuing…" : "Run experiments"}
            </Button>
          </div>
        </form>
      </CardContent>
    </Card>
  );
}

export function MlNewPage() {
  return (
    <>
      <PageHeader title="New experiment group" breadcrumbs={[{ label: "ML Laboratory", href: "/ml" }, { label: "New experiment group" }]} description="Each selected algorithm becomes one background experiment in the group." />
      <ProjectScope loading={<LoadingState variant="form" />}>{(projectId) => <NewForm projectId={projectId} />}</ProjectScope>
    </>
  );
}
