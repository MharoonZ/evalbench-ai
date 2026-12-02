"use client";

import { Play, Plus, Trash2 } from "lucide-react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import * as React from "react";

import { PageHeader } from "@/components/shared/page-header";
import { MetricKindBadge, SyntheticBadge } from "@/components/shared/provenance";
import { ErrorState, LoadingState } from "@/components/shared/states";
import { Alert } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Field, FormSection } from "@/components/ui/form";
import { Input, Select, Textarea } from "@/components/ui/input";
import { api } from "@/lib/api/client";
import { useApiMutation, useModels } from "@/lib/api/hooks";
import { useRagCollections, useRagDemoQuestions, useRagOptions, type RagJob } from "@/lib/api/labs/rag";
import { ProjectScope } from "@/lib/project";

import { MiniTable, modelOptionLabel, MutationError } from "../labs/common";
import { DEFAULT_PIPELINE, pipelineBody, pipelineErrors, PipelineFields, type PipelineState } from "./pipeline-fields";

interface SweepRow {
  path: string;
  values: string;
}

function parseQuestions(raw: string): { questions: unknown[]; error: string | null } {
  const text = raw.trim();
  if (!text) return { questions: [], error: "Paste at least one question." };
  try {
    const list: unknown[] = text.startsWith("[") ? (JSON.parse(text) as unknown[]) : text.split("\n").filter((l) => l.trim()).map((l) => JSON.parse(l) as unknown);
    for (const q of list) {
      if (!q || typeof q !== "object" || typeof (q as { id?: unknown }).id !== "string" || typeof (q as { question?: unknown }).question !== "string") return { questions: [], error: 'Every question needs string fields "id" and "question".' };
    }
    return { questions: list, error: null };
  } catch (e) {
    return { questions: [], error: `Invalid JSON: ${e instanceof Error ? e.message : "parse error"}` };
  }
}

function parseSweepValues(raw: string): unknown[] {
  return raw.split(",").map((v) => v.trim()).filter(Boolean).map((v) => {
    try {
      return JSON.parse(v) as unknown;
    } catch {
      return v;
    }
  });
}

function NewForm({ projectId }: { projectId: string }) {
  const router = useRouter();
  const options = useRagOptions();
  const collections = useRagCollections(projectId);
  const models = useModels(projectId);
  const [name, setName] = React.useState("");
  const [collection, setCollection] = React.useState("");
  const [pipe, setPipe] = React.useState<PipelineState>(DEFAULT_PIPELINE);
  const [generator, setGenerator] = React.useState("");
  const [judge, setJudge] = React.useState("");
  const [seed, setSeed] = React.useState("0");
  const [source, setSource] = React.useState<"demo" | "custom">("demo");
  const [custom, setCustom] = React.useState("");
  const [sweep, setSweep] = React.useState<SweepRow[]>([]);
  const [submitted, setSubmitted] = React.useState(false);
  const demoQ = useRagDemoQuestions(source === "demo");
  const active = collection || collections.data?.items[0]?.collection || "";

  const create = useApiMutation((body: unknown) => api<{ group_id: string | null; experiments: RagJob[] }>("/rag/experiments", { method: "POST", body }), {
    invalidate: [["rag"], ["overview"]],
    toastError: false,
    successMessage: (r) => (r.experiments.length > 1 ? `Sweep of ${r.experiments.length} experiments started` : "Experiment started"),
    onSuccess: (r) => router.push(r.group_id ? `/rag/sweeps/${r.group_id}` : `/rag/experiments/${r.experiments[0].id}`),
  });

  if (options.error) return <ErrorState error={options.error} onRetry={() => void options.refetch()} />;
  if (collections.error) return <ErrorState error={collections.error} onRetry={() => void collections.refetch()} />;
  if (!options.data || !collections.data) return <LoadingState variant="form" />;
  const o = options.data;
  const perr = pipelineErrors(pipe, { retrieval: true });
  const parsed = source === "custom" ? parseQuestions(custom) : { questions: [], error: null };
  const sweepErrors = sweep.map((r) => (parseSweepValues(r.values).length < 1 ? "Enter at least one value" : sweep.filter((x) => x.path === r.path).length > 1 ? "Each parameter can be swept once" : null));
  const size = sweep.reduce((n, r) => n * Math.max(1, parseSweepValues(r.values).length), 1);
  const errors = [
    !active ? "Choose a collection." : null,
    Object.keys(perr).length ? "Fix the pipeline settings." : null,
    judge && !generator ? "A judge model needs a generator model." : null,
    !/^\d+$/.test(seed.trim()) ? "Seed must be a whole number ≥ 0." : null,
    source === "custom" ? parsed.error : null,
    sweepErrors.find(Boolean) ?? null,
    size > o.max_sweep_size ? `The sweep has ${size} combinations; the limit is ${o.max_sweep_size}.` : null,
  ].filter((x): x is string => !!x);
  const list = (models.data?.items ?? []).filter((m) => !m.archived);

  const submit = (e: React.FormEvent) => {
    e.preventDefault();
    setSubmitted(true);
    if (errors.length) return;
    create.mutate({
      project_id: projectId,
      name: name.trim(),
      collection: active,
      ...pipelineBody(pipe),
      generator_model_config_id: generator || null,
      judge_model_config_id: judge || null,
      seed: Number(seed),
      ...(source === "demo" ? { use_demo_questions: true } : { questions: parsed.questions }),
      sweep: sweep.length ? Object.fromEntries(sweep.map((r) => [r.path, parseSweepValues(r.values)])) : null,
    });
  };

  return (
    <Card>
      <CardContent className="pt-4">
        <form noValidate onSubmit={submit}>
          <FormSection title="Experiment" description="Documents are chunked and indexed on demand; an existing index with the same configuration is reused.">
            <Field label="Name" hint="Optional; the API generates one when empty.">
              <Input value={name} onChange={(e) => setName(e.target.value)} autoComplete="off" />
            </Field>
            {collections.data.items.length === 0 ? (
              <Alert tone="warning" title="No document collection in this project">
                Load the demo corpus or upload documents on the <Link href="/rag?tab=collections" className="underline">Collections</Link> tab first.
              </Alert>
            ) : (
              <Field label="Collection" required badge={collections.data.items.find((c) => c.collection === active)?.is_synthetic ? <SyntheticBadge what="dataset" /> : null}>
                <Select value={active} onChange={(e) => setCollection(e.target.value)}>
                  {collections.data.items.map((c) => (
                    <option key={c.collection} value={c.collection}>
                      {c.collection} · {c.n_documents} documents
                    </option>
                  ))}
                </Select>
              </Field>
            )}
            <Field label="Seed" required className="max-w-40">
              <Input inputMode="numeric" className="font-mono" value={seed} onChange={(e) => setSeed(e.target.value)} />
            </Field>
          </FormSection>
          <FormSection title="Pipeline" description="Options and their availability come from GET /rag/options. Unavailable options stay selectable so that you can read the server's explanation.">
            <PipelineFields options={o} value={pipe} onChange={setPipe} />
          </FormSection>
          <FormSection title="Models" description="Without a generator the experiment measures retrieval only. A judge adds model-based estimates next to the deterministic metrics.">
            <Field label="Generator model" hint="Mock generators produce scripted, synthetic answers.">
              <Select value={generator} onChange={(e) => setGenerator(e.target.value)}>
                <option value="">None — retrieval only</option>
                {list.map((m) => (
                  <option key={m.id} value={m.id}>
                    {modelOptionLabel(m)}
                  </option>
                ))}
              </Select>
            </Field>
            <Field label="Judge model" badge={judge ? <MetricKindBadge kind="model_based" /> : null} hint={`Optional. Adds ${o.judge_metrics.join(", ")} as model-based estimates.`} error={judge && !generator ? "A judge model needs a generator model: there are no answers to judge." : null}>
              <Select value={judge} onChange={(e) => setJudge(e.target.value)}>
                <option value="">None</option>
                {list.map((m) => (
                  <option key={m.id} value={m.id}>
                    {modelOptionLabel(m)}
                  </option>
                ))}
              </Select>
            </Field>
          </FormSection>
          <FormSection title="Questions" description="Labelled questions: expected answer and the documents that contain the evidence.">
            <Field label="Question set">
              <Select value={source} onChange={(e) => setSource(e.target.value as "demo" | "custom")}>
                <option value="demo">Bundled demo questions (for collection {o.demo_collection})</option>
                <option value="custom">Paste my own (JSON lines)</option>
              </Select>
            </Field>
            {source === "demo" ? (
              demoQ.error ? (
                <Alert tone="warning" title="The demo questions are not available">{demoQ.error.message}</Alert>
              ) : demoQ.data ? (
                <>
                  <p className="flex items-center gap-2 text-xs text-muted-foreground">
                    {demoQ.data.total} questions {demoQ.data.is_synthetic ? <SyntheticBadge what="dataset" /> : null}
                    {active !== demoQ.data.collection ? <span className="text-warning">They refer to documents of “{demoQ.data.collection}”; with another collection the API will reject labels it cannot resolve.</span> : null}
                  </p>
                  <MiniTable caption="Demo questions" maxHeight head={["Id", "Question", "Expected answer", "Category", "Answerable"]} rows={demoQ.data.items.map((q) => [<span key="i" className="font-mono">{q.id}</span>, q.question, q.expected_answer ?? <span className="text-subtle-foreground">none</span>, q.category ?? "", q.answerable ? "yes" : "no (should abstain)"])} />
                </>
              ) : (
                <LoadingState variant="table" rows={3} />
              )
            ) : (
              <Field label="Questions (one JSON object per line)" error={submitted || custom ? parsed.error : null} hint='{"id": "q1", "question": "…", "expected_answer": "…", "relevant_doc_ids": ["doc-key"], "answerable": true}'>
                <Textarea rows={6} className="font-mono text-xs" value={custom} onChange={(e) => setCustom(e.target.value)} />
              </Field>
            )}
          </FormSection>
          <FormSection title="Sweep (optional)" description={`Vary one or more settings; the cross product becomes one experiment each (≤ ${o.max_sweep_size}). The first combination is the baseline of the comparison.`}>
            {sweep.map((r, i) => (
              <div key={i} className="grid items-start gap-3 sm:grid-cols-[16rem_minmax(0,1fr)_auto]">
                <Field label="Parameter">
                  <Select value={r.path} onChange={(e) => setSweep((s) => s.map((x, j) => (j === i ? { ...x, path: e.target.value } : x)))}>
                    {o.sweep_paths.map((p) => (
                      <option key={p}>{p}</option>
                    ))}
                  </Select>
                </Field>
                <Field label="Values" hint={r.path === "generator_model_config_id" ? "Comma-separated model configuration ids." : "Comma-separated, e.g. 300, 600 or bm25, hybrid."} error={submitted ? sweepErrors[i] : null}>
                  <Input className="font-mono" autoComplete="off" value={r.values} onChange={(e) => setSweep((s) => s.map((x, j) => (j === i ? { ...x, values: e.target.value } : x)))} />
                </Field>
                <Button type="button" variant="ghost" size="icon" className="mt-6" aria-label={`Remove sweep parameter ${r.path}`} onClick={() => setSweep((s) => s.filter((_, j) => j !== i))}>
                  <Trash2 />
                </Button>
              </div>
            ))}
            <div className="flex items-center gap-3">
              <Button type="button" variant="secondary" size="sm" onClick={() => setSweep((s) => [...s, { path: o.sweep_paths.find((p) => !s.some((x) => x.path === p)) ?? o.sweep_paths[0], values: "" }])}>
                <Plus /> Add swept parameter
              </Button>
              {sweep.length ? <span className="text-xs text-muted-foreground">{size} experiment(s)</span> : null}
            </div>
          </FormSection>
          {submitted && errors.length ? (
            <Alert tone="danger" title="The form is incomplete" className="mb-4">
              <ul className="list-disc pl-4">
                {errors.map((x) => (
                  <li key={x}>{x}</li>
                ))}
              </ul>
            </Alert>
          ) : null}
          <MutationError error={create.error} className="mb-4" />
          <div className="flex justify-end gap-2 border-t border-border pt-4">
            <Button asChild variant="secondary">
              <Link href="/rag">Cancel</Link>
            </Button>
            <Button type="submit" disabled={create.isPending}>
              <Play /> {create.isPending ? "Starting…" : sweep.length ? "Start sweep" : "Start experiment"}
            </Button>
          </div>
        </form>
      </CardContent>
    </Card>
  );
}

export function RagNewPage() {
  return (
    <>
      <PageHeader title="New RAG experiment" breadcrumbs={[{ label: "RAG Laboratory", href: "/rag" }, { label: "New experiment" }]} description="Runs as a background job. Add swept parameters to compare configurations with paired statistics." />
      <ProjectScope loading={<LoadingState variant="form" />}>{(projectId) => <NewForm projectId={projectId} />}</ProjectScope>
    </>
  );
}

