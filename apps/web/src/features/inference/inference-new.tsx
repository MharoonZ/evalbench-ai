"use client";

import { zodResolver } from "@hookform/resolvers/zod";
import { Play } from "lucide-react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import * as React from "react";
import { useForm, useWatch } from "react-hook-form";
import { z } from "zod";

import { PageHeader } from "@/components/shared/page-header";
import { MockBadge, SyntheticBadge } from "@/components/shared/provenance";
import { ErrorState, LoadingState } from "@/components/shared/states";
import { Alert } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Field, FormSection } from "@/components/ui/form";
import { Input, Select } from "@/components/ui/input";
import { api } from "@/lib/api/client";
import { useApiMutation, useModels } from "@/lib/api/hooks";
import { useInferenceCapabilities, type BenchmarkDetail, type Sweep } from "@/lib/api/labs/inference";
import { numberField, toNullableNumber, toNumber } from "@/lib/form";
import { ProjectScope } from "@/lib/project";

import { CheckRow, modelOptionLabel, MutationError, toggleIn, useQueryParam } from "../labs/common";

const schema = z
  .object({
    kind: z.enum(["benchmark", "sweep"]),
    name: z.string().max(200),
    target: z.enum(["mock", "model"]),
    model_config_id: z.string(),
    num_requests: numberField({ min: 1, int: true, required: true, label: "Requests" }),
    concurrency: numberField({ min: 1, int: true, required: true, label: "Concurrency" }),
    request_rate: numberField({ gt: 0, label: "Request rate" }),
    arrival: z.enum(["constant", "poisson"]),
    input_tokens: numberField({ min: 1, int: true, required: true, label: "Input tokens" }),
    output_tokens: numberField({ min: 1, int: true, required: true, label: "Output tokens" }),
    warmup_requests: numberField({ min: 0, int: true, required: true, label: "Warm-up requests" }),
    timeout_s: numberField({ gt: 0, max: 3600, required: true, label: "Timeout" }),
    repetitions: numberField({ min: 1, max: 50, int: true, required: true, label: "Repetitions" }),
    seed: numberField({ min: 0, int: true, required: true, label: "Seed" }),
    stream: z.boolean(),
    mock_ttft_ms: numberField({ min: 0, required: true, label: "Mock TTFT" }),
    mock_per_token_delay_ms: numberField({ min: 0, required: true, label: "Mock per-token delay" }),
    mock_max_concurrency: numberField({ min: 1, int: true, required: true, label: "Mock worker pool" }),
    mock_error_rate: numberField({ min: 0, max: 1, required: true, label: "Mock error rate" }),
    sweep_parameter: z.string(),
    sweep_values: z.string(),
  })
  .superRefine((v, ctx) => {
    if (v.target === "model" && !v.model_config_id) ctx.addIssue({ code: "custom", path: ["model_config_id"], message: "Choose the registered model to benchmark" });
    if (v.kind === "sweep") {
      const vals = v.sweep_values.split(/[\s,]+/).filter(Boolean);
      if (vals.length < 2) ctx.addIssue({ code: "custom", path: ["sweep_values"], message: "Enter at least two values, separated by commas" });
      else if (vals.some((x) => !Number.isFinite(Number(x)) || Number(x) <= 0)) ctx.addIssue({ code: "custom", path: ["sweep_values"], message: "Every value must be a positive number" });
    }
  });
type FormValues = z.infer<typeof schema>;

function LoadForm({ projectId, kind }: { projectId: string; kind: "benchmark" | "sweep" }) {
  const router = useRouter();
  const caps = useInferenceCapabilities();
  const models = useModels(projectId);
  const form = useForm<FormValues>({
    resolver: zodResolver(schema),
    defaultValues: { kind, name: "", target: "mock", model_config_id: "", num_requests: "50", concurrency: "4", request_rate: "", arrival: "constant", input_tokens: "64", output_tokens: "32", warmup_requests: "0", timeout_s: "60", repetitions: "1", seed: "0", stream: true, mock_ttft_ms: "20", mock_per_token_delay_ms: "2", mock_max_concurrency: "8", mock_error_rate: "0", sweep_parameter: "concurrency", sweep_values: "1, 2, 4, 8" },
  });
  React.useEffect(() => form.setValue("kind", kind), [kind, form]);
  const e = form.formState.errors;
  const [target, stream, rate, sweepParam] = useWatch({ control: form.control, name: ["target", "stream", "request_rate", "sweep_parameter"] });
  const create = useApiMutation(
    async (v: FormValues) => {
      const body = {
        project_id: projectId,
        name: v.name.trim(),
        target: v.target,
        model_config_id: v.target === "model" ? v.model_config_id : null,
        load: {
          num_requests: toNumber(v.num_requests, 50),
          concurrency: toNumber(v.concurrency, 4),
          request_rate: toNullableNumber(v.request_rate),
          arrival: v.arrival,
          seed: toNumber(v.seed, 0),
          input_tokens: toNumber(v.input_tokens, 64),
          output_tokens: toNumber(v.output_tokens, 32),
          warmup_requests: toNumber(v.warmup_requests, 0),
          timeout_s: toNumber(v.timeout_s, 60),
          repetitions: toNumber(v.repetitions, 1),
          stream: v.stream,
        },
        ...(v.target === "mock" ? { mock: { ttft_ms: toNumber(v.mock_ttft_ms, 20), per_token_delay_ms: toNumber(v.mock_per_token_delay_ms, 2), max_concurrency: toNumber(v.mock_max_concurrency, 8), error_rate: toNumber(v.mock_error_rate, 0) } } : {}),
      };
      if (v.kind === "sweep") {
        const sweep = await api<Sweep>("/inference/sweeps", { method: "POST", body: { ...body, sweep: { parameter: v.sweep_parameter, values: v.sweep_values.split(/[\s,]+/).filter(Boolean).map(Number) } } });
        return `/inference/sweeps/${sweep.group_id}`;
      }
      const b = await api<BenchmarkDetail>("/inference/benchmarks", { method: "POST", body });
      return `/inference/benchmarks/${b.id}`;
    },
    { invalidate: [["inference"], ["overview"]], toastError: false, successMessage: kind === "sweep" ? "Sweep started" : "Benchmark started", onSuccess: (href) => router.push(href) },
  );
  if (caps.error) return <ErrorState error={caps.error} onRetry={() => void caps.refetch()} />;
  if (!caps.data || !models.data) return models.error ? <ErrorState error={models.error} onRetry={() => void models.refetch()} /> : <LoadingState variant="form" />;
  const c = caps.data;
  const usable = models.data.items.filter((m) => !m.archived && c.supported_providers.includes(m.provider));
  const num = (name: keyof FormValues, label: string, hint?: string, required = true) => (
    <Field label={label} required={required} error={(e[name] as { message?: string } | undefined)?.message} hint={hint}>
      <Input inputMode="decimal" className="font-mono" {...form.register(name)} />
    </Field>
  );
  return (
    <form noValidate onSubmit={form.handleSubmit((v) => create.mutate(v))}>
      <FormSection title="Target" description="The mock target is an in-process OpenAI-compatible server with configurable delays: it validates the measuring pipeline, not a model.">
        <Field label="Name" hint="Optional; the API generates one when empty." error={e.name?.message}>
          <Input autoComplete="off" {...form.register("name")} />
        </Field>
        <Field label="Target" badge={target === "mock" ? <MockBadge what="model" /> : null}>
          <Select {...form.register("target")}>
            <option value="mock" disabled={!c.mock_target.available}>
              Built-in mock server ({c.mock_target.mode}){c.mock_target.available ? "" : " — unavailable"}
            </option>
            <option value="model">Registered OpenAI-compatible model</option>
          </Select>
        </Field>
        {target === "model" ? (
          <>
            <Field label="Model configuration" required error={e.model_config_id?.message} hint={`Providers that expose a chat-completions endpoint: ${c.supported_providers.join(", ")}.`}>
              <Select {...form.register("model_config_id")} disabled={usable.length === 0}>
                <option value="">{usable.length ? "Choose a model…" : "No compatible model registered"}</option>
                {usable.map((m) => (
                  <option key={m.id} value={m.id}>
                    {modelOptionLabel(m)}
                  </option>
                ))}
              </Select>
            </Field>
            {usable.length === 0 ? (
              <Alert tone="warning" title="No benchmarkable model in this project">
                Register a model with provider {c.supported_providers.join(" / ")} on the <Link href="/models/new" className="underline">Models</Link> page. Mock-provider models cannot be load-tested; use the built-in mock server instead.
              </Alert>
            ) : null}
          </>
        ) : (
          <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
            {num("mock_ttft_ms", "Mock time to first token (ms)")}
            {num("mock_per_token_delay_ms", "Mock per-token delay (ms)")}
            {num("mock_max_concurrency", "Mock worker pool", "Requests beyond it queue on the server.")}
            {num("mock_error_rate", "Mock error rate", "0 – 1; injected failures, to see how errors are reported.")}
          </div>
        )}
      </FormSection>
      <FormSection title="Load" description={`Closed loop: a fixed number of concurrent clients. Set a request rate for an open loop with constant or Poisson arrivals. Limits: ≤ ${c.limits.max_total_requests.toLocaleString("en-US")} requests in total, concurrency ≤ ${c.limits.max_concurrency}.`}>
        <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
          {num("num_requests", "Requests", "Measured requests per repetition.")}
          {num("concurrency", "Concurrency")}
          {num("request_rate", "Request rate (req/s)", "Empty = closed loop.", false)}
          <Field label="Arrival process" hint={rate ? undefined : "Only used with a request rate."}>
            <Select {...form.register("arrival")} disabled={!rate}>
              <option value="constant">constant</option>
              <option value="poisson">poisson</option>
            </Select>
          </Field>
          {num("input_tokens", "Input tokens")}
          {num("output_tokens", "Output tokens")}
          {num("warmup_requests", "Warm-up requests", "Sent first, excluded from statistics.")}
          {num("timeout_s", "Timeout (s)")}
          {num("repetitions", "Repetitions")}
          {num("seed", "Seed")}
        </div>
        <CheckRow id="stream" checked={stream} onChange={(on) => form.setValue("stream", on)} label="Streaming" description="Required for time to first token and inter-token latency; without it those metrics are reported as unavailable." />
      </FormSection>
      {kind === "sweep" ? (
        <FormSection title="Sweep" description={`One benchmark per value, everything else held constant (≤ ${c.limits.max_sweep_points} points).`}>
          <div className="grid gap-4 sm:grid-cols-[14rem_minmax(0,1fr)]">
            <Field label="Swept parameter">
              <Select {...form.register("sweep_parameter")}>
                {c.sweep_parameters.map((p) => (
                  <option key={p}>{p}</option>
                ))}
              </Select>
            </Field>
            <Field label="Values" required error={e.sweep_values?.message} hint="Comma-separated numbers.">
              <Input className="font-mono" autoComplete="off" {...form.register("sweep_values")} />
            </Field>
          </div>
          {sweepParam === "batch_size" ? <Alert tone="info" title="About batch size">{c.batch_size_note}</Alert> : null}
        </FormSection>
      ) : null}
      <MutationError error={create.error} className="mb-4" />
      <div className="flex justify-end gap-2 border-t border-border pt-4">
        <Button asChild variant="secondary">
          <Link href="/inference">Cancel</Link>
        </Button>
        <Button type="submit" disabled={create.isPending}>
          <Play /> {create.isPending ? "Starting…" : kind === "sweep" ? "Start sweep" : "Start benchmark"}
        </Button>
      </div>
    </form>
  );
}

function PrecisionForm({ projectId }: { projectId: string }) {
  const router = useRouter();
  const caps = useInferenceCapabilities();
  const [name, setName] = React.useState("");
  const [variants, setVariants] = React.useState<string[] | null>(null);
  const [fields, setFields] = React.useState({ seed: "0", train_steps: "150", timing_iterations: "15", eval_sequences: "16" });
  const [device, setDevice] = React.useState("cpu");
  const create = useApiMutation(
    () =>
      api<BenchmarkDetail>("/inference/precision", {
        method: "POST",
        body: { project_id: projectId, name: name.trim(), config: { device, variants: variants ?? caps.data?.precision.variants ?? [], seed: toNumber(fields.seed, 0), train_steps: toNumber(fields.train_steps, 150), timing_iterations: toNumber(fields.timing_iterations, 15), eval_sequences: toNumber(fields.eval_sequences, 16) } },
      }),
    { invalidate: [["inference"], ["overview"]], toastError: false, successMessage: "Precision experiment started", onSuccess: (b) => router.push(`/inference/benchmarks/${b.id}`) },
  );
  if (caps.error) return <ErrorState error={caps.error} onRetry={() => void caps.refetch()} />;
  if (!caps.data) return <LoadingState variant="form" />;
  const p = caps.data.precision;
  const chosen = variants ?? p.variants;
  const invalid = Object.values(fields).some((v) => !Number.isInteger(Number(v)) || Number(v) < 0 || v.trim() === "");
  return (
    <form
      noValidate
      onSubmit={(ev) => {
        ev.preventDefault();
        if (!invalid && chosen.length) create.mutate();
      }}
    >
      {!p.available ? <Alert tone="warning" title="Precision experiments are not available on this server" className="mb-4">{p.reason}</Alert> : null}
      <FormSection title="Experiment" description={p.note ?? "Compares numerical precision variants of a tiny causal language model trained on the spot."}>
        <Alert tone="warning" title="Synthetic tiny-model demo">
          The experiment trains a toy transformer in-process and compares precision variants of it. Speed-ups and quality deltas do not transfer to real models or GPUs.
        </Alert>
        <Field label="Name" hint="Optional.">
          <Input value={name} onChange={(e) => setName(e.target.value)} autoComplete="off" />
        </Field>
        <fieldset className="space-y-2">
          <legend className="flex items-center gap-2 text-sm font-medium">Variants {p.is_synthetic ? <SyntheticBadge what="dataset" /> : null}</legend>
          <div className="grid gap-2 sm:grid-cols-2">
            {p.variants.map((v) => (
              <CheckRow key={v} id={`variant-${v}`} checked={chosen.includes(v)} onChange={(on) => setVariants(toggleIn(chosen, v, on))} label={<span className="font-mono">{v}</span>} description={v === "float32" ? "baseline" : undefined} />
            ))}
          </div>
          {chosen.length === 0 ? <p role="alert" className="text-xs text-danger">Select at least one variant.</p> : null}
        </fieldset>
        <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
          {(
            [
              ["seed", "Seed"],
              ["train_steps", "Training steps"],
              ["timing_iterations", "Timing iterations"],
              ["eval_sequences", "Evaluation sequences"],
            ] as const
          ).map(([k, label]) => (
            <Field key={k} label={label} required error={!Number.isInteger(Number(fields[k])) || Number(fields[k]) < 0 || fields[k].trim() === "" ? `${label} must be a whole number ≥ 0` : null}>
              <Input inputMode="numeric" className="font-mono" value={fields[k]} onChange={(e) => setFields((f) => ({ ...f, [k]: e.target.value }))} />
            </Field>
          ))}
        </div>
        <Field label="Device" hint={caps.data.gpu.available ? undefined : `cuda is offered but this host reports: ${caps.data.gpu.reason ?? "no GPU"}. The API will answer with its own explanation.`}>
          <Select value={device} onChange={(e) => setDevice(e.target.value)} className="max-w-40">
            <option>cpu</option>
            <option>cuda</option>
          </Select>
        </Field>
      </FormSection>
      <MutationError error={create.error} className="mb-4" />
      <div className="flex justify-end gap-2 border-t border-border pt-4">
        <Button asChild variant="secondary">
          <Link href="/inference">Cancel</Link>
        </Button>
        <Button type="submit" disabled={create.isPending || invalid || chosen.length === 0}>
          <Play /> {create.isPending ? "Starting…" : "Start precision experiment"}
        </Button>
      </div>
    </form>
  );
}

export function InferenceNewPage() {
  const [kind, setKind] = useQueryParam("kind", "benchmark");
  return (
    <>
      <PageHeader title="New inference benchmark" breadcrumbs={[{ label: "Inference Benchmarks", href: "/inference" }, { label: "New" }]} description="Runs as a background job with live progress; it can be cancelled from its page." />
      <Card>
        <CardContent className="pt-4">
          <Field label="What to run" className="mb-5 max-w-sm">
            <Select value={kind} onChange={(e) => setKind(e.target.value)}>
              <option value="benchmark">Single benchmark</option>
              <option value="sweep">Parameter sweep</option>
              <option value="precision">Numerical precision experiment</option>
            </Select>
          </Field>
          <ProjectScope loading={<LoadingState variant="form" />}>{(projectId) => (kind === "precision" ? <PrecisionForm projectId={projectId} /> : <LoadForm projectId={projectId} kind={kind === "sweep" ? "sweep" : "benchmark"} />)}</ProjectScope>
        </CardContent>
      </Card>
    </>
  );
}
