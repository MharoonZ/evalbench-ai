"use client";

import { zodResolver } from "@hookform/resolvers/zod";
import { useQuery } from "@tanstack/react-query";
import { Archive, Check, CircleCheck, CircleX, Loader, Minus, PlugZap, Save, TriangleAlert } from "lucide-react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import * as React from "react";
import { Controller, useForm, useWatch } from "react-hook-form";
import { z } from "zod";

import { useConfirm } from "@/components/shared/confirm-dialog";
import { KeyValue, Mono, TextBlock } from "@/components/shared/misc";
import { EstimatedBadge, MockBadge } from "@/components/shared/provenance";
import { ErrorState, LoadingState } from "@/components/shared/states";
import { StatusBadge } from "@/components/shared/status-badge";
import { Alert } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Switch } from "@/components/ui/checkbox";
import { Field, FormSection } from "@/components/ui/form";
import { Input, Select, Textarea } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { api, ApiError, errorMessage, fieldErrors } from "@/lib/api/client";
import { useApiMutation, useProviders } from "@/lib/api/hooks";
import type { ModelConfig, ModelIn, ModelIssue, ModelTestResult, ModelValidation, ProviderCapabilities } from "@/lib/api/types";
import { formatMs } from "@/lib/format";
import { fromNumber, numberField, toNullableNumber, toNumber } from "@/lib/form";
import { useDebouncedValue } from "@/lib/use-debounced";
import { cn } from "@/lib/utils";

const schema = z.object({
  name: z.string().trim().min(1, "Name is required").max(200, "At most 200 characters"),
  provider: z.string().min(1, "Choose a provider"),
  model_id: z.string().trim().min(1, "Model identifier is required").max(300, "At most 300 characters"),
  revision: z.string().trim().max(200),
  base_url: z
    .string()
    .trim()
    .max(1000)
    .refine((v) => v === "" || /^https?:\/\/[^\s/@]+(\/.*)?$/i.test(v), "Must be an http(s) URL without embedded credentials"),
  api_key_env: z
    .string()
    .trim()
    .refine((v) => v === "" || /^[A-Za-z_][A-Za-z0-9_]*$/.test(v), "Enter the NAME of an environment variable (letters, digits, underscore) — never the key itself"),
  temperature: numberField({ min: 0, max: 2, label: "Temperature" }),
  top_p: numberField({ gt: 0, max: 1, label: "Top-p" }),
  max_output_tokens: numberField({ min: 1, max: 200_000, int: true, required: true, label: "Max output tokens" }),
  timeout_s: numberField({ gt: 0, max: 3600, required: true, label: "Timeout" }),
  retry_max_retries: numberField({ min: 0, max: 10, int: true, required: true, label: "Max retries" }),
  retry_base_delay_s: numberField({ min: 0, max: 60, required: true, label: "Base delay" }),
  retry_max_delay_s: numberField({ min: 0, max: 300, required: true, label: "Max delay" }),
  retry_jitter: z.boolean(),
  seed: numberField({ int: true, label: "Seed" }),
  system_prompt: z.string(),
  structured_output: z.boolean(),
  streaming: z.boolean(),
  context_window: numberField({ min: 1, int: true, label: "Context window" }),
  price_input: numberField({ min: 0, label: "Input price" }),
  price_output: numberField({ min: 0, label: "Output price" }),
  currency: z.string().trim().min(1, "Currency is required").max(8),
});
type FormValues = z.infer<typeof schema>;

const DEFAULTS: FormValues = {
  name: "",
  provider: "",
  model_id: "",
  revision: "",
  base_url: "",
  api_key_env: "",
  temperature: "0",
  top_p: "",
  max_output_tokens: "512",
  timeout_s: "60",
  retry_max_retries: "3",
  retry_base_delay_s: "0.5",
  retry_max_delay_s: "20",
  retry_jitter: true,
  seed: "",
  system_prompt: "",
  structured_output: false,
  streaming: false,
  context_window: "",
  price_input: "",
  price_output: "",
  currency: "USD",
};

function fromModel(m: ModelConfig): FormValues {
  const p = m.params;
  return {
    name: m.name,
    provider: m.provider,
    model_id: m.model_id,
    revision: m.revision ?? "",
    base_url: m.base_url ?? "",
    api_key_env: m.api_key_env ?? "",
    temperature: fromNumber(p.temperature),
    top_p: fromNumber(p.top_p),
    max_output_tokens: fromNumber(p.max_output_tokens),
    timeout_s: fromNumber(p.timeout_s),
    retry_max_retries: fromNumber(p.retry?.max_retries ?? 3),
    retry_base_delay_s: fromNumber(p.retry?.base_delay_s ?? 0.5),
    retry_max_delay_s: fromNumber(p.retry?.max_delay_s ?? 20),
    retry_jitter: p.retry?.jitter ?? true,
    seed: fromNumber(p.seed),
    system_prompt: p.system_prompt ?? "",
    structured_output: !!p.structured_output,
    streaming: !!p.streaming,
    context_window: fromNumber(p.context_window),
    price_input: fromNumber(p.pricing?.input_per_mtok),
    price_output: fromNumber(p.pricing?.output_per_mtok),
    currency: p.pricing?.currency ?? "USD",
  };
}

function toPayload(v: FormValues, projectId: string, extra: Record<string, unknown> = {}): ModelIn {
  return {
    project_id: projectId,
    name: v.name.trim(),
    provider: v.provider,
    model_id: v.model_id.trim(),
    revision: v.revision.trim() || null,
    base_url: v.base_url.trim() || null,
    api_key_env: v.api_key_env.trim() || null,
    temperature: toNullableNumber(v.temperature),
    top_p: toNullableNumber(v.top_p),
    max_output_tokens: toNumber(v.max_output_tokens, 512),
    timeout_s: toNumber(v.timeout_s, 60),
    retry: { max_retries: toNumber(v.retry_max_retries, 3), base_delay_s: toNumber(v.retry_base_delay_s, 0.5), max_delay_s: toNumber(v.retry_max_delay_s, 20), jitter: v.retry_jitter },
    seed: toNullableNumber(v.seed),
    system_prompt: v.system_prompt === "" ? null : v.system_prompt,
    structured_output: v.structured_output,
    streaming: v.streaming,
    context_window: toNullableNumber(v.context_window),
    pricing: { input_per_mtok: toNullableNumber(v.price_input), output_per_mtok: toNullableNumber(v.price_output), currency: v.currency.trim() || "USD" },
    extra,
  };
}

/** API field name → form field name (server validation details use API names). */
const FIELD_MAP: Record<string, keyof FormValues> = {
  name: "name",
  provider: "provider",
  model_id: "model_id",
  revision: "revision",
  base_url: "base_url",
  api_key_env: "api_key_env",
  temperature: "temperature",
  top_p: "top_p",
  max_output_tokens: "max_output_tokens",
  timeout_s: "timeout_s",
  seed: "seed",
  system_prompt: "system_prompt",
  structured_output: "structured_output",
  streaming: "streaming",
  context_window: "context_window",
};

const CAPABILITY_ROWS: { key: keyof ProviderCapabilities; label: string }[] = [
  { key: "supports_temperature", label: "Temperature" },
  { key: "supports_top_p", label: "Top-p" },
  { key: "supports_seed", label: "Seed" },
  { key: "supports_system_prompt", label: "System prompt" },
  { key: "supports_structured_output", label: "Structured output" },
  { key: "supports_streaming", label: "Streaming" },
  { key: "supports_tools", label: "Tool calls" },
  { key: "reports_usage", label: "Reports token usage" },
];

function CapabilityPanel({ caps, source }: { caps: ProviderCapabilities | null; source: "model" | "provider" | null }) {
  if (!caps) {
    return <p className="text-sm text-muted-foreground">Choose a provider to see which parameters it supports.</p>;
  }
  return (
    <div className="space-y-3" data-testid="capabilities">
      <div className="flex flex-wrap gap-1.5">
        {caps.is_mock ? <MockBadge /> : null}
        <Badge variant="outline">{caps.is_local ? "Local" : "Hosted API"}</Badge>
        <Badge variant="outline">{caps.requires_api_key ? "Needs API key variable" : "No API key needed"}</Badge>
        {caps.requires_base_url ? <Badge variant="outline">Needs endpoint URL</Badge> : null}
      </div>
      <ul className="divide-y divide-border rounded-md border border-border text-sm">
        {CAPABILITY_ROWS.map((r) => {
          const ok = Boolean(caps[r.key]);
          return (
            <li key={r.key} className="flex items-center justify-between px-2.5 py-1.5" data-capability={r.key} data-supported={ok}>
              <span>{r.label}</span>
              <span className={cn("inline-flex items-center gap-1 text-xs font-medium", ok ? "text-success" : "text-muted-foreground")}>
                {ok ? <Check className="size-3.5" aria-hidden /> : <Minus className="size-3.5" aria-hidden />}
                {r.key === "reports_usage" ? (ok ? "exact" : "estimated") : ok ? "supported" : "not supported"}
              </span>
            </li>
          );
        })}
      </ul>
      {caps.notes.length ? (
        <ul className="list-disc space-y-1 pl-4 text-xs text-muted-foreground">
          {caps.notes.map((n, i) => (
            <li key={i}>{n}</li>
          ))}
        </ul>
      ) : null}
      <p className="text-2xs text-subtle-foreground">{source === "model" ? "Detected by the API for this exact provider + model identifier." : "Provider defaults. Fill in name and model identifier for model-specific detection."}</p>
    </div>
  );
}

function IssueList({ issues }: { issues: ModelIssue[] }) {
  return (
    <ul className="space-y-1.5" data-testid="server-issues">
      {issues.map((i, k) => (
        <li key={k} className="flex items-start gap-2 text-sm">
          <StatusBadge status={i.level} className="mt-px" />
          <span className="min-w-0">
            {i.field ? <code className="mr-1 font-mono text-xs">{i.field}</code> : null}
            {i.message}
          </span>
        </li>
      ))}
    </ul>
  );
}

function TestConnection({ model, dirty }: { model: ModelConfig | null; dirty: boolean }) {
  const test = useApiMutation((id: string) => api<ModelTestResult>(`/models/${id}/test`, { method: "POST", body: {} }), { toastError: false });
  const r = test.data;
  const disabledReason = !model ? "Save the configuration first: the connection test runs against the stored configuration." : model.archived ? "Archived configurations cannot be tested." : null;
  return (
    <Card>
      <CardHeader>
        <div>
          <CardTitle>Test connection</CardTitle>
          <CardDescription>Sends one short request (“Reply with the single word: pong”, at most 64 output tokens, no retries) through the API server.</CardDescription>
        </div>
      </CardHeader>
      <CardContent className="space-y-3">
        <div className="flex flex-wrap items-center gap-2">
          <Button variant="secondary" disabled={!!disabledReason || test.isPending} onClick={() => model && test.mutate(model.id)} aria-describedby={disabledReason ? "test-disabled" : undefined}>
            {test.isPending ? <Loader className="animate-spin" /> : <PlugZap />} Test connection
          </Button>
          {disabledReason ? (
            <p id="test-disabled" className="text-xs text-muted-foreground">
              {disabledReason}
            </p>
          ) : dirty ? (
            <p className="text-xs text-warning">You have unsaved changes; the test uses the last saved configuration.</p>
          ) : null}
        </div>
        {test.error ? (
          <Alert tone="danger" title="The test request was rejected">
            {errorMessage(test.error)}
          </Alert>
        ) : null}
        {r ? (
          <div className="space-y-3 rounded-md border border-border p-3" data-testid="test-result" data-ok={r.ok}>
            <div className="flex flex-wrap items-center gap-2 text-sm font-medium">
              {r.ok ? <CircleCheck className="size-4 text-success" aria-hidden /> : <CircleX className="size-4 text-danger" aria-hidden />}
              {r.ok ? "The model responded" : "The call failed"}
              {r.is_mock ? <MockBadge /> : null}
            </div>
            {r.issues?.length ? <IssueList issues={r.issues} /> : null}
            {r.error ? (
              <p role="alert" className="rounded-md bg-danger-soft px-2.5 py-1.5 font-mono text-xs break-words text-danger">
                {String(r.error.category ?? "error")}: {String(r.error.message ?? JSON.stringify(r.error))}
              </p>
            ) : null}
            {r.issues?.length ? null : (
              <>
                <KeyValue
                  columns={3}
                  items={[
                    { label: "Latency", value: <span className="font-mono">{formatMs(r.latency_ms)}</span> },
                    { label: "Finish reason", value: <span className="font-mono">{r.finish_reason ?? "n/a"}</span> },
                    {
                      label: "Tokens (in → out)",
                      value: (
                        <span className="inline-flex items-center gap-1.5 font-mono">
                          {r.usage?.estimated ? "≈" : ""}
                          {r.usage?.input_tokens ?? "n/a"} → {r.usage?.output_tokens ?? "n/a"}
                          {r.usage?.estimated ? <EstimatedBadge /> : null}
                        </span>
                      ),
                    },
                  ]}
                />
                <div>
                  <p className="mb-1 text-2xs font-medium tracking-wide text-subtle-foreground uppercase">Output{r.is_mock ? " (synthetic mock output)" : ""}</p>
                  <TextBlock empty="no output">{r.output_text}</TextBlock>
                </div>
              </>
            )}
          </div>
        ) : null}
      </CardContent>
    </Card>
  );
}

function ToggleRow({ id, label, hint, checked, onChange, note }: { id: string; label: string; hint: string; checked: boolean; onChange: (v: boolean) => void; note?: string | null }) {
  return (
    <div className="flex items-start gap-3">
      <Switch id={id} checked={checked} onCheckedChange={onChange} aria-describedby={`${id}-hint`} className="mt-0.5" />
      <div className="space-y-0.5">
        <Label htmlFor={id}>{label}</Label>
        <p id={`${id}-hint`} className="text-xs text-muted-foreground">
          {hint}
        </p>
        {note ? <IgnoredNote>{note}</IgnoredNote> : null}
      </div>
    </div>
  );
}

function IgnoredNote({ children }: { children: React.ReactNode }) {
  return (
    <span className="flex items-start gap-1 text-xs text-warning" data-testid="ignored-note">
      <TriangleAlert className="mt-px size-3.5 shrink-0" aria-hidden />
      <span>{children}</span>
    </span>
  );
}

/** Create / edit form for a model configuration with live capability detection and server-side validation. */
export function ModelForm({ projectId, model }: { projectId: string; model: ModelConfig | null }) {
  const router = useRouter();
  const confirm = useConfirm();
  const providers = useProviders();
  const form = useForm<FormValues>({ resolver: zodResolver(schema), defaultValues: model ? fromModel(model) : DEFAULTS, mode: "onBlur" });
  const { register, control, formState, setError } = form;
  const e = formState.errors;
  const values = useWatch({ control }) as FormValues;
  const readOnly = !!model?.archived;

  const providerCaps = providers.data?.providers[values.provider] ?? null;
  const extra = React.useMemo(() => model?.params.extra ?? {}, [model]);

  // ---- live validation against POST /models/validate (debounced; only when locally valid enough)
  const debounced = useDebouncedValue(values, 450);
  const canValidate = !!debounced.provider && debounced.model_id.trim() !== "" && debounced.name.trim() !== "" && schema.safeParse(debounced).success;
  const payloadKey = canValidate ? JSON.stringify(toPayload(debounced, projectId, extra)) : "";
  const validation = useQuery<ModelValidation, ApiError>({
    queryKey: ["models", "validate", payloadKey],
    queryFn: ({ signal }) => api<ModelValidation>("/models/validate", { method: "POST", body: JSON.parse(payloadKey), signal }),
    enabled: canValidate,
    retry: false,
    staleTime: 30_000,
    placeholderData: (prev) => prev,
  });
  const liveCaps = canValidate && validation.data ? validation.data.capabilities : null;
  const caps = liveCaps ?? providerCaps;
  const issues = canValidate ? (validation.data?.issues ?? []) : [];
  const issueFor = (field: string) => issues.find((i) => i.field === field && i.level !== "error")?.message ?? null;

  const applyServerErrors = (error: ApiError) => {
    const map = fieldErrors(error);
    let mapped = false;
    for (const [apiField, message] of Object.entries(map)) {
      const key = FIELD_MAP[apiField.split(".").pop() ?? apiField];
      if (key) {
        setError(key, { type: "server", message });
        mapped = true;
      }
    }
    if (error.status === 409) {
      setError("name", { type: "server", message: error.message });
      mapped = true;
    }
    return mapped;
  };

  const save = useApiMutation(
    (v: FormValues) => (model ? api<ModelConfig>(`/models/${model.id}`, { method: "PUT", body: toPayload(v, projectId, extra) }) : api<ModelConfig>("/models", { method: "POST", body: toPayload(v, projectId, extra) })),
    {
      invalidate: [["models"]],
      toastError: false,
      successMessage: (m) => (model ? `Saved "${m.name}"` : `Model "${m.name}" created`),
      onSuccess: (m) => {
        form.reset(fromModel(m));
        if (!model) router.push(`/models/${m.id}`);
      },
      onError: (err) => void applyServerErrors(err),
    },
  );
  const archive = useApiMutation((id: string) => api<void>(`/models/${id}`, { method: "DELETE" }), {
    invalidate: [["models"]],
    successMessage: "Model archived",
    onSuccess: () => router.push("/models"),
  });

  const allow = providers.data?.api_key_env_allowlist ?? [];
  const prefix = providers.data?.api_key_env_prefix ?? "EVALBENCH_PROVIDER_KEY_";

  const ignored = {
    temperature: caps && !caps.supports_temperature && values.temperature !== "" ? (issueFor("temperature") ?? "This provider/model does not accept temperature; the value will not be sent.") : issueFor("temperature"),
    top_p: caps && !caps.supports_top_p && values.top_p !== "" ? (issueFor("top_p") ?? "This provider/model does not accept top-p; the value will not be sent.") : issueFor("top_p"),
    seed: caps && !caps.supports_seed && values.seed !== "" ? (issueFor("seed") ?? "This provider ignores seeds; outputs may not be reproducible.") : issueFor("seed"),
    system_prompt: caps && !caps.supports_system_prompt && values.system_prompt !== "" ? "This provider does not support a system prompt." : issueFor("system_prompt"),
    structured_output: caps && !caps.supports_structured_output && values.structured_output ? (issueFor("structured_output") ?? "Structured output is not supported by this provider.") : issueFor("structured_output"),
    streaming: caps && !caps.supports_streaming && values.streaming ? (issueFor("streaming") ?? "Streaming is not supported by this provider adapter.") : issueFor("streaming"),
  };

  if (providers.isError && !providers.data) return <ErrorState error={providers.error} onRetry={() => void providers.refetch()} title="Could not load provider capabilities" />;
  if (!providers.data) return <LoadingState variant="form" />;

  return (
    <div className="grid items-start gap-6 xl:grid-cols-[minmax(0,1fr)_22rem]">
      <form
        noValidate
        aria-label="Model configuration"
        onSubmit={form.handleSubmit((v) => save.mutate(v))}
        className="rounded-lg border border-border bg-surface px-5 py-5 shadow-card"
      >
        {readOnly ? (
          <Alert tone="neutral" title="This configuration is archived" className="mb-5">
            It is kept so historical runs keep their reference. The API has no un-archive operation; create a new configuration to evaluate this model again.
          </Alert>
        ) : null}
        <fieldset disabled={readOnly} className="contents">
          <FormSection title="Identity" description="How this configuration is named in runs and reports, and which adapter talks to the model.">
            <Field label="Name" required error={e.name?.message} hint="Unique within the project. Shown as the model label in results.">
              <Input autoComplete="off" {...register("name")} />
            </Field>
            <div className="grid gap-4 sm:grid-cols-2">
              <Field label="Provider" required error={e.provider?.message}>
                <Select {...register("provider")}>
                  <option value="">Select a provider…</option>
                  {Object.values(providers.data.providers).map((p) => (
                    <option key={p.provider} value={p.provider}>
                      {p.provider}
                      {p.is_mock ? " (mock — synthetic outputs)" : p.is_local ? " (local)" : ""}
                    </option>
                  ))}
                </Select>
              </Field>
              <Field label="Model identifier" required error={e.model_id?.message} hint="The id the provider expects, e.g. a model name or repository id.">
                <Input className="font-mono" autoComplete="off" spellCheck={false} {...register("model_id")} />
              </Field>
            </div>
            <Field label="Revision" error={e.revision?.message} hint="Optional pinned revision / snapshot (commit, tag or dated version) for reproducibility.">
              <Input className="font-mono" autoComplete="off" spellCheck={false} {...register("revision")} />
            </Field>
          </FormSection>

          <FormSection title="Endpoint & credentials" description="The dashboard never sees API keys. The API server reads them from its own environment.">
            <Field
              label="Endpoint URL"
              required={!!caps?.requires_base_url}
              error={e.base_url?.message ?? (caps?.requires_base_url && values.base_url === "" ? null : undefined)}
              hint={
                <>
                  {caps?.requires_base_url ? "Required for this provider. " : "Optional. "}
                  {caps?.default_base_url ? (
                    <>
                      Default: <code className="font-mono">{caps.default_base_url}</code>.{" "}
                    </>
                  ) : null}
                  {providers.data.allowed_endpoint_hosts.length ? <>Allowed hosts on this server: {providers.data.allowed_endpoint_hosts.join(", ")}.</> : null}
                </>
              }
            >
              <Input className="font-mono" type="url" inputMode="url" autoComplete="off" spellCheck={false} placeholder={caps?.default_base_url ?? "https://…"} {...register("base_url")} />
            </Field>
            <Field
              label="API key environment variable"
              error={e.api_key_env?.message}
              hint={
                <>
                  The <strong>name</strong> of an environment variable set on the API server — never the key itself. Allowed: {allow.map((a, i) => (
                    <React.Fragment key={a}>
                      {i > 0 ? ", " : ""}
                      <code className="font-mono">{a}</code>
                    </React.Fragment>
                  ))}{" "}
                  or any name starting with <code className="font-mono">{prefix}</code>.
                  {caps?.default_api_key_env ? (
                    <>
                      {" "}
                      Leave empty to use this provider&apos;s default, <code className="font-mono">{caps.default_api_key_env}</code>.
                    </>
                  ) : caps && !caps.requires_api_key ? (
                    " This provider does not require a key."
                  ) : null}
                </>
              }
            >
              <Input className="font-mono" autoComplete="off" spellCheck={false} placeholder={caps?.default_api_key_env ?? "e.g. OPENAI_API_KEY"} list="key-env-names" {...register("api_key_env")} />
            </Field>
            <datalist id="key-env-names">
              {allow.map((a) => (
                <option key={a} value={a} />
              ))}
            </datalist>
          </FormSection>

          <FormSection title="Generation" description="Sampling parameters sent with every request. Parameters a provider does not accept are flagged instead of silently dropped.">
            <div className="grid gap-4 sm:grid-cols-3">
              <Field label="Temperature" error={e.temperature?.message} hint={ignored.temperature ? <IgnoredNote>{ignored.temperature}</IgnoredNote> : "0 – 2. Empty = provider default."}>
                <Input inputMode="decimal" className="font-mono" {...register("temperature")} />
              </Field>
              <Field label="Top-p" error={e.top_p?.message} hint={ignored.top_p ? <IgnoredNote>{ignored.top_p}</IgnoredNote> : "0 – 1 (exclusive of 0). Empty = provider default."}>
                <Input inputMode="decimal" className="font-mono" {...register("top_p")} />
              </Field>
              <Field label="Seed" error={e.seed?.message} hint={ignored.seed ? <IgnoredNote>{ignored.seed}</IgnoredNote> : "Integer. Empty = unseeded."}>
                <Input inputMode="numeric" className="font-mono" {...register("seed")} />
              </Field>
            </div>
            <div className="grid gap-4 sm:grid-cols-3">
              <Field label="Max output tokens" required error={e.max_output_tokens?.message}>
                <Input inputMode="numeric" className="font-mono" {...register("max_output_tokens")} />
              </Field>
              <Field label="Context window" error={e.context_window?.message} hint="Tokens. Optional; used for prompt-length checks.">
                <Input inputMode="numeric" className="font-mono" {...register("context_window")} />
              </Field>
            </div>
            <Field label="System prompt" error={e.system_prompt?.message} hint={ignored.system_prompt ? <IgnoredNote>{ignored.system_prompt}</IgnoredNote> : "Optional. Sent with every request of this configuration."}>
              <Textarea rows={4} className="font-mono text-[13px]" {...register("system_prompt")} />
            </Field>
            <Controller
              control={control}
              name="structured_output"
              render={({ field }) => <ToggleRow id="structured_output" label="Structured output" hint="Ask the provider for JSON output (JSON mode / guided decoding)." checked={field.value} onChange={field.onChange} note={ignored.structured_output} />}
            />
            <Controller
              control={control}
              name="streaming"
              render={({ field }) => <ToggleRow id="streaming" label="Streaming" hint="Stream tokens; enables time-to-first-token measurements." checked={field.value} onChange={field.onChange} note={ignored.streaming} />}
            />
          </FormSection>

          <FormSection title="Reliability" description="Timeout and retry policy for provider calls (per request, before per-sample retries of a run).">
            <div className="grid gap-4 sm:grid-cols-4">
              <Field label="Timeout (s)" required error={e.timeout_s?.message}>
                <Input inputMode="decimal" className="font-mono" {...register("timeout_s")} />
              </Field>
              <Field label="Max retries" required error={e.retry_max_retries?.message}>
                <Input inputMode="numeric" className="font-mono" {...register("retry_max_retries")} />
              </Field>
              <Field label="Base delay (s)" required error={e.retry_base_delay_s?.message}>
                <Input inputMode="decimal" className="font-mono" {...register("retry_base_delay_s")} />
              </Field>
              <Field label="Max delay (s)" required error={e.retry_max_delay_s?.message}>
                <Input inputMode="decimal" className="font-mono" {...register("retry_max_delay_s")} />
              </Field>
            </div>
            <Controller
              control={control}
              name="retry_jitter"
              render={({ field }) => <ToggleRow id="retry_jitter" label="Jitter" hint="Randomise exponential back-off delays to avoid synchronized retries." checked={field.value} onChange={field.onChange} />}
            />
          </FormSection>

          <FormSection title="Pricing" description="Used to compute cost from token counts. Leave empty when unknown: cost is then reported as n/a, not as 0.">
            <div className="grid gap-4 sm:grid-cols-3">
              <Field label="Input price / 1M tokens" error={e.price_input?.message}>
                <Input inputMode="decimal" className="font-mono" {...register("price_input")} />
              </Field>
              <Field label="Output price / 1M tokens" error={e.price_output?.message}>
                <Input inputMode="decimal" className="font-mono" {...register("price_output")} />
              </Field>
              <Field label="Currency" required error={e.currency?.message}>
                <Input className="font-mono uppercase" maxLength={8} {...register("currency")} />
              </Field>
            </div>
          </FormSection>
        </fieldset>

        {save.error && !(save.error.status === 409) ? (
          <Alert tone="danger" title="The server rejected this configuration" className="mt-2">
            {errorMessage(save.error)}
            {save.error.detailLines.length ? (
              <ul className="mt-1 list-disc pl-4">
                {save.error.detailLines.map((l, i) => (
                  <li key={i}>{l}</li>
                ))}
              </ul>
            ) : null}
          </Alert>
        ) : null}

        <div className="mt-5 flex flex-wrap items-center gap-2 border-t border-border pt-4">
          <Button type="submit" disabled={readOnly || save.isPending}>
            {save.isPending ? <Loader className="animate-spin" /> : <Save />}
            {model ? "Save changes" : "Create model"}
          </Button>
          <Button asChild variant="secondary">
            <Link href="/models">Cancel</Link>
          </Button>
          {model && !model.archived ? (
            <Button
              variant="destructive-outline"
              className="ml-auto"
              disabled={archive.isPending}
              onClick={async () => {
                if (await confirm({ title: `Archive "${model.name}"?`, description: "The configuration is hidden from pickers. Existing runs keep their snapshot and results. This cannot be undone from the dashboard.", confirmLabel: "Archive", destructive: true })) {
                  archive.mutate(model.id);
                }
              }}
            >
              <Archive /> Archive
            </Button>
          ) : null}
        </div>
      </form>

      <aside className="space-y-4 xl:sticky xl:top-16" aria-label="Capabilities and validation">
        <Card>
          <CardHeader>
            <div>
              <CardTitle>Capabilities</CardTitle>
              <CardDescription>Live from the API for the selected provider{liveCaps ? " and model" : ""}.</CardDescription>
            </div>
            {validation.isFetching ? <Loader className="size-4 animate-spin text-muted-foreground" aria-label="Validating" /> : null}
          </CardHeader>
          <CardContent>
            <CapabilityPanel caps={caps} source={liveCaps ? "model" : caps ? "provider" : null} />
          </CardContent>
        </Card>
        <Card>
          <CardHeader>
            <div>
              <CardTitle>Server validation</CardTitle>
              <CardDescription>
                Result of <code className="font-mono">POST /models/validate</code> for the values in the form. Nothing is saved.
              </CardDescription>
            </div>
          </CardHeader>
          <CardContent>
            {!canValidate ? (
              <p className="text-sm text-muted-foreground">Fill in name, provider and model identifier (and fix any field errors) to validate against the server.</p>
            ) : validation.error ? (
              <Alert tone="danger" title={validation.error.isNetwork ? "API unreachable" : "Rejected by server policy"}>
                {errorMessage(validation.error)}
                {validation.error.detailLines.length && !fieldErrors(validation.error)[Object.keys(fieldErrors(validation.error))[0] ?? ""] ? (
                  <ul className="mt-1 list-disc pl-4">
                    {validation.error.detailLines.map((l, i) => (
                      <li key={i}>{l}</li>
                    ))}
                  </ul>
                ) : null}
              </Alert>
            ) : !validation.data ? (
              <LoadingState variant="form" rows={2} />
            ) : (
              <div className="space-y-3">
                <div className="flex items-center gap-2 text-sm font-medium" data-testid="validation-verdict" data-valid={validation.data.valid}>
                  {validation.data.valid ? <CircleCheck className="size-4 text-success" aria-hidden /> : <CircleX className="size-4 text-danger" aria-hidden />}
                  {validation.data.valid ? "No blocking issues" : "Blocking issues found"}
                </div>
                {issues.length ? <IssueList issues={issues} /> : <p className="text-sm text-muted-foreground">The server reported no issues for this configuration.</p>}
              </div>
            )}
          </CardContent>
        </Card>
        {model ? (
          <Card>
            <CardHeader>
              <CardTitle>Stored configuration</CardTitle>
            </CardHeader>
            <CardContent>
              <KeyValue
                columns={1}
                items={[
                  { label: "Config checksum (SHA-256)", value: <Mono value={model.config_checksum} truncate={24} /> },
                  { label: "Model id", value: <Mono value={model.id} truncate={24} /> },
                ]}
              />
            </CardContent>
          </Card>
        ) : null}
      </aside>

      <div className="xl:col-span-2">
        <TestConnection model={model} dirty={formState.isDirty} />
      </div>
    </div>
  );
}
