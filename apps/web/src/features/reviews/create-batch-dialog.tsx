"use client";

import { zodResolver } from "@hookform/resolvers/zod";
import { Loader } from "lucide-react";
import { useRouter } from "next/navigation";
import * as React from "react";
import { useForm, useWatch } from "react-hook-form";
import { z } from "zod";

import { Alert } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { Dialog, DialogBody, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Field } from "@/components/ui/form";
import { Input, Select } from "@/components/ui/input";
import { api, errorMessage } from "@/lib/api/client";
import { useApiMutation, useRun, useRuns } from "@/lib/api/hooks";
import type { Run } from "@/lib/api/types";
import { numberField, toNullableNumber, toNumber } from "@/lib/form";
import { notify } from "@/lib/toast";

const schema = z
  .object({
    run_id: z.string().min(1, "Choose a run"),
    model_a: z.string().min(1, "Choose model A"),
    model_b: z.string().min(1, "Choose model B"),
    batch: z.string().trim().max(200),
    required_reviews: numberField({ min: 1, max: 10, int: true, required: true, label: "Required reviews" }),
    selection: z.enum(["all", "disagreements", "failures"]),
    limit: numberField({ min: 1, max: 5000, int: true, label: "Limit" }),
  })
  .refine((v) => !v.model_a || v.model_a !== v.model_b, { path: ["model_b"], message: "Choose two different models" });
type FormValues = z.infer<typeof schema>;

interface FromRunResult {
  batch: string;
  created: number;
  skipped_existing: number;
  data_origin: string;
}

/** "Create review batch from a run": one blind comparison per shared sample of two models (POST /reviews/from-run). */
export function CreateReviewBatchDialog({ open, onOpenChange, projectId, presetRun }: { open: boolean; onOpenChange: (o: boolean) => void; projectId: string; presetRun?: Pick<Run, "id" | "name"> | null }) {
  const router = useRouter();
  const runs = useRuns(projectId, { limit: 100, offset: 0 });
  const form = useForm<FormValues>({
    resolver: zodResolver(schema),
    defaultValues: { run_id: presetRun?.id ?? "", model_a: "", model_b: "", batch: "", required_reviews: "2", selection: "all", limit: "" },
  });
  const e = form.formState.errors;
  const runId = useWatch({ control: form.control, name: "run_id" });
  const run = useRun(runId);
  const labels = React.useMemo(() => (run.data?.run_models ?? []).map((m) => m.label), [run.data]);
  React.useEffect(() => {
    if (labels.length >= 2) {
      if (!labels.includes(form.getValues("model_a"))) form.setValue("model_a", labels[0]);
      if (!labels.includes(form.getValues("model_b")) || form.getValues("model_b") === form.getValues("model_a")) form.setValue("model_b", labels[1]);
    }
  }, [labels, form]);

  const create = useApiMutation(
    (v: FormValues) =>
      api<FromRunResult>("/reviews/from-run", {
        method: "POST",
        body: { run_id: v.run_id, model_a: v.model_a, model_b: v.model_b, batch: v.batch.trim() || null, required_reviews: toNumber(v.required_reviews, 2), selection: v.selection, limit: toNullableNumber(v.limit) },
      }),
    {
      invalidate: [["reviews"], ["overview"]],
      toastError: false,
      onSuccess: (r) => {
        if (r.created === 0) {
          notify.warning("No review items were created", r.skipped_existing ? `${r.skipped_existing} matching items already exist in batch "${r.batch}".` : "No samples matched the selection (both models must have completed the sample).");
        } else {
          notify.success(`Created ${r.created} review item${r.created === 1 ? "" : "s"}`, `Batch "${r.batch}"${r.skipped_existing ? ` · ${r.skipped_existing} already existed` : ""}`);
        }
        onOpenChange(false);
        router.push(`/reviews/${encodeURIComponent(r.batch)}`);
      },
    },
  );
  const eligible = (runs.data?.items ?? []).filter((r) => Object.keys(r.summary?.models ?? {}).length >= 2 && ["COMPLETED", "PARTIALLY_COMPLETED", "CANCELLED", "FAILED"].includes(r.status));

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent size="md">
        <form noValidate className="flex min-h-0 flex-1 flex-col" onSubmit={form.handleSubmit((v) => create.mutate(v))}>
          <DialogHeader>
            <DialogTitle>Create review batch from a run</DialogTitle>
            <DialogDescription>Creates one blind pairwise comparison per sample that both models completed. Reviewers never see which model produced which response.</DialogDescription>
          </DialogHeader>
          <DialogBody className="space-y-4">
            <Field label="Evaluation run" required error={e.run_id?.message} hint={presetRun ? undefined : "Finished runs with at least two models."}>
              <Select {...form.register("run_id")} disabled={!!presetRun}>
                {presetRun ? <option value={presetRun.id}>{presetRun.name}</option> : <option value="">Select a run…</option>}
                {!presetRun
                  ? eligible.map((r) => (
                      <option key={r.id} value={r.id}>
                        {r.name} · {r.id.slice(0, 8)}
                      </option>
                    ))
                  : null}
              </Select>
            </Field>
            {!presetRun && runs.data && eligible.length === 0 ? (
              <Alert tone="neutral" title="No eligible runs">
                A review batch needs a finished run that evaluated at least two models.
              </Alert>
            ) : null}
            <div className="grid gap-4 sm:grid-cols-2">
              <Field label="Model A" required error={e.model_a?.message}>
                <Select {...form.register("model_a")} disabled={labels.length === 0}>
                  {labels.length === 0 ? <option value="">{runId ? "Loading models…" : "Choose a run first"}</option> : null}
                  {labels.map((l) => (
                    <option key={l} value={l}>
                      {l}
                    </option>
                  ))}
                </Select>
              </Field>
              <Field label="Model B" required error={e.model_b?.message}>
                <Select {...form.register("model_b")} disabled={labels.length === 0}>
                  {labels.length === 0 ? <option value="">{runId ? "Loading models…" : "Choose a run first"}</option> : null}
                  {labels.map((l) => (
                    <option key={l} value={l}>
                      {l}
                    </option>
                  ))}
                </Select>
              </Field>
            </div>
            <Field label="Batch name" error={e.batch?.message} hint="Optional. Defaults to run-<id>-<A>-vs-<B>. Re-using a name adds only samples that are not in the batch yet.">
              <Input autoComplete="off" {...form.register("batch")} />
            </Field>
            <div className="grid gap-4 sm:grid-cols-3">
              <Field label="Samples" hint="Which samples to include.">
                <Select {...form.register("selection")}>
                  <option value="all">All shared samples</option>
                  <option value="disagreements">Only where exactly one model passed</option>
                  <option value="failures">Only where at least one did not pass</option>
                </Select>
              </Field>
              <Field label="Reviews per item" required error={e.required_reviews?.message} hint="Independent human reviews needed for consensus.">
                <Input inputMode="numeric" className="font-mono" {...form.register("required_reviews")} />
              </Field>
              <Field label="Limit" error={e.limit?.message} hint="Optional maximum number of items.">
                <Input inputMode="numeric" className="font-mono" {...form.register("limit")} />
              </Field>
            </div>
            {create.error ? (
              <Alert tone="danger" title="The batch could not be created">
                {errorMessage(create.error)}
              </Alert>
            ) : null}
          </DialogBody>
          <DialogFooter>
            <Button variant="secondary" onClick={() => onOpenChange(false)}>
              Cancel
            </Button>
            <Button type="submit" disabled={create.isPending}>
              {create.isPending ? <Loader className="animate-spin" /> : null} Create batch
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  );
}
