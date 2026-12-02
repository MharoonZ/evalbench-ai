"use client";

import { zodResolver } from "@hookform/resolvers/zod";
import { Plus, Trash2 } from "lucide-react";
import * as React from "react";
import { useFieldArray, useForm } from "react-hook-form";
import { z } from "zod";

import { Button } from "@/components/ui/button";
import { Dialog, DialogBody, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Field } from "@/components/ui/form";
import { Input, Textarea } from "@/components/ui/input";
import type { EvaluationSample } from "@/lib/api/types";
import { jsonObjectField, parseJsonObject } from "@/lib/form";

const schema = z.object({
  id: z.string().trim().min(1, "Sample id is required").max(200),
  input: z.string().refine((v) => v.trim() !== "", "Input is required"),
  expected_output: z.string(),
  context_documents: z.array(z.object({ text: z.string() })),
  ground_truth_evidence: z.string(),
  category: z.string().trim().max(200),
  difficulty: z.string().trim().max(200),
  tags: z.string(),
  split: z.string().trim().max(50),
  metadata: jsonObjectField(),
  rubric: jsonObjectField({ nullable: true }),
});
type FormValues = z.infer<typeof schema>;

const pretty = (v: unknown) => (v && typeof v === "object" && Object.keys(v as object).length ? JSON.stringify(v, null, 2) : "");

function toForm(s: EvaluationSample | null): FormValues {
  return {
    id: s?.id ?? "",
    input: s?.input ?? "",
    expected_output: s?.expected_output ?? "",
    context_documents: (s?.context_documents ?? []).map((text) => ({ text })),
    ground_truth_evidence: (s?.ground_truth_evidence ?? []).join("\n"),
    category: s?.category ?? "",
    difficulty: s?.difficulty ?? "",
    tags: (s?.tags ?? []).join(", "),
    split: s?.split ?? "",
    metadata: pretty(s?.metadata),
    rubric: pretty(s?.rubric),
  };
}

function fromForm(v: FormValues, base: EvaluationSample | null): EvaluationSample {
  return {
    id: v.id.trim(),
    input: v.input,
    expected_output: v.expected_output === "" ? null : v.expected_output,
    context_documents: v.context_documents.map((d) => d.text).filter((t) => t.trim() !== ""),
    ground_truth_evidence: v.ground_truth_evidence.split("\n").map((l) => l.trim()).filter(Boolean),
    category: v.category.trim() || null,
    difficulty: v.difficulty.trim() || null,
    tags: v.tags.split(",").map((t) => t.trim()).filter(Boolean),
    metadata: parseJsonObject(v.metadata) ?? {},
    rubric: parseJsonObject(v.rubric),
    expected_tool_behavior: base?.expected_tool_behavior ?? null,
    split: v.split.trim() || null,
  };
}

/** Form for one dataset sample. `sample = null` adds a new one; ids of existing samples are fixed. */
export function SampleEditorDialog({ open, onOpenChange, sample, existingIds, onSave }: { open: boolean; onOpenChange: (o: boolean) => void; sample: EvaluationSample | null; existingIds: (id: string) => boolean; onSave: (s: EvaluationSample) => void }) {
  const form = useForm<FormValues>({ resolver: zodResolver(schema), defaultValues: toForm(sample) });
  const docs = useFieldArray({ control: form.control, name: "context_documents" });
  const e = form.formState.errors;
  React.useEffect(() => {
    if (open) form.reset(toForm(sample));
  }, [open, sample, form]);

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent size="lg">
        <form
          noValidate
          className="flex min-h-0 flex-1 flex-col"
          onSubmit={form.handleSubmit((v) => {
            if (!sample && existingIds(v.id.trim())) {
              form.setError("id", { message: `A sample with id "${v.id.trim()}" already exists in this version` });
              return;
            }
            onSave(fromForm(v, sample));
            onOpenChange(false);
          })}
        >
          <DialogHeader>
            <DialogTitle>{sample ? `Edit sample ${sample.id}` : "Add sample"}</DialogTitle>
            <DialogDescription>Changes are staged locally and only stored when you save a new dataset version.</DialogDescription>
          </DialogHeader>
          <DialogBody className="space-y-4">
            <div className="grid gap-4 sm:grid-cols-2">
              <Field label="Sample id" required error={e.id?.message} hint={sample ? "The id identifies the sample across versions and cannot be changed." : "Unique within the dataset version. If the id already exists on another page of this version, saving replaces that sample."}>
                <Input className="font-mono" readOnly={!!sample} aria-readonly={!!sample} autoComplete="off" {...form.register("id")} />
              </Field>
              <Field label="Split" error={e.split?.message} hint="Optional: train, validation, test…">
                <Input className="font-mono" autoComplete="off" {...form.register("split")} />
              </Field>
            </div>
            <Field label="Input" required error={e.input?.message}>
              <Textarea rows={4} className="font-mono text-[13px]" {...form.register("input")} />
            </Field>
            <Field label="Expected output" error={e.expected_output?.message} hint="Leave empty when there is no reference answer; reference-based scorers will then report MISSING_DATA instead of a score.">
              <Textarea rows={2} className="font-mono text-[13px]" {...form.register("expected_output")} />
            </Field>
            <div className="space-y-2">
              <div className="flex items-center justify-between">
                <p className="text-xs font-medium">Context documents ({docs.fields.length})</p>
                <Button variant="secondary" size="sm" onClick={() => docs.append({ text: "" })}>
                  <Plus /> Add document
                </Button>
              </div>
              {docs.fields.length === 0 ? <p className="text-xs text-muted-foreground">No context documents. Add them for RAG-style and faithfulness evaluations.</p> : null}
              {docs.fields.map((f, i) => (
                <div key={f.id} className="flex items-start gap-2">
                  <Textarea rows={2} aria-label={`Context document ${i + 1}`} className="font-mono text-[13px]" {...form.register(`context_documents.${i}.text`)} />
                  <Button variant="ghost" size="icon" aria-label={`Remove context document ${i + 1}`} onClick={() => docs.remove(i)}>
                    <Trash2 />
                  </Button>
                </div>
              ))}
            </div>
            <Field label="Ground-truth evidence" hint="One passage per line: the text that supports the expected output.">
              <Textarea rows={2} className="font-mono text-[13px]" {...form.register("ground_truth_evidence")} />
            </Field>
            <div className="grid gap-4 sm:grid-cols-3">
              <Field label="Category" error={e.category?.message}>
                <Input autoComplete="off" {...form.register("category")} />
              </Field>
              <Field label="Difficulty" error={e.difficulty?.message}>
                <Input autoComplete="off" {...form.register("difficulty")} />
              </Field>
              <Field label="Tags" hint="Comma-separated.">
                <Input autoComplete="off" {...form.register("tags")} />
              </Field>
            </div>
            <div className="grid gap-4 sm:grid-cols-2">
              <Field label="Metadata (JSON object)" error={e.metadata?.message} hint="Free-form; scorers can read keys such as keywords, pattern or schema.">
                <Textarea rows={5} spellCheck={false} className="font-mono text-xs" placeholder="{}" {...form.register("metadata")} />
              </Field>
              <Field label="Rubric (JSON object)" error={e.rubric?.message} hint="Optional per-sample rubric for the judge_rubric scorer.">
                <Textarea rows={5} spellCheck={false} className="font-mono text-xs" placeholder="none" {...form.register("rubric")} />
              </Field>
            </div>
          </DialogBody>
          <DialogFooter>
            <Button variant="secondary" onClick={() => onOpenChange(false)}>
              Cancel
            </Button>
            <Button type="submit">{sample ? "Stage changes" : "Stage new sample"}</Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  );
}
