"use client";

import { zodResolver } from "@hookform/resolvers/zod";
import { Gavel, Loader } from "lucide-react";
import Link from "next/link";
import * as React from "react";
import { useForm, useWatch } from "react-hook-form";
import { z } from "zod";

import { seriesColor } from "@/components/charts";
import { KeyValue, TextBlock, TimeAgo } from "@/components/shared/misc";
import { PageHeader } from "@/components/shared/page-header";
import { MockBadge, SyntheticBadge } from "@/components/shared/provenance";
import { ErrorState, LoadingState } from "@/components/shared/states";
import { StatusBadge } from "@/components/shared/status-badge";
import { Alert } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Field } from "@/components/ui/form";
import { Select, Textarea } from "@/components/ui/input";
import { api, errorMessage } from "@/lib/api/client";
import { useApiMutation, useReviewDetail, useReviewMeta } from "@/lib/api/hooks";
import type { Annotation, ReviewDetail, ReviewMeta } from "@/lib/api/types";
import { formatSeconds } from "@/lib/format";

import { AnnotatorBadge } from "./batch-page";
import { ResponsePanel } from "./response-panel";

const OUTCOME_LABEL: Record<string, string> = { preference: "Preference", tie: "Tie", insufficient_evidence: "Insufficient evidence", invalid_comparison: "Invalid comparison" };

function AnnotationCard({ a, review }: { a: Annotation; review: ReviewDetail }) {
  const rubric = new Map(review.rubric.map((c) => [c.key, c.label]));
  const winner = (w: string) => (w === "A" ? `A (${review.candidate_a.label})` : w === "B" ? `B (${review.candidate_b.label})` : w === "tie" ? "Tie" : "N/A");
  return (
    <li className="rounded-md border border-border p-3" data-testid="annotation" data-annotator={a.annotator_type}>
      <div className="flex flex-wrap items-center gap-2">
        <AnnotatorBadge type={a.annotator_type} />
        <code className="font-mono text-xs">{a.reviewer}</code>
        <Badge variant="outline">revision {a.revision}</Badge>
        <span className="ml-auto text-xs text-muted-foreground">
          <TimeAgo value={a.created_at} />
        </span>
      </div>
      <p className="mt-2 text-sm">
        <span className="font-medium">{a.outcome === "preference" ? (a.preference_label ?? `Preference ${a.preference}`) : (OUTCOME_LABEL[a.outcome] ?? a.outcome)}</span>
        {a.outcome === "preference" ? <span className="ml-1.5 font-mono text-xs text-muted-foreground">({a.preference} on the canonical 1–8 scale, 1 = strongly prefer A)</span> : null}
      </p>
      <p className="mt-0.5 text-xs text-muted-foreground">
        Saw {a.a_shown_first ? "A" : "B"} as “Response 1”
        {a.time_spent_s !== null ? ` · ${formatSeconds(a.time_spent_s)} active time` : ""}
      </p>
      {a.rationale ? <p className="mt-2 rounded-md bg-surface-2/60 px-2.5 py-1.5 text-sm">{a.rationale}</p> : <p className="mt-2 text-xs text-subtle-foreground">No overall rationale recorded.</p>}
      {Object.keys(a.criteria ?? {}).length ? (
        <ul className="mt-2 space-y-1 text-xs">
          {Object.entries(a.criteria).map(([k, v]) => (
            <li key={k}>
              <span className="font-medium">{rubric.get(k) ?? k}:</span> {winner(v.winner)}
              {v.rationale ? <span className="text-muted-foreground"> — {v.rationale}</span> : null}
            </li>
          ))}
        </ul>
      ) : null}
    </li>
  );
}

function AdjudicationForm({ review, meta }: { review: ReviewDetail; meta: ReviewMeta }) {
  const min = meta.min_rationale_chars;
  const schema = React.useMemo(
    () =>
      z
        .object({
          outcome: z.enum(["preference", "tie", "insufficient_evidence", "invalid_comparison"]),
          preference: z.string(),
          note: z.string().refine((v) => v.trim().length >= min, `Explain the decision in at least ${min} characters`),
        })
        .refine((v) => v.outcome !== "preference" || v.preference !== "", { path: ["preference"], message: "Choose the adjudicated preference" }),
    [min],
  );
  type Form = z.infer<typeof schema>;
  const form = useForm<Form>({
    resolver: zodResolver(schema),
    defaultValues: { outcome: review.adjudication?.outcome ?? "preference", preference: review.adjudication?.preference ? String(review.adjudication.preference) : "", note: review.adjudication?.note ?? "" },
  });
  const outcome = useWatch({ control: form.control, name: "outcome" });
  const e = form.formState.errors;
  const save = useApiMutation((v: Form) => api(`/reviews/${review.id}/adjudicate`, { method: "POST", body: { outcome: v.outcome, preference: v.outcome === "preference" ? Number(v.preference) : null, note: v.note.trim() } }), {
    invalidate: [["reviews"]],
    toastError: false,
    successMessage: "Adjudication saved",
  });
  return (
    <form noValidate className="space-y-4" aria-label="Adjudication" onSubmit={form.handleSubmit((v) => save.mutate(v))}>
      <div className="grid gap-4 sm:grid-cols-2">
        <Field label="Final outcome" required error={e.outcome?.message}>
          <Select {...form.register("outcome")} data-testid="adjudicate-outcome">
            {meta.outcomes.map((o) => (
              <option key={o} value={o}>
                {OUTCOME_LABEL[o] ?? o}
              </option>
            ))}
          </Select>
        </Field>
        <Field label="Preference (canonical: A / B)" required={outcome === "preference"} error={e.preference?.message} hint={outcome === "preference" ? `A = ${review.candidate_a.label}, B = ${review.candidate_b.label}` : "Only used for the outcome “Preference”."}>
          <Select {...form.register("preference")} disabled={outcome !== "preference"} data-testid="adjudicate-preference">
            <option value="">Select…</option>
            {meta.scale.map((s) => (
              <option key={s.value} value={s.value}>
                {s.value} — {s.canonical_label}
              </option>
            ))}
          </Select>
        </Field>
      </div>
      <Field label="Adjudication note" required error={e.note?.message} hint={`Why this outcome is correct, citing the evidence (at least ${min} characters). Stored with the item and in the audit log.`}>
        <Textarea rows={3} {...form.register("note")} />
      </Field>
      {save.error ? (
        <Alert tone="danger" title="The adjudication was rejected">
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
      <Button type="submit" disabled={save.isPending} data-testid="adjudicate-submit">
        {save.isPending ? <Loader className="animate-spin" /> : <Gavel />} {review.adjudication ? "Update adjudication" : "Adjudicate"}
      </Button>
    </form>
  );
}

export function ReviewItemPage({ batch, id }: { batch: string; id: string }) {
  const q = useReviewDetail(id);
  const meta = useReviewMeta();
  const base = `/reviews/${encodeURIComponent(batch)}`;
  const crumbs = [{ label: "Human Review", href: "/reviews" }, { label: batch, href: base }, { label: `Item ${id.slice(0, 8)}` }];
  const r = q.data;
  if (!r) {
    return (
      <>
        <PageHeader title="Review item" breadcrumbs={crumbs} />
        {q.isError ? <ErrorState error={q.error} onRetry={() => void q.refetch()} title={q.error?.status === 403 ? "Unblinded detail is restricted" : undefined} /> : <LoadingState variant="detail" />}
        {q.error?.status === 403 ? <p className="mt-2 text-center text-sm text-muted-foreground">This view reveals which model produced which response, so the API only serves it to editors and admins. Switch the acting user in the top bar.</p> : null}
      </>
    );
  }
  const groups: Record<string, Annotation[]> = { human: [], automated: [], synthetic: [] };
  for (const a of r.annotations) (groups[a.annotator_type] ??= []).push(a);
  const c = r.consensus;
  return (
    <>
      <PageHeader
        title="Review item"
        breadcrumbs={crumbs}
        badges={
          <>
            <StatusBadge status={r.status} />
            {r.data_origin === "synthetic" ? <SyntheticBadge what="review data" /> : null}
            {r.is_calibration ? <Badge variant="outline">Calibration item</Badge> : null}
            <Badge variant="danger">Unblinded</Badge>
          </>
        }
        description="Editor view: model identities and every annotation are visible here. Do not share this view with reviewers who still have to judge the item."
        actions={
          <Button asChild variant="secondary">
            <Link href={base}>Back to batch</Link>
          </Button>
        }
      />
      <div className="space-y-5">
        <Card>
          <CardHeader>
            <CardTitle>Task</CardTitle>
          </CardHeader>
          <CardContent className="space-y-3">
            <TextBlock mono={false} className="text-sm">{r.task_prompt.trim()}</TextBlock>
            <div>
              <p className="mb-1 text-xs font-medium">Reference</p>
              <TextBlock mono={false} empty="no reference answer">{r.reference}</TextBlock>
            </div>
          </CardContent>
        </Card>

        <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          <ResponsePanel title="A" accent={seriesColor(0)} identity={<span className="flex items-center gap-1.5"><code className="font-mono text-xs" data-testid="candidate-a-label">{r.candidate_a.label}</code>{r.candidate_a.label.startsWith("mock") ? <MockBadge /> : null}</span>} response={r.candidate_a} kind={r.kind} showSignals />
          <ResponsePanel title="B" accent={seriesColor(1)} identity={<span className="flex items-center gap-1.5"><code className="font-mono text-xs" data-testid="candidate-b-label">{r.candidate_b.label}</code>{r.candidate_b.label.startsWith("mock") ? <MockBadge /> : null}</span>} response={r.candidate_b} kind={r.kind} showSignals />
        </div>

        <div className="grid gap-4 xl:grid-cols-2">
          <Card>
            <CardHeader>
              <div>
                <CardTitle>Human consensus</CardTitle>
                <CardDescription>Derived only from current human annotations ({r.required_reviews} required).</CardDescription>
              </div>
            </CardHeader>
            <CardContent>
              <KeyValue
                columns={2}
                items={[
                  { label: "Consensus status", value: <Badge variant={c.status === "agreed" ? "success" : c.status === "disagreement" ? "warning" : "neutral"} data-testid="consensus-status">{c.status}</Badge> },
                  { label: "Direction", value: c.direction ? <span className="font-mono">{c.direction}</span> : <span className="text-subtle-foreground">n/a</span> },
                  { label: "Mean preference (1–8)", value: c.mean_preference !== null ? <span className="font-mono">{c.mean_preference.toFixed(2)}</span> : <span className="text-subtle-foreground">n/a</span> },
                  { label: "Human annotations", value: <span className="font-mono">{c.n_annotations} / {r.required_reviews}</span> },
                  { label: "Spread", value: c.spread !== null ? <span className="font-mono">{c.spread}</span> : <span className="text-subtle-foreground">n/a</span> },
                  { label: "Gold preference", value: r.gold_preference !== null ? <span className="font-mono">{r.gold_preference}</span> : <span className="text-subtle-foreground">none (not a calibration item)</span> },
                ]}
              />
            </CardContent>
          </Card>
          <Card data-testid="adjudication-card">
            <CardHeader>
              <div>
                <CardTitle>Adjudication</CardTitle>
                <CardDescription>
                  {r.adjudication ? "This item was adjudicated. The adjudicated result overrides the consensus in exports and closes the item for new annotations." : r.status === "needs_adjudication" ? "Reviewers disagree. Decide the final outcome." : "Optional: an adjudication overrides the consensus in exports and closes the item for new annotations."}
                </CardDescription>
              </div>
            </CardHeader>
            <CardContent>{meta.data ? <AdjudicationForm key={r.adjudication ? "done" : "new"} review={r} meta={meta.data} /> : meta.isError ? <ErrorState compact error={meta.error} onRetry={() => void meta.refetch()} /> : <LoadingState variant="form" rows={2} />}</CardContent>
          </Card>
        </div>

        <Card>
          <CardHeader>
            <div>
              <CardTitle>Current annotations</CardTitle>
              <CardDescription>Grouped by annotator type; the groups are never merged.</CardDescription>
            </div>
          </CardHeader>
          <CardContent className="grid gap-4 xl:grid-cols-3">
            {(["human", "automated", "synthetic"] as const).map((t) => (
              <div key={t} className="space-y-2" data-testid={`annotations-${t}`}>
                <p className="flex items-center gap-2 text-xs font-medium">
                  <AnnotatorBadge type={t} /> <span className="text-muted-foreground">{groups[t].length}</span>
                </p>
                {groups[t].length === 0 ? <p className="text-xs text-muted-foreground">None.</p> : <ul className="space-y-2">{groups[t].map((a) => <AnnotationCard key={a.id} a={a} review={r} />)}</ul>}
              </div>
            ))}
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <div>
              <CardTitle>Review history</CardTitle>
              <CardDescription>Superseded revisions. Revising an annotation never deletes the earlier one.</CardDescription>
            </div>
          </CardHeader>
          <CardContent>{r.history.length === 0 ? <p className="text-sm text-muted-foreground">No annotation has been revised.</p> : <ul className="grid gap-2 xl:grid-cols-2" data-testid="review-history">{r.history.map((a) => <AnnotationCard key={a.id} a={a} review={r} />)}</ul>}</CardContent>
        </Card>
      </div>
    </>
  );
}
