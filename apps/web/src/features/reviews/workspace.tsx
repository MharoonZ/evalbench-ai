"use client";

import { useQueryClient } from "@tanstack/react-query";
import { ArrowLeft, CircleCheck, Eye, EyeOff, Keyboard, Loader, Save, SkipForward, Timer } from "lucide-react";
import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import * as React from "react";

import { PageHeader } from "@/components/shared/page-header";
import { SyntheticBadge } from "@/components/shared/provenance";
import { EmptyState, ErrorState, LoadingState } from "@/components/shared/states";
import { StatusBadge } from "@/components/shared/status-badge";
import { TextBlock } from "@/components/shared/misc";
import { Alert } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Textarea } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { api, ApiError, errorMessage } from "@/lib/api/client";
import { useApiMutation, useApiQuery, useBlindReview, useMe, useReviewBatches, useReviewMeta } from "@/lib/api/hooks";
import type { AnnotationIn, BlindReview, CriterionRating, ReviewMeta, ReviewOutcome } from "@/lib/api/types";
import { formatSeconds } from "@/lib/format";
import { useCurrentProject } from "@/lib/project";
import { notify } from "@/lib/toast";
import { cn } from "@/lib/utils";

import { ResponsePanel } from "./response-panel";

const SPECIAL: { outcome: Exclude<ReviewOutcome, "preference">; label: string; key: string; hint: string }[] = [
  { outcome: "tie", label: "Tie", key: "T", hint: "Both responses are equally good (or equally bad)." },
  { outcome: "insufficient_evidence", label: "Insufficient evidence", key: "I", hint: "You cannot decide from what is shown." },
  { outcome: "invalid_comparison", label: "Invalid comparison", key: "X", hint: "The item is broken: wrong task, empty or corrupted responses." },
];
const WINNERS: { value: CriterionRating["winner"]; label: string }[] = [
  { value: "1", label: "Response 1" },
  { value: "2", label: "Response 2" },
  { value: "tie", label: "Tie" },
  { value: "na", label: "N/A" },
];

interface FormState {
  outcome: ReviewOutcome | null;
  preference: number | null;
  criteria: Record<string, { winner: CriterionRating["winner"] | ""; rationale: string }>;
  rationale: string;
}

function initialState(review: BlindReview): FormState {
  const mine = review.my_annotation;
  const criteria: FormState["criteria"] = {};
  for (const c of review.rubric) criteria[c.key] = { winner: mine?.criteria?.[c.key]?.winner ?? "", rationale: mine?.criteria?.[c.key]?.rationale ?? "" };
  return { outcome: mine?.outcome ?? null, preference: mine?.preference ?? null, criteria, rationale: mine?.rationale ?? "" };
}

/** Client-side mirror of the API's validate_annotation(); the server remains the authority. */
export function validateAnnotation(state: FormState, review: Pick<BlindReview, "rubric">, minChars: number): Record<string, string> {
  const errors: Record<string, string> = {};
  if (!state.outcome) errors.outcome = "Choose a preference, or one of Tie / Insufficient evidence / Invalid comparison.";
  if (state.outcome === "preference" && state.preference === null) errors.outcome = "Choose a point on the preference scale.";
  if (state.rationale.trim().length < minChars) errors.rationale = `Write an overall rationale of at least ${minChars} characters that cites evidence from the responses (${state.rationale.trim().length}/${minChars}).`;
  if (state.outcome === "preference") {
    for (const c of review.rubric) {
      if (!c.requires_rationale) continue;
      const r = state.criteria[c.key];
      if (!r?.winner) errors[`criteria.${c.key}`] = `Rate “${c.label}”.`;
      else if (r.winner !== "na" && r.rationale.trim().length < minChars) errors[`criteria.${c.key}`] = `“${c.label}” needs an evidence-based rationale of at least ${minChars} characters (${r.rationale.trim().length}/${minChars}).`;
    }
  }
  return errors;
}

/** Seconds of visible time since the component mounted (pauses while the tab is hidden). */
function useActiveTimer(): { seconds: number; read: () => number } {
  const acc = React.useRef(0);
  const since = React.useRef<number | null>(null);
  const [seconds, setSeconds] = React.useState(0);
  const read = React.useCallback(() => acc.current + (since.current !== null ? (Date.now() - since.current) / 1000 : 0), []);
  React.useEffect(() => {
    acc.current = 0;
    since.current = document.hidden ? null : Date.now();
    const onVis = () => {
      if (document.hidden && since.current !== null) {
        acc.current += (Date.now() - since.current) / 1000;
        since.current = null;
      } else if (!document.hidden && since.current === null) {
        since.current = Date.now();
      }
    };
    document.addEventListener("visibilitychange", onVis);
    const t = window.setInterval(() => setSeconds(Math.floor(read())), 1000);
    return () => {
      document.removeEventListener("visibilitychange", onVis);
      window.clearInterval(t);
    };
  }, [read]);
  return { seconds, read };
}

function ReviewForm({ review, meta, saving, submit, serverError }: { review: BlindReview; meta: ReviewMeta; saving: boolean; submit: (body: AnnotationIn, next: boolean) => void; serverError: ApiError | null }) {
  const [state, setState] = React.useState<FormState>(() => initialState(review));
  const [showErrors, setShowErrors] = React.useState(false);
  const [showSignals, setShowSignals] = React.useState(false);
  const [showKeys, setShowKeys] = React.useState(false);
  const timer = useActiveTimer(); // ReviewForm is keyed by item, so the timer restarts per item
  const min = meta.min_rationale_chars;
  const errors = validateAnnotation(state, review, min);
  const valid = Object.keys(errors).length === 0;

  const setPreference = (p: number) => setState((s) => ({ ...s, outcome: "preference", preference: p }));
  const setSpecial = (o: ReviewOutcome) => setState((s) => ({ ...s, outcome: o, preference: null }));

  const doSubmit = React.useCallback(
    (next: boolean) => {
      setShowErrors(true);
      if (!valid || !state.outcome) {
        notify.warning("The annotation is incomplete", Object.values(errors)[0]);
        return;
      }
      const criteria: AnnotationIn["criteria"] = {};
      for (const [k, v] of Object.entries(state.criteria)) if (v.winner) criteria[k] = { winner: v.winner, rationale: v.rationale.trim() };
      submit({ outcome: state.outcome, preference: state.outcome === "preference" ? state.preference : null, criteria, rationale: state.rationale.trim(), time_spent_s: Math.round(timer.read() * 10) / 10 }, next);
    },
    [valid, state, errors, submit, timer],
  );

  // keyboard shortcuts: 1–8 scale, T / I / X special outcomes, Ctrl/⌘+Enter save and next, ? help
  const submitRef = React.useRef(doSubmit);
  React.useEffect(() => {
    submitRef.current = doSubmit;
  }, [doSubmit]);
  React.useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
        e.preventDefault();
        submitRef.current(true);
        return;
      }
      const target = e.target as HTMLElement | null;
      if (target && (["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName) || target.isContentEditable)) return;
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      if (/^[1-8]$/.test(e.key)) {
        e.preventDefault();
        setPreference(Number(e.key));
      } else if (e.key.toLowerCase() === "t") setSpecial("tie");
      else if (e.key.toLowerCase() === "i") setSpecial("insufficient_evidence");
      else if (e.key.toLowerCase() === "x") setSpecial("invalid_comparison");
      else if (e.key === "?") setShowKeys((v) => !v);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const err = (k: string) => (showErrors ? errors[k] : undefined);
  const serverLines = serverError?.detailLines ?? [];

  return (
    <div className="space-y-5">
      <Card>
        <CardHeader>
          <CardTitle>Task given to both responses</CardTitle>
          <div className="flex items-center gap-3 text-xs text-muted-foreground">
            <span className="inline-flex items-center gap-1 font-mono tabular" title="Active time on this item (paused while the tab is hidden). Stored with your annotation." data-testid="review-timer">
              <Timer className="size-3.5" aria-hidden /> {formatSeconds(timer.seconds)}
            </span>
            <Button variant="ghost" size="sm" aria-expanded={showKeys} onClick={() => setShowKeys((v) => !v)}>
              <Keyboard /> Shortcuts
            </Button>
          </div>
        </CardHeader>
        <CardContent className="space-y-3">
          {showKeys ? (
            <div className="rounded-md border border-border bg-surface-2/50 px-3 py-2 text-xs" data-testid="shortcut-help">
              <ul className="grid gap-x-6 gap-y-1 sm:grid-cols-2">
                <li><kbd className="rounded border border-border bg-surface px-1 font-mono">1</kbd>–<kbd className="rounded border border-border bg-surface px-1 font-mono">8</kbd> choose a point on the preference scale</li>
                <li><kbd className="rounded border border-border bg-surface px-1 font-mono">T</kbd> tie · <kbd className="rounded border border-border bg-surface px-1 font-mono">I</kbd> insufficient evidence · <kbd className="rounded border border-border bg-surface px-1 font-mono">X</kbd> invalid comparison</li>
                <li><kbd className="rounded border border-border bg-surface px-1 font-mono">Ctrl</kbd>/<kbd className="rounded border border-border bg-surface px-1 font-mono">⌘</kbd> + <kbd className="rounded border border-border bg-surface px-1 font-mono">Enter</kbd> save and go to the next item</li>
                <li><kbd className="rounded border border-border bg-surface px-1 font-mono">?</kbd> show or hide this list (shortcuts are off while typing in a text field)</li>
              </ul>
            </div>
          ) : null}
          <TextBlock mono={false} className="text-sm">{review.task_prompt.trim()}</TextBlock>
          {review.reference ? (
            <details className="rounded-md border border-border px-3 py-2">
              <summary className="cursor-pointer text-xs font-medium">Reference answer (optional aid — judge the responses, not their similarity to it)</summary>
              <TextBlock mono={false} className="mt-2">{review.reference}</TextBlock>
            </details>
          ) : (
            <p className="text-xs text-muted-foreground">No reference answer is available for this item.</p>
          )}
        </CardContent>
      </Card>

      <div>
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
          <p className="text-xs text-muted-foreground">Responses are anonymised and shown in a randomised order that is stable for you. Model identities are hidden until adjudication.</p>
          {review.kind === "response" ? (
            <Button variant="ghost" size="sm" aria-pressed={showSignals} onClick={() => setShowSignals((v) => !v)} title="Automated metric values can anchor your judgement; form your own opinion first.">
              {showSignals ? <EyeOff /> : <Eye />} {showSignals ? "Hide" : "Show"} automated signals
            </Button>
          ) : null}
        </div>
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          <ResponsePanel title="Response 1" response={review.response_1} kind={review.kind} showSignals={showSignals} />
          <ResponsePanel title="Response 2" response={review.response_2} kind={review.kind} showSignals={showSignals} />
        </div>
      </div>

      <Card>
        <CardHeader>
          <CardTitle>Your judgement</CardTitle>
          {review.my_annotation ? (
            <Badge variant="info" data-testid="revision-badge">
              Revising your annotation (revision {review.my_annotation.revision} → {review.my_annotation.revision + 1})
            </Badge>
          ) : null}
        </CardHeader>
        <CardContent className="space-y-6">
          {/* ---------------- preference scale */}
          <fieldset aria-describedby={err("outcome") ? "outcome-error" : undefined}>
            <legend className="mb-2 text-sm font-medium">
              Overall preference <span className="text-danger" aria-hidden>*</span>
            </legend>
            <div role="radiogroup" aria-label="Preference scale from strongly prefer Response 1 to strongly prefer Response 2" className="grid grid-cols-4 gap-1.5 md:grid-cols-8" data-testid="preference-scale">
              {Array.from({ length: 8 }, (_, i) => i + 1).map((p) => {
                const selected = state.outcome === "preference" && state.preference === p;
                const label = meta.blind_scale_labels[String(p)] ?? `Scale point ${p}`;
                return (
                  <button
                    key={p}
                    type="button"
                    role="radio"
                    aria-checked={selected}
                    aria-label={`${p}: ${label}`}
                    data-testid={`pref-${p}`}
                    onClick={() => setPreference(p)}
                    className={cn(
                      "flex min-h-16 flex-col items-center justify-start gap-1 rounded-md border px-1.5 py-2 text-center transition-colors",
                      selected ? "border-accent bg-accent-soft text-accent-text ring-1 ring-accent" : "border-border bg-surface hover:bg-surface-2",
                    )}
                  >
                    <span className="font-mono text-sm font-semibold">{p}</span>
                    <span className="text-2xs leading-tight">{label}</span>
                  </button>
                );
              })}
            </div>
            <div className="mt-1 flex justify-between text-2xs text-subtle-foreground" aria-hidden>
              <span>← Response 1 is better</span>
              <span>Response 2 is better →</span>
            </div>
            <div className="mt-3 flex flex-wrap items-center gap-2">
              <span className="text-xs text-muted-foreground">or, instead of a preference:</span>
              {SPECIAL.map((sp) => {
                const selected = state.outcome === sp.outcome;
                return (
                  <button
                    key={sp.outcome}
                    type="button"
                    role="radio"
                    aria-checked={selected}
                    title={`${sp.hint} (shortcut: ${sp.key})`}
                    data-testid={`outcome-${sp.outcome}`}
                    onClick={() => setSpecial(sp.outcome)}
                    className={cn("inline-flex h-8 items-center gap-1.5 rounded-md border px-2.5 text-sm transition-colors", selected ? "border-accent bg-accent-soft text-accent-text ring-1 ring-accent" : "border-border bg-surface hover:bg-surface-2")}
                  >
                    {sp.label}
                    <kbd className="rounded border border-border px-1 font-mono text-2xs text-muted-foreground">{sp.key}</kbd>
                  </button>
                );
              })}
            </div>
            {err("outcome") ? (
              <p id="outcome-error" role="alert" className="mt-2 text-xs text-danger">
                {err("outcome")}
              </p>
            ) : null}
          </fieldset>

          {/* ---------------- rubric */}
          <fieldset>
            <legend className="mb-1 text-sm font-medium">Rubric</legend>
            <p className="mb-3 text-xs text-muted-foreground">
              For each criterion say which response is better. Criteria marked <span className="text-danger">*</span> must be rated when you state a preference, with a rationale of at least {min} characters that points to concrete evidence (unless you choose N/A).
            </p>
            <ul className="space-y-3">
              {review.rubric.map((c) => {
                const r = state.criteria[c.key] ?? { winner: "", rationale: "" };
                const e = err(`criteria.${c.key}`);
                const rid = `crit-${c.key}`;
                return (
                  <li key={c.key} className={cn("rounded-md border p-3", e ? "border-danger/60" : "border-border")} data-testid={`criterion-${c.key}`}>
                    <div className="flex flex-wrap items-start justify-between gap-x-4 gap-y-2">
                      <div className="min-w-0">
                        <p className="text-sm font-medium" id={`${rid}-label`}>
                          {c.label}
                          {c.requires_rationale ? <span className="text-danger" title="Required when you state a preference"> *</span> : null}
                        </p>
                        {c.description ? <p className="text-xs text-muted-foreground">{c.description}</p> : null}
                      </div>
                      <div role="radiogroup" aria-labelledby={`${rid}-label`} className="inline-flex rounded-md border border-border bg-surface p-0.5">
                        {WINNERS.map((w) => {
                          const selected = r.winner === w.value;
                          return (
                            <button
                              key={w.value}
                              type="button"
                              role="radio"
                              aria-checked={selected}
                              data-testid={`criterion-${c.key}-${w.value}`}
                              onClick={() => setState((s) => ({ ...s, criteria: { ...s.criteria, [c.key]: { ...r, winner: selected ? "" : w.value } } }))}
                              className={cn("rounded px-2 py-1 text-xs font-medium transition-colors", selected ? "bg-accent-soft text-accent-text" : "text-muted-foreground hover:text-foreground")}
                            >
                              {w.label}
                            </button>
                          );
                        })}
                      </div>
                    </div>
                    <div className="mt-2">
                      <Label htmlFor={`${rid}-rationale`} className="sr-only">
                        Rationale for {c.label}
                      </Label>
                      <Textarea
                        id={`${rid}-rationale`}
                        rows={2}
                        value={r.rationale}
                        aria-invalid={e ? true : undefined}
                        aria-describedby={e ? `${rid}-error` : undefined}
                        placeholder={c.requires_rationale ? `Evidence-based rationale (at least ${min} characters when you state a preference)` : "Rationale (optional)"}
                        onChange={(ev) => setState((s) => ({ ...s, criteria: { ...s.criteria, [c.key]: { ...r, rationale: ev.target.value } } }))}
                      />
                      {e ? (
                        <p id={`${rid}-error`} role="alert" className="mt-1 text-xs text-danger">
                          {e}
                        </p>
                      ) : null}
                    </div>
                  </li>
                );
              })}
            </ul>
          </fieldset>

          {/* ---------------- overall rationale */}
          <div>
            <Label htmlFor="overall-rationale" className="text-sm">
              Overall rationale <span className="text-danger" aria-hidden>*</span>
            </Label>
            <p id="overall-hint" className="mt-0.5 mb-1.5 text-xs text-muted-foreground">
              Explain your decision by citing what the responses actually say or do. At least {min} characters.
            </p>
            <Textarea id="overall-rationale" rows={3} value={state.rationale} aria-invalid={err("rationale") ? true : undefined} aria-describedby={`overall-hint${err("rationale") ? " overall-error" : ""}`} onChange={(e) => setState((s) => ({ ...s, rationale: e.target.value }))} />
            <div className="mt-1 flex justify-between gap-3 text-xs">
              {err("rationale") ? (
                <p id="overall-error" role="alert" className="text-danger">
                  {err("rationale")}
                </p>
              ) : (
                <span />
              )}
              <span className={cn("font-mono tabular", state.rationale.trim().length < min ? "text-muted-foreground" : "text-success")}>
                {state.rationale.trim().length}/{min}
              </span>
            </div>
          </div>

          {serverError ? (
            <Alert tone="danger" title={`The server rejected the annotation: ${errorMessage(serverError)}`}>
              {serverLines.length ? (
                <ul className="list-disc pl-4" data-testid="server-validation">
                  {serverLines.map((l, i) => (
                    <li key={i}>{l}</li>
                  ))}
                </ul>
              ) : null}
            </Alert>
          ) : null}

          <div className="flex flex-wrap items-center gap-2 border-t border-border pt-4">
            <Button disabled={saving} onClick={() => doSubmit(true)} data-testid="save-next">
              {saving ? <Loader className="animate-spin" /> : <SkipForward />} Save and next
              <kbd className="ml-1 rounded border border-white/30 px-1 font-mono text-2xs opacity-80">Ctrl ↵</kbd>
            </Button>
            <Button variant="secondary" disabled={saving} onClick={() => doSubmit(false)} data-testid="save-stay">
              <Save /> Save
            </Button>
            {showErrors && !valid ? <span className="text-xs text-danger">{Object.keys(errors).length} problem{Object.keys(errors).length === 1 ? "" : "s"} to fix above.</span> : null}
          </div>
        </CardContent>
      </Card>
    </div>
  );
}

export function ReviewWorkspacePage({ batch }: { batch: string }) {
  const router = useRouter();
  const params = useSearchParams();
  const qc = useQueryClient();
  const { projectId } = useCurrentProject();
  const me = useMe();
  const meta = useReviewMeta();
  const batches = useReviewBatches(projectId);
  const explicit = params.get("review") ?? "";
  const base = `/reviews/${encodeURIComponent(batch)}`;

  // No explicit item → ask the API for the next item this reviewer has not annotated.
  const next = useApiQuery<{ review_id: string | null }>(["reviews", "next", projectId, batch, me.data?.email ?? ""], "/reviews/next", { project_id: projectId, batch }, { enabled: !!projectId && !explicit, staleTime: 0, gcTime: 0 });
  const reviewId = explicit || next.data?.review_id || "";
  const review = useBlindReview(reviewId);
  const [justSaved, setJustSaved] = React.useState<{ id: string; revision: number; status: string } | null>(null);

  const save = useApiMutation(({ body }: { body: AnnotationIn; next: boolean }) => api<{ id: string; revision: number; review_status: string }>(`/reviews/${reviewId}/annotations`, { method: "POST", body }), {
    toastError: false,
    onSuccess: async (res, vars) => {
      notify.success(res.revision > 1 ? `Annotation revised (revision ${res.revision})` : "Annotation saved");
      await qc.invalidateQueries({ queryKey: ["reviews"] });
      await qc.invalidateQueries({ queryKey: ["overview"] });
      if (vars.next) {
        setJustSaved(null);
        if (explicit) router.replace(`${base}/workspace`);
        else void next.refetch();
      } else {
        setJustSaved({ id: res.id, revision: res.revision, status: res.review_status });
        if (!explicit) router.replace(`${base}/workspace?review=${reviewId}`);
      }
    },
  });

  const info = batches.data?.find((b) => b.batch === batch);
  const header = (
    <PageHeader
      title="Blind review"
      breadcrumbs={[{ label: "Human Review", href: "/reviews" }, { label: batch, href: base }, { label: "Workspace" }]}
      badges={
        <>
          {review.data?.data_origin === "synthetic" ? <SyntheticBadge what="review data" /> : null}
          {review.data ? <StatusBadge status={review.data.status} /> : null}
        </>
      }
      description={
        <span className="flex flex-wrap items-center gap-x-3 gap-y-1">
          <span>
            Reviewing as <strong className="font-medium text-foreground" data-testid="reviewing-as">{me.data?.display_name ?? "…"}</strong>
          </span>
          {info ? (
            <span data-testid="my-progress">
              You annotated <span className="font-mono tabular">{info.annotated_by_me ?? 0}</span> of <span className="font-mono tabular">{info.total}</span> items in this batch
            </span>
          ) : null}
        </span>
      }
      actions={
        <Button asChild variant="secondary">
          <Link href={base}>
            <ArrowLeft /> Batch dashboard
          </Link>
        </Button>
      }
    />
  );

  let body: React.ReactNode;
  if (meta.isError && !meta.data) body = <ErrorState error={meta.error} onRetry={() => void meta.refetch()} />;
  else if (!explicit && next.isError) body = <ErrorState error={next.error} onRetry={() => void next.refetch()} title={next.error?.status === 403 ? "You cannot review with this account" : undefined} />;
  else if (!explicit && next.data && next.data.review_id === null) {
    body = (
      <Card>
        <EmptyState
          icon={CircleCheck}
          title="Nothing left for you in this batch"
          description="You have annotated every open item of this batch (items that already reached consensus or were adjudicated are not offered). You can revise your own annotations from the batch dashboard."
          action={
            <Button asChild>
              <Link href={base}>Open batch dashboard</Link>
            </Button>
          }
        />
      </Card>
    );
  } else if (review.isError) body = <ErrorState error={review.error} onRetry={() => void review.refetch()} />;
  else if (!review.data || !meta.data) body = <LoadingState variant="detail" />;
  else {
    body = (
      <>
        {justSaved ? (
          <Alert tone="success" title={`Saved as revision ${justSaved.revision}`} className="mb-4" action={<Button size="sm" variant="secondary" onClick={() => { setJustSaved(null); router.replace(`${base}/workspace`); }}>Next item</Button>}>
            Item status is now “{justSaved.status.replace(/_/g, " ")}”. Other reviewers&apos; judgements stay hidden from you.
          </Alert>
        ) : null}
        <ReviewForm key={`${review.data.id}:${review.data.my_annotation?.revision ?? 0}`} review={review.data} meta={meta.data} saving={save.isPending} serverError={save.error} submit={(b, n) => save.mutate({ body: b, next: n })} />
      </>
    );
  }

  return (
    <div data-testid="review-workspace" data-review-id={reviewId || undefined}>
      {header}
      {body}
    </div>
  );
}
