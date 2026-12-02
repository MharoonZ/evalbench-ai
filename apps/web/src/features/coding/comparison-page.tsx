"use client";

import { useQueries } from "@tanstack/react-query";
import { Trophy, Users } from "lucide-react";
import Link from "next/link";
import * as React from "react";

import { seriesColor } from "@/components/charts";
import { CodeDiffViewer } from "@/components/shared/code-diff-viewer";
import { MetricValue } from "@/components/shared/metric-value";
import { PageHeader } from "@/components/shared/page-header";
import { MockBadge, SyntheticBadge } from "@/components/shared/provenance";
import { ErrorState, LoadingState } from "@/components/shared/states";
import { StatusBadge } from "@/components/shared/status-badge";
import { Alert } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Dialog, DialogBody, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Field } from "@/components/ui/form";
import { Input } from "@/components/ui/input";
import { Tooltip } from "@/components/ui/tooltip";
import { api, type ApiError } from "@/lib/api/client";
import { useHydrated } from "@/lib/api/config";
import { isActiveStatus, useApiMutation } from "@/lib/api/hooks";
import { SCORE_LABEL, useCodingComparison, type CodingAttemptDetail, type CodingComparison } from "@/lib/api/labs/coding";
import { formatBytes, formatScore, formatSeconds } from "@/lib/format";

import { JobBanner, MiniTable, MutationError, NaReason, Section } from "../labs/common";
import { AttemptOutcome, SourceBadge, TestOutcome } from "./shared";

function useFinalAttempts(c: CodingComparison | undefined): Record<string, CodingAttemptDetail | undefined> {
  const hydrated = useHydrated();
  const ids = (c?.candidates ?? []).map((x) => ({ label: x.label, id: x.final_attempt_id, done: !isActiveStatus(x.status) }));
  const results = useQueries({
    queries: ids.map((x) => ({ queryKey: ["coding", "attempt", x.id, "final", x.done], queryFn: () => api<CodingAttemptDetail>(`/coding/attempts/${x.id}`), enabled: hydrated && !!x.id, staleTime: x.done ? 60_000 : 0 })),
  });
  return Object.fromEntries(ids.map((x, i) => [x.label, results[i]?.data as CodingAttemptDetail | undefined]));
}

function ReviewDialog({ comparison, onClose }: { comparison: CodingComparison; onClose: () => void }) {
  const [batch, setBatch] = React.useState("");
  const [required, setRequired] = React.useState("2");
  const send = useApiMutation(() => api<{ id: string; batch: string }>("/reviews/from-coding", { method: "POST", body: { comparison_id: comparison.comparison_id, batch: batch.trim() || null, required_reviews: Number(required) } }), { invalidate: [["reviews"], ["overview"]], toastError: false, successMessage: "Blind review created" });
  const invalid = !/^\d+$/.test(required) || Number(required) < 1 || Number(required) > 10;
  return (
    <Dialog open onOpenChange={(o) => (!o ? onClose() : undefined)}>
      <DialogContent>
        <DialogHeader>
          <DialogTitle>Send to human review</DialogTitle>
          <DialogDescription>Creates one blind pairwise review item: reviewers see both diffs and test results without the candidate labels.</DialogDescription>
        </DialogHeader>
        <DialogBody className="space-y-4">
          {send.data ? (
            <Alert tone="success" title="Review item created">
              Batch <span className="font-mono">{send.data.batch}</span>.{" "}
              <Link href={`/reviews/${encodeURIComponent(send.data.batch)}`} className="font-medium underline" data-testid="review-batch-link">
                Open the review batch
              </Link>
            </Alert>
          ) : (
            <>
              <p className="text-sm text-muted-foreground">
                Candidates compared: <span className="font-mono text-foreground">{comparison.candidates.slice(0, 2).map((x) => x.label).join(" vs ")}</span>
                {comparison.candidates.length > 2 ? " (the API pairs the first two candidates of the evaluation)." : "."}
              </p>
              <Field label="Batch name" hint={`Empty = coding-${comparison.comparison_id.slice(0, 8)}`}>
                <Input value={batch} onChange={(e) => setBatch(e.target.value)} className="font-mono" autoComplete="off" />
              </Field>
              <Field label="Required reviews" error={invalid ? "Must be a whole number between 1 and 10" : null}>
                <Input inputMode="numeric" value={required} onChange={(e) => setRequired(e.target.value)} className="max-w-32 font-mono" />
              </Field>
              <MutationError error={send.error} />
            </>
          )}
        </DialogBody>
        <DialogFooter>
          <Button variant="secondary" onClick={onClose}>
            {send.data ? "Close" : "Cancel"}
          </Button>
          {send.data ? null : (
            <Button disabled={invalid || send.isPending} onClick={() => send.mutate()}>
              <Users /> {send.isPending ? "Creating…" : "Create review item"}
            </Button>
          )}
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}

function TestMatrix({ title, description, rows, labels }: { title: string; description: string; rows: CodingComparison["tests"][string]; labels: string[] }) {
  const differing = rows.filter((r) => new Set(labels.map((l) => r.outcomes[l] ?? "not run")).size > 1).length;
  return (
    <Section title={title} description={`${description} ${rows.length} tests · candidates disagree on ${differing}.`} testId={`tests-${title.toLowerCase().split(" ")[0]}`}>
      <MiniTable
        caption={title}
        maxHeight
        empty="No test results were recorded for this suite."
        head={["Test", ...labels]}
        rows={rows.map((r) => [<span key="n" className="font-mono break-all">{r.test_name}</span>, ...labels.map((l) => <TestOutcome key={l} outcome={r.outcomes[l]} />)])}
      />
    </Section>
  );
}

export function CodingComparisonPage({ id }: { id: string }) {
  const q = useCodingComparison(id);
  const finals = useFinalAttempts(q.data);
  const [reviewing, setReviewing] = React.useState(false);
  const cancel = useApiMutation((attemptId: string) => api<unknown>(`/coding/attempts/${attemptId}/cancel`, { method: "POST" }), { invalidate: [["coding"]], successMessage: "Cancellation requested" });
  const crumbs = [{ label: "Coding Agents", href: "/coding?tab=evaluations" }, { label: q.data ? `${q.data.task.name} comparison` : "Comparison" }];
  if (q.error && !q.data) {
    return (
      <>
        <PageHeader title="Coding comparison" breadcrumbs={crumbs} />
        <ErrorState error={q.error as ApiError} onRetry={() => void q.refetch()} />
      </>
    );
  }
  if (!q.data) return <LoadingState variant="detail" />;
  const c = q.data;
  const labels = c.candidates.map((x) => x.label);
  const active = c.candidates.some((x) => isActiveStatus(x.status));
  const multiTurn = c.task.turns > 1;
  const reviewBlock = active ? "The attempts have not finished yet." : c.candidates.length < 2 ? "A blind comparison needs two candidates." : multiTurn ? "Not offered for multi-turn evaluations: POST /reviews/from-coding pairs the first two attempts of a comparison, which here are two turns of the same candidate." : null;
  const dims = Object.keys(c.score_table);
  const ties = c.ranking.filter((r) => r.rank === 1).length > 1;
  return (
    <div className="space-y-5" data-testid="coding-comparison">
      <PageHeader
        className="mb-0"
        title={`${c.task.name} · candidate comparison`}
        breadcrumbs={crumbs}
        badges={
          <>
            {c.task.is_synthetic ? <SyntheticBadge what="dataset" /> : null}
            {c.contains_mock ? <MockBadge what="run" /> : null}
            {c.contains_imported ? <SourceBadge source="imported" /> : null}
          </>
        }
        description={
          <>
            Task <Link href={`/coding/tasks/${c.task.id}`} className="font-mono text-foreground hover:underline">{c.task.name}</Link> · {c.candidates.length} candidate(s) · {c.task.turns} turn(s). {c.note}
          </>
        }
        actions={
          <Tooltip content={reviewBlock}>
            <span tabIndex={reviewBlock ? 0 : undefined}>
              <Button variant="secondary" disabled={!!reviewBlock} onClick={() => setReviewing(true)} aria-label={reviewBlock ? `Send to human review (${reviewBlock})` : "Send to human review"}>
                <Users /> Send to human review
              </Button>
            </span>
          </Tooltip>
        }
      />
      <JobBanner status={c.status} done={c.candidates.filter((x) => !isActiveStatus(x.status)).length} total={c.candidates.length} noun="evaluation" />
      {c.contains_imported ? <Alert tone="warning" title="Contains imported results">At least one candidate was not executed by this server. Imported results are stored as submitted and are not verified.</Alert> : null}

      <Section title="Ranking" testId="ranking" description={`By overall score on the final turn. Scores within ${c.tie_tolerance} of each other are reported as a tie (resource usage varies slightly between runs).`}>
        <div className="flex flex-wrap items-center gap-3">
          {c.winner ? (
            <Badge variant="success" className="h-6 px-2 text-xs" data-testid="winner">
              <Trophy aria-hidden /> Winner: {c.winner}
            </Badge>
          ) : (
            <Badge variant="neutral" className="h-6 px-2 text-xs" data-testid="winner">
              {c.ranking.length ? (ties ? "Tie within the tolerance — no winner" : "No winner") : "No candidate could be ranked"}
            </Badge>
          )}
          <ol className="flex flex-wrap gap-2">
            {c.ranking.map((r) => (
              <li key={r.label} className="rounded-md border border-border px-2.5 py-1 text-xs">
                <span className="font-mono text-subtle-foreground">#{r.rank}</span> <span className="font-mono font-medium">{r.label}</span> <span className="font-mono tabular">{formatScore(r.overall)}</span>
              </li>
            ))}
          </ol>
        </div>
        {c.unranked.length ? (
          <p className="text-xs text-muted-foreground">
            Not ranked (no overall score): {c.unranked.map((u) => (typeof u === "string" ? u : `${u.label}${u.reason ? ` — ${u.reason}` : ""}`)).join("; ")}
          </p>
        ) : null}
      </Section>

      <div className="grid gap-4" style={{ gridTemplateColumns: `repeat(${Math.min(labels.length, 3)}, minmax(0, 1fr))` }} data-testid="candidates">
        {c.candidates.map((x, i) => {
          const f = finals[x.label];
          const last = x.turns[x.turns.length - 1];
          return (
            <Section
              key={x.label}
              title={x.label}
              badges={
                <>
                  <span aria-hidden className="size-2.5 rounded-[2px]" style={{ background: seriesColor(i) }} />
                  {x.is_mock ? <MockBadge /> : null}
                  <SourceBadge source={x.result_source} />
                </>
              }
              description={`${x.mode} mode${x.model_name ? ` · model ${x.model_name}` : ""}`}
              actions={
                isActiveStatus(x.status) && last ? (
                  <Button size="sm" variant="destructive-outline" disabled={cancel.isPending || last.cancel_requested} onClick={() => cancel.mutate(last.id)}>
                    Cancel
                  </Button>
                ) : null
              }
            >
              <div className="flex flex-wrap items-center gap-2">
                <StatusBadge status={x.status} />
                <AttemptOutcome outcome={last?.outcome} passed={last?.passed} />
              </div>
              {last?.error ? <p className="line-clamp-4 font-mono text-xs break-words text-danger">{last.error}</p> : null}
              <ul className="space-y-1 text-xs">
                {x.turns.map((t) => (
                  <li key={t.id} className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-border px-2 py-1">
                    <Link href={`/coding/attempts/${t.id}`} className="font-medium text-accent-text hover:underline">
                      Turn {t.turn} · attempt detail{x.mode === "agent" ? " and trace" : ""}
                    </Link>
                    <span className="flex items-center gap-2">
                      <AttemptOutcome outcome={t.outcome} passed={t.passed} />
                      <MetricValue value={t.scores?.overall} reason={isActiveStatus(t.status) ? "Still running." : `No score: outcome “${t.outcome ?? t.status}”.`} />
                    </span>
                  </li>
                ))}
              </ul>
              <dl className="grid grid-cols-2 gap-x-4 gap-y-2 text-xs">
                <div>
                  <dt className="text-subtle-foreground">Wall / CPU time</dt>
                  <dd className="font-mono">{f?.resource_usage ? `${formatSeconds(f.resource_usage.wall_time_s)} / ${formatSeconds(f.resource_usage.cpu_time_s)}` : "n/a"}</dd>
                </div>
                <div>
                  <dt className="text-subtle-foreground">Peak memory</dt>
                  <dd className="font-mono">{f?.resource_usage ? `${formatBytes(f.resource_usage.peak_memory_bytes)} of ${formatBytes(f.resource_usage.memory_limit_bytes)}${f.resource_usage.oom_killed ? " · OOM-killed" : ""}` : "n/a"}</dd>
                </div>
                <div>
                  <dt className="text-subtle-foreground">Sandbox</dt>
                  <dd className="font-mono break-all">{f?.sandbox_info ? `${f.sandbox_info.runner ?? "n/a"} · network ${f.sandbox_info.network ?? "n/a"} · user ${f.sandbox_info.user ?? "n/a"}${f.sandbox_info.is_fake ? " · FAKE RUNNER" : ""}` : x.result_source !== "sandbox" ? "not executed here (imported)" : "n/a"}</dd>
                </div>
                <div>
                  <dt className="text-subtle-foreground">Static analysis</dt>
                  <dd>{f?.static_analysis ? f.static_analysis.available ? <span className="font-mono">{f.static_analysis.new_findings.length} new finding(s) · {f.static_analysis.count ?? "n/a"} total ({f.static_analysis.tool})</span> : <NaReason reason={f.static_analysis.reason} /> : "n/a"}</dd>
                </div>
                <div className="col-span-2">
                  <dt className="text-subtle-foreground">Regressions (public tests that passed before the change and fail after)</dt>
                  <dd>{f ? f.regressed_tests?.length ? <ul className="font-mono text-danger">{f.regressed_tests.map((t) => <li key={t} className="break-all">{t}</li>)}</ul> : "none" : "n/a"}</dd>
                </div>
              </dl>
            </Section>
          );
        })}
      </div>

      <Section title="Score table" testId="score-table" description="Every score dimension per candidate (0 – 1, final turn). A missing score shows the reason instead of a number.">
        <MiniTable
          caption="Score table"
          head={["Dimension", ...labels]}
          align={["left", ...labels.map(() => "right" as const)]}
          rows={dims.map((d) => [
            <span key="d" className={d === "overall" ? "font-semibold" : "font-medium"}>{SCORE_LABEL[d] ?? d.replace(/_/g, " ")}</span>,
            ...labels.map((l) => {
              const v = c.score_table[d]?.[l];
              const sd = finals[l]?.score_details?.[d];
              const reason = sd && typeof sd === "object" ? sd.reason : null;
              return v === null || v === undefined ? <NaReason key={l} reason={reason ?? (finals[l] ? `outcome “${finals[l]?.outcome ?? "unknown"}”` : "not scored")} /> : <span key={l} className={d === "overall" ? "font-mono font-semibold tabular" : "font-mono tabular"}>{formatScore(v)}</span>;
            }),
          ])}
        />
      </Section>

      <div className="grid gap-4 xl:grid-cols-2">
        <TestMatrix title="Public tests" description="Visible to the candidate; used to detect regressions." rows={c.tests.public ?? []} labels={labels} />
        <TestMatrix title="Held-out tests" description="Hidden from the candidate; they define functional correctness." rows={c.tests.heldout ?? []} labels={labels} />
      </div>

      <Section title="Static analysis findings introduced by each candidate" description="New findings relative to the untouched snapshot.">
        <MiniTable
          caption="New static analysis findings"
          empty="No candidate introduced new findings (or static analysis was unavailable — see the candidate cards)."
          head={["Candidate", "File", "Line", "Rule", "Message"]}
          rows={labels.flatMap((l) => (finals[l]?.static_analysis?.new_findings ?? []).map((f) => [<span key="c" className="font-mono">{l}</span>, <span key="p" className="font-mono">{f.path}</span>, <span key="l" className="font-mono">{f.line ?? "–"}</span>, <span key="r" className="font-mono">{f.code}</span>, f.message]))}
        />
      </Section>

      <section aria-labelledby="diffs-h" className="space-y-2" data-testid="diffs">
        <h2 id="diffs-h" className="text-sm font-semibold">
          Changes per candidate <span className="font-normal text-muted-foreground">— final diff against the snapshot</span>
        </h2>
        <div className={labels.length === 2 ? "grid gap-4 xl:grid-cols-2" : "space-y-4"}>
          {labels.map((l) => {
            const d = c.diffs[l];
            return (
              <Section key={l} title={l} description={d?.diff_stats ? `${d.diff_stats.files_changed} file(s) · +${d.diff_stats.insertions} −${d.diff_stats.deletions}` : "no diff statistics"}>
                {d?.changed_files?.length ? (
                  <ul className="flex flex-wrap gap-1.5">
                    {d.changed_files.map((f) => (
                      <li key={f}>
                        <Badge variant="outline" className="font-mono">{f}</Badge>
                      </li>
                    ))}
                  </ul>
                ) : null}
                <CodeDiffViewer diff={d?.final_diff} emptyLabel="This candidate produced no diff." />
              </Section>
            );
          })}
        </div>
      </section>
      {reviewing ? <ReviewDialog comparison={c} onClose={() => setReviewing(false)} /> : null}
    </div>
  );
}
