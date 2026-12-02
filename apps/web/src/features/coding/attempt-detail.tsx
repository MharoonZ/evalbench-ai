"use client";

import Link from "next/link";
import * as React from "react";

import { CodeDiffViewer } from "@/components/shared/code-diff-viewer";
import { JsonViewer } from "@/components/shared/json-viewer";
import { KeyValue, Mono, StatTile, TextBlock } from "@/components/shared/misc";
import { PageHeader } from "@/components/shared/page-header";
import { EstimatedBadge, MockBadge } from "@/components/shared/provenance";
import { EmptyState, ErrorState, LoadingState } from "@/components/shared/states";
import { StatusBadge } from "@/components/shared/status-badge";
import { TraceViewer } from "@/components/shared/trace-viewer";
import { Alert } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { api } from "@/lib/api/client";
import { isActiveStatus, useApiMutation } from "@/lib/api/hooks";
import { SCORE_LABEL, useCodingAttempt, useCodingComparison, type CodingAttemptDetail, type SuiteResult } from "@/lib/api/labs/coding";
import { formatBytes, formatDateTime, formatMs, formatNumber, formatScore, formatSeconds } from "@/lib/format";

import { JobBanner, MiniTable, NaReason, Section } from "../labs/common";
import { AttemptOutcome, SourceBadge, TestOutcome } from "./shared";

type ScoreDetail = { value: number | null; reason: string | null; details?: Record<string, unknown> };

const SUITE_TITLE: Record<string, string> = { public: "Public tests (after the change)", heldout: "Held-out tests (after the change)", baseline_public: "Public tests on the untouched snapshot (baseline)", baseline_heldout: "Held-out tests on the untouched snapshot (baseline)" };

function Suite({ name, s }: { name: string; s: SuiteResult }) {
  const [all, setAll] = React.useState(false);
  const failing = s.tests.filter((t) => t.outcome !== "passed");
  const shown = all ? s.tests : failing;
  return (
    <Section
      title={SUITE_TITLE[name] ?? name}
      testId={`suite-${name}`}
      badges={<StatusBadge status={s.status === "passed" ? "PASSED" : s.status === "failed" ? "NOT_PASSED" : "ERROR"} label={s.status} />}
      description={`${s.passed} passed · ${s.failed} failed · ${s.errors} errors · ${s.skipped} skipped · ${formatSeconds(s.duration_s)} · exit code ${s.exit_code ?? "n/a"}${s.timed_out ? " · TIMED OUT" : ""}`}
      actions={
        <Button size="sm" variant="ghost" onClick={() => setAll((v) => !v)}>
          {all ? "Show only failing" : `Show all ${s.tests.length}`}
        </Button>
      }
    >
      {s.reason ? <Alert tone="warning" title="Suite note">{s.reason}</Alert> : null}
      {!s.trusted ? <Alert tone="danger" title="Untrusted result">The suite result could not be trusted (e.g. the test harness or protected files were tampered with).</Alert> : null}
      <MiniTable caption={SUITE_TITLE[name] ?? name} maxHeight empty={all ? "No tests were collected." : "No failing tests."} head={["Test", "Outcome", "Message"]} rows={shown.map((t) => [<span key="n" className="font-mono break-all">{t.test_name}</span>, <TestOutcome key="o" outcome={t.outcome} />, t.message ? <span key="m" className="font-mono break-words text-muted-foreground">{t.message}</span> : ""])} />
    </Section>
  );
}

function Turns({ a }: { a: CodingAttemptDetail }) {
  const cmp = useCodingComparison(a.comparison_id ?? "");
  const turns = cmp.data?.candidates.find((c) => c.label === a.label)?.turns ?? [];
  if (turns.length < 2) return null;
  return (
    <Section title="Turns of this candidate" testId="turns" description="A multi-turn task continues from the candidate's own result of the previous turn; each turn is evaluated separately.">
      <ol className="flex flex-wrap gap-2">
        {turns.map((t) => (
          <li key={t.id}>
            <Link href={`/coding/attempts/${t.id}`} aria-current={t.id === a.id ? "page" : undefined} className="flex items-center gap-2 rounded-md border border-border px-3 py-1.5 text-xs hover:bg-surface-2 aria-[current=page]:border-accent aria-[current=page]:bg-accent-soft/50">
              <span className="font-medium">Turn {t.turn}</span>
              <AttemptOutcome outcome={t.outcome} passed={t.passed} />
              <span className="font-mono tabular">{formatScore(t.scores?.overall)}</span>
            </Link>
          </li>
        ))}
      </ol>
    </Section>
  );
}

export function CodingAttemptPage({ id }: { id: string }) {
  const q = useCodingAttempt(id);
  const cancel = useApiMutation(() => api<unknown>(`/coding/attempts/${id}/cancel`, { method: "POST" }), { invalidate: [["coding"]], successMessage: "Cancellation requested" });
  const crumbs = [{ label: "Coding Agents", href: "/coding?tab=evaluations" }, ...(q.data?.comparison_id ? [{ label: "Comparison", href: `/coding/comparisons/${q.data.comparison_id}` }] : []), { label: q.data ? `${q.data.label} · turn ${q.data.turn}` : "Attempt" }];
  if (q.error && !q.data) {
    return (
      <>
        <PageHeader title="Coding attempt" breadcrumbs={crumbs} />
        <ErrorState error={q.error} onRetry={() => void q.refetch()} />
      </>
    );
  }
  if (!q.data) return <LoadingState variant="detail" />;
  const a = q.data;
  const active = isActiveStatus(a.status);
  const ru = a.resource_usage;
  const sb = a.sandbox_info;
  const sa = a.static_analysis;
  const toolCalls = a.trace.filter((e) => e.type === "tool_call");
  const detail = (k: string): ScoreDetail | null => {
    const v = a.score_details?.[k];
    return v && typeof v === "object" ? v : null;
  };
  const scoreRows = Object.keys(a.score_details ?? {}).map((k) => [k, detail(k)] as const).filter((r): r is readonly [string, ScoreDetail] => r[1] !== null);
  const formula = typeof a.score_details?.formula_version === "string" ? a.score_details.formula_version : "n/a";
  return (
    <div className="space-y-5">
      <PageHeader
        className="mb-0"
        title={`${a.label} · turn ${a.turn}`}
        breadcrumbs={crumbs}
        badges={
          <>
            <Badge variant="outline">{a.mode} mode</Badge>
            {a.is_mock ? <MockBadge /> : null}
            <SourceBadge source={a.result_source} />
          </>
        }
        description={
          <>
            Task <Link href={`/coding/tasks/${a.coding_task_id}`} className="font-mono text-foreground hover:underline">{a.task_name}</Link>
            {a.model_name ? <> · agent model <span className="font-mono text-foreground">{a.model_name}</span></> : null}
          </>
        }
        actions={
          a.comparison_id ? (
            <Button asChild variant="secondary">
              <Link href={`/coding/comparisons/${a.comparison_id}`}>Side-by-side comparison</Link>
            </Button>
          ) : null
        }
      />
      <JobBanner status={a.status} error={a.error} startedAt={a.started_at} finishedAt={a.finished_at} onCancel={() => cancel.mutate()} cancelling={cancel.isPending} cancelRequested={a.cancel_requested} noun="attempt">
        <AttemptOutcome outcome={a.outcome} passed={a.passed} />
      </JobBanner>
      {a.result_source !== "sandbox" ? <Alert tone="warning" title="Imported result — not verified">This attempt was produced outside this server and stored as submitted. No test was re-run here.</Alert> : null}
      <Turns a={a} />

      {a.violations?.length ? (
        <Alert tone="danger" title={`Patch / integrity violations (${a.violations.length})`}>
          <ul className="list-disc space-y-0.5 pl-4" data-testid="violations">
            {a.violations.map((v, i) => (
              <li key={i}>
                <span className="font-mono text-foreground">{v.kind}</span> · <span className="font-mono">{v.path}</span> — {v.message}
              </li>
            ))}
          </ul>
        </Alert>
      ) : (
        <p className="text-xs text-muted-foreground" data-testid="violations">No patch or integrity violations were recorded (unsafe paths, symlinks, binary files, protected test files).</p>
      )}

      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatTile label="Overall score" value={a.scores?.overall !== null && a.scores?.overall !== undefined ? formatScore(a.scores.overall) : "n/a"} sub={a.scores?.overall === null || a.scores?.overall === undefined ? (detail("overall")?.reason ?? (active ? "still running" : `no score: outcome “${a.outcome ?? a.status}”`)) : `formula ${formula}`} />
        <StatTile label="Wall / CPU time" value={ru ? formatSeconds(ru.wall_time_s) : "n/a"} sub={ru ? `CPU ${formatSeconds(ru.cpu_time_s)}` : "not measured"} />
        <StatTile label="Peak memory" value={ru ? formatBytes(ru.peak_memory_bytes) : "n/a"} sub={ru ? `limit ${formatBytes(ru.memory_limit_bytes)}${ru.oom_killed ? " · OOM-killed" : ""}${ru.notes?.length ? ` · ${ru.notes.join("; ")}` : ""}` : "not measured"} />
        <StatTile label="Diff" value={a.diff_stats ? `+${a.diff_stats.insertions} −${a.diff_stats.deletions}` : "n/a"} sub={a.changed_files?.length ? a.changed_files.join(", ") : "no files changed"} />
      </div>

      <div className="grid gap-4 xl:grid-cols-2">
        <Section title="Scores" testId="attempt-scores" description="Each dimension with the facts it was computed from, or the reason it is missing.">
          <MiniTable
            caption="Scores"
            empty={active ? "Scores appear when the attempt finishes." : "No scores were computed."}
            head={["Dimension", "Score", "Basis"]}
            align={["left", "right", "left"]}
            rows={scoreRows.map(([k, v]) => [
              <span key="k" className="font-medium">{SCORE_LABEL[k] ?? k.replace(/_/g, " ")}</span>,
              v.value === null || v.value === undefined ? <NaReason key="v" reason={v.reason ?? "not scored"} /> : <span key="v" className="font-mono tabular">{formatScore(v.value)}</span>,
              <code key="d" className="font-mono text-2xs break-all text-muted-foreground">{v.details ? JSON.stringify(v.details) : ""}</code>,
            ])}
          />
        </Section>
        <Section title="Constraints" description="“Not checked” means a free-text constraint with no machine check — it is neither a pass nor a fail.">
          <MiniTable
            caption="Constraint results"
            empty="No constraint results."
            head={["Constraint", "Type", "Result"]}
            rows={(a.constraint_results ?? []).map((c) => [c.description, <span key="t" className="font-mono">{c.type}</span>, c.satisfied === null ? <Badge key="s" variant="outline" title={c.note}>not checked</Badge> : c.satisfied ? <Badge key="s" variant="success">satisfied</Badge> : <Badge key="s" variant="danger">violated{c.observed !== undefined ? ` (${JSON.stringify(c.observed)})` : ""}</Badge>])}
          />
          <div>
            <h3 className="mb-1 text-xs font-semibold">Regressed tests</h3>
            {a.regressed_tests?.length ? <ul className="list-disc pl-5 font-mono text-xs text-danger">{a.regressed_tests.map((t) => <li key={t} className="break-all">{t}</li>)}</ul> : <p className="text-xs text-muted-foreground">None: no public test that passed on the snapshot fails after the change.</p>}
          </div>
        </Section>
      </div>

      {a.agent ? (
        <Section title="Agent run" testId="agent-summary" badges={<>{a.agent.is_mock ? <MockBadge /> : null}{a.agent.tokens_estimated ? <EstimatedBadge /> : null}</>}>
          {a.agent.is_mock ? <Alert tone="warning" title="Scripted mock agent">The tool calls below were replayed from a fixed script inside the real sandbox. They demonstrate trace recording, not a model&apos;s behaviour.</Alert> : null}
          {a.agent.error ? <Alert tone="danger" title="The agent loop reported an error"><span className="font-mono text-xs">{a.agent.error}</span></Alert> : null}
          <KeyValue
            columns={4}
            items={[
              { label: "Model", value: <span className="font-mono">{a.agent.provider}/{a.agent.model}</span> },
              { label: "Steps / tool calls", value: <span className="font-mono">{a.agent.steps} / {a.agent.tool_calls}</span> },
              { label: "Stop reason", value: <span className="font-mono">{a.agent.stop_reason ?? "n/a"}</span> },
              { label: `Tokens in → out${a.agent.tokens_estimated ? " (estimated)" : ""}`, value: <span className="font-mono">{a.agent.tokens_estimated ? "≈" : ""}{formatNumber(a.agent.input_tokens)} → {formatNumber(a.agent.output_tokens)}</span> },
            ]}
          />
          <div>
            <h3 className="mb-1 text-xs font-semibold">Final message</h3>
            <TextBlock mono={false} empty="the agent sent no final message">{a.agent.final_message}</TextBlock>
          </div>
        </Section>
      ) : null}

      {a.mode === "agent" ? (
        <section aria-labelledby="trace-h" className="space-y-3" data-testid="agent-trace">
          <h2 id="trace-h" className="text-sm font-semibold">
            Agent trace <span className="font-normal text-muted-foreground">— every model call and tool invocation, in order</span>
          </h2>
          <MiniTable
            caption="Tool invocations"
            empty="The agent made no tool calls."
            head={["#", "Tool", "Arguments", "Output", "Error", "Started", "Duration"]}
            align={["left", "left", "left", "left", "left", "left", "right"]}
            rows={toolCalls.map((e) => {
              const p = (e.payload ?? {}) as { arguments?: unknown; output?: unknown };
              const out = typeof p.output === "string" ? p.output : p.output === undefined ? "" : JSON.stringify(p.output);
              return [
                <span key="s" className="font-mono">{e.seq}</span>,
                <span key="n" className="font-mono font-medium">{e.name}</span>,
                <code key="a" className="line-clamp-3 max-w-xs font-mono text-2xs break-all" title={JSON.stringify(p.arguments)}>{JSON.stringify(p.arguments)}</code>,
                <code key="o" className="line-clamp-3 max-w-sm font-mono text-2xs break-all whitespace-pre-wrap" title={out.slice(0, 2000)}>{out || "(empty)"}</code>,
                e.error ? <span key="e" className="font-mono text-danger">{e.error}</span> : <span key="e" className="text-subtle-foreground">none</span>,
                <span key="t" className="font-mono whitespace-nowrap">{formatDateTime(e.timestamp)}</span>,
                <span key="d" className="font-mono whitespace-nowrap">{formatMs(e.duration_ms)}</span>,
              ];
            })}
          />
          <TraceViewer events={a.trace} emptyLabel={active ? "No trace events yet." : "No trace events were recorded for this attempt."} />
        </section>
      ) : null}

      {a.suites ? (
        <div className="grid gap-4 xl:grid-cols-2">
          {(["public", "heldout", "baseline_public", "baseline_heldout"] as const).filter((k) => a.suites?.[k]).map((k) => (
            <Suite key={k} name={k} s={a.suites![k]} />
          ))}
        </div>
      ) : (
        <EmptyState compact title={active ? "Tests have not run yet" : "No test suites were executed"} description={active ? undefined : (a.error ?? `Outcome: ${a.outcome ?? a.status}`)} />
      )}

      <Section title="Static analysis" description={sa?.available ? `${sa.tool}: ${sa.count ?? "n/a"} finding(s) after the change, ${sa.baseline_count ?? "n/a"} on the snapshot, ${sa.new_findings.length} new.` : undefined}>
        {sa ? sa.available ? <MiniTable caption="New static analysis findings" empty="The change introduced no new findings." head={["File", "Line", "Rule", "Message"]} rows={sa.new_findings.map((f) => [<span key="p" className="font-mono">{f.path}</span>, <span key="l" className="font-mono">{f.line ?? "–"}</span>, <span key="r" className="font-mono">{f.code}</span>, f.message])} /> : <NaReason reason={sa.reason ?? "static analysis was unavailable"} /> : <NaReason reason="not run" />}
      </Section>

      <Section title="Final diff" testId="attempt-diff" description={a.diff_stats ? `${a.diff_stats.files_changed} file(s) changed against the snapshot.` : undefined}>
        <CodeDiffViewer diff={a.final_diff ?? a.patch} emptyLabel="This attempt produced no diff." />
        {a.patch && a.final_diff && a.patch.trim() !== a.final_diff.trim() ? (
          <details>
            <summary className="cursor-pointer text-xs font-medium text-muted-foreground">Submitted patch (as provided, before normalisation)</summary>
            <CodeDiffViewer className="mt-2" diff={a.patch} />
          </details>
        ) : null}
      </Section>

      <div className="grid gap-4 xl:grid-cols-2">
        <Section title="Sandbox" testId="sandbox-info">
          {sb ? (
            <>
              {sb.is_fake ? <Alert tone="danger" title="Fake runner">This attempt was executed by a test double, not by an isolated container.</Alert> : null}
              <KeyValue
                columns={2}
                items={[
                  { label: "Runner", value: <span className="font-mono">{sb.runner ?? "n/a"} · Docker {sb.docker_version ?? "n/a"}</span> },
                  { label: "Image", value: <span className="font-mono text-xs break-all">{sb.image ?? "n/a"}</span> },
                  { label: "Network / user", value: <span className="font-mono">{sb.network ?? "n/a"} / {sb.user ?? "n/a"}</span> },
                  { label: "Runtime / container removed", value: <span className="font-mono">{sb.runtime ?? "default (runc)"} / {sb.container_removed === null || sb.container_removed === undefined ? "n/a" : sb.container_removed ? "yes" : "no"}</span> },
                ]}
              />
              {sb.flags?.length ? (
                <details>
                  <summary className="cursor-pointer text-xs font-medium text-muted-foreground">Container flags ({sb.flags.length})</summary>
                  <code className="mt-2 block rounded-md border border-border bg-surface-2/50 p-2 font-mono text-2xs break-all">{sb.flags.join(" ")}</code>
                </details>
              ) : null}
            </>
          ) : (
            <NaReason reason={a.result_source !== "sandbox" ? "imported result: it was not executed in this server's sandbox" : "no sandbox information was recorded"} />
          )}
          <KeyValue columns={2} items={[{ label: "Snapshot", value: <Mono value={a.snapshot_id} /> }, { label: "Attempt id", value: <Mono value={a.id} /> }]} />
        </Section>
        <Section title="Execution log" testId="attempt-logs">
          <TextBlock className="text-xs" empty="no log output was captured">{a.logs}</TextBlock>
        </Section>
      </div>
      {a.manifest ? <details className="rounded-lg border border-border bg-surface px-4 py-3 shadow-card"><summary className="cursor-pointer text-sm font-semibold">Reproducibility manifest</summary><JsonViewer className="mt-3" value={a.manifest} expandDepth={1} label="Manifest" /></details> : null}
    </div>
  );
}

