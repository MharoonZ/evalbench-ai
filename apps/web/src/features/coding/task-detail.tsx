"use client";

import { FileInput, Play, Plus, Trash2 } from "lucide-react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import * as React from "react";

import { DataTable } from "@/components/shared/data-table";
import { JsonViewer } from "@/components/shared/json-viewer";
import { MetricValue } from "@/components/shared/metric-value";
import { KeyValue, Mono, TextBlock, TimeAgo } from "@/components/shared/misc";
import { PageHeader } from "@/components/shared/page-header";
import { MockBadge, SyntheticBadge } from "@/components/shared/provenance";
import { EmptyState, ErrorState, LoadingState } from "@/components/shared/states";
import { StatusBadge } from "@/components/shared/status-badge";
import { Alert } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Dialog, DialogBody, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Field } from "@/components/ui/form";
import { Input, Select, Textarea } from "@/components/ui/input";
import { api } from "@/lib/api/client";
import { isActiveStatus, useApiMutation, useModels } from "@/lib/api/hooks";
import { SCORE_LABEL, useCodingAttempts, useCodingTask, useSandboxStatus, type CodingTaskDetail, type EvaluationOut } from "@/lib/api/labs/coding";
import { formatBytes, formatPercent } from "@/lib/format";

import { CheckRow, MiniTable, MutationError, Section, toggleIn } from "../labs/common";
import { AttemptOutcome, SourceBadge } from "./shared";

interface Pasted {
  label: string;
  patches: string[];
}

function StartEvaluation({ task }: { task: CodingTaskDetail }) {
  const router = useRouter();
  const sandbox = useSandboxStatus();
  const models = useModels(task.project_id);
  const [mode, setMode] = React.useState<"patch" | "agent">("patch");
  const [bundled, setBundled] = React.useState<string[]>(task.candidate_labels);
  const [pasted, setPasted] = React.useState<Pasted[]>([]);
  const [modelIds, setModelIds] = React.useState<string[]>([]);
  const [turns, setTurns] = React.useState("");
  const start = useApiMutation(
    () =>
      api<EvaluationOut>(`/coding/tasks/${task.id}/evaluations`, {
        method: "POST",
        body: mode === "patch" ? { mode, bundled_candidates: bundled, candidates: pasted.map((p) => (task.turns > 1 ? { label: p.label.trim(), patches: p.patches } : { label: p.label.trim(), patch: p.patches[0] })) } : { mode, model_config_ids: modelIds, turns: turns.trim() ? Number(turns) : null },
      }),
    { invalidate: [["coding"], ["overview"]], toastError: false, successMessage: "Evaluation started", onSuccess: (r) => router.push(`/coding/comparisons/${r.comparison_id}`) },
  );
  const labels = [...bundled, ...pasted.map((p) => p.label.trim())];
  const problem =
    mode === "patch"
      ? labels.length === 0
        ? "Select a bundled candidate or add a patch."
        : pasted.some((p) => !p.label.trim() || p.patches.some((x) => !x.trim()))
          ? "Every pasted candidate needs a label and a patch for each turn."
          : new Set(labels).size !== labels.length
            ? "Candidate labels must be unique."
            : null
      : modelIds.length === 0
        ? "Select at least one model configuration."
        : turns.trim() && (!/^\d+$/.test(turns.trim()) || Number(turns) < 1 || Number(turns) > task.turns)
          ? `Turns must be between 1 and ${task.turns}.`
          : null;
  const list = (models.data?.items ?? []).filter((m) => !m.archived);
  return (
    <Section title="Start an evaluation" testId="start-evaluation" description="Every candidate is applied to a fresh copy of the pinned snapshot and tested in its own sandbox container. Candidates of one evaluation are compared side by side.">
      {sandbox.data && !sandbox.data.available ? (
        <Alert tone="warning" title="The sandbox is unavailable: the API will refuse to execute code">
          <p>{sandbox.data.reason}</p>
          {sandbox.data.how_to_enable ? <p className="mt-1">How to enable: {sandbox.data.how_to_enable}</p> : null}
          <p className="mt-1">You can still submit to see the server&apos;s answer, or import results produced elsewhere.</p>
        </Alert>
      ) : null}
      <Field label="Mode" className="max-w-md">
        <Select value={mode} onChange={(e) => setMode(e.target.value as "patch" | "agent")}>
          <option value="patch">Patch mode — evaluate given patches</option>
          <option value="agent">Agent mode — a model edits the repository with tools</option>
        </Select>
      </Field>
      {mode === "patch" ? (
        <div className="space-y-4">
          <fieldset className="space-y-2">
            <legend className="text-sm font-medium">Bundled demo candidates</legend>
            {task.candidate_labels.length ? (
              <div className="grid gap-2 sm:grid-cols-2">
                {task.candidate_labels.map((l) => (
                  <CheckRow key={l} id={`cand-${l}`} checked={bundled.includes(l)} onChange={(on) => setBundled((b) => toggleIn(b, l, on))} label={<span className="font-mono">{l}</span>} />
                ))}
              </div>
            ) : (
              <p className="text-xs text-muted-foreground">This task ships no bundled candidates.</p>
            )}
          </fieldset>
          {pasted.map((p, i) => (
            <div key={i} className="space-y-3 rounded-lg border border-border p-3">
              <div className="flex items-end gap-3">
                <Field label="Candidate label" required className="max-w-xs flex-1">
                  <Input className="font-mono" autoComplete="off" value={p.label} onChange={(e) => setPasted((s) => s.map((x, j) => (j === i ? { ...x, label: e.target.value } : x)))} />
                </Field>
                <Button variant="ghost" size="icon" aria-label={`Remove candidate ${p.label || i + 1}`} onClick={() => setPasted((s) => s.filter((_, j) => j !== i))}>
                  <Trash2 />
                </Button>
              </div>
              {p.patches.map((patch, t) => (
                <Field key={t} label={task.turns > 1 ? `Unified diff for turn ${t + 1}` : "Unified diff"} required hint="Output of `git diff` against the snapshot. Patches touching protected paths (tests) are rejected and reported as violations.">
                  <Textarea rows={6} className="font-mono text-xs" spellCheck={false} value={patch} onChange={(e) => setPasted((s) => s.map((x, j) => (j === i ? { ...x, patches: x.patches.map((y, k) => (k === t ? e.target.value : y)) } : x)))} />
                </Field>
              ))}
            </div>
          ))}
          <Button variant="secondary" size="sm" onClick={() => setPasted((s) => [...s, { label: `candidate-${s.length + 1}`, patches: Array.from({ length: task.turns }, () => "") }])}>
            <Plus /> Add a pasted patch
          </Button>
        </div>
      ) : (
        <div className="space-y-4">
          <fieldset className="space-y-2">
            <legend className="text-sm font-medium">Agent models</legend>
            {list.length === 0 ? (
              <p className="text-xs text-muted-foreground">No model configurations in this project. <Link href="/models/new" className="underline">Register one</Link>.</p>
            ) : (
              <div className="grid gap-2 sm:grid-cols-2">
                {list.map((m) => (
                  <CheckRow key={m.id} id={`agent-${m.id}`} checked={modelIds.includes(m.id)} onChange={(on) => setModelIds((s) => toggleIn(s, m.id, on))} label={<span className="font-mono">{m.name}</span>} badges={m.is_mock ? <MockBadge /> : null} description={`${m.provider}/${m.model_id}${m.is_mock ? (task.mock_agent_profiles.includes(m.model_id) ? " · scripted mock agent for this task" : " · no scripted profile for this task") : ""}`} />
                ))}
              </div>
            )}
          </fieldset>
          <Field label="Turns to run" className="max-w-xs" hint={`Empty = all ${task.turns} turn(s) of the task.`}>
            <Input inputMode="numeric" className="font-mono" value={turns} onChange={(e) => setTurns(e.target.value)} />
          </Field>
          <Alert tone="info" title="Mock agents are scripted">
            A mock model replays a fixed sequence of tool calls for this task. Its trace demonstrates tool-call recording and sandboxing; it says nothing about a real model&apos;s ability.
          </Alert>
        </div>
      )}
      <MutationError error={start.error} />
      <div className="flex items-center justify-end gap-3">
        {problem ? <span className="text-xs text-muted-foreground">{problem}</span> : null}
        <Button disabled={!!problem || start.isPending} onClick={() => start.mutate()}>
          <Play /> {start.isPending ? "Starting…" : "Start evaluation"}
        </Button>
      </div>
    </Section>
  );
}

function ImportDialog({ task, onClose }: { task: CodingTaskDetail; onClose: () => void }) {
  const router = useRouter();
  const [raw, setRaw] = React.useState("");
  const [note, setNote] = React.useState("");
  let results: unknown[] | null = null;
  let parseError: string | null = null;
  if (raw.trim()) {
    try {
      const v: unknown = JSON.parse(raw);
      const list = Array.isArray(v) ? v : v && typeof v === "object" && Array.isArray((v as { results?: unknown }).results) ? (v as { results: unknown[] }).results : null;
      if (!list || list.length === 0) parseError = 'Expected a JSON array of results or an object with a "results" array.';
      else results = list;
    } catch (e) {
      parseError = `Invalid JSON: ${e instanceof Error ? e.message : "parse error"}`;
    }
  }
  const imp = useApiMutation(() => api<EvaluationOut>(`/coding/tasks/${task.id}/attempts/import`, { method: "POST", body: { results, source_note: note.trim() } }), {
    invalidate: [["coding"], ["overview"]],
    toastError: false,
    successMessage: (r) => `${r.attempts.length} imported attempt(s) stored`,
    onSuccess: (r) => router.push(`/coding/comparisons/${r.comparison_id}`),
  });
  return (
    <Dialog open onOpenChange={(o) => (!o ? onClose() : undefined)}>
      <DialogContent size="lg">
        <DialogHeader>
          <DialogTitle>Import externally produced results</DialogTitle>
          <DialogDescription>For results computed where a sandbox exists (CI, another machine), e.g. the output of `evalbench coding run --json`.</DialogDescription>
        </DialogHeader>
        <DialogBody className="space-y-4">
          <Alert tone="warning" title="Imported results are not verified">
            The server stores them as submitted and does not re-run any test. They are flagged “Imported · unverified” wherever they appear.
          </Alert>
          <Field label="Results (JSON)" required error={parseError} hint={results ? `${results.length} result object(s) found.` : 'A JSON array of AttemptResult objects, or the full CLI output containing "results".'}>
            <Textarea rows={10} className="font-mono text-xs" spellCheck={false} value={raw} onChange={(e) => setRaw(e.target.value)} />
          </Field>
          <Field label="Source note" hint="Where the results come from: CI job, machine, date.">
            <Input value={note} onChange={(e) => setNote(e.target.value)} autoComplete="off" />
          </Field>
          <MutationError error={imp.error} />
        </DialogBody>
        <DialogFooter>
          <Button variant="secondary" onClick={onClose}>
            Cancel
          </Button>
          <Button disabled={!results || imp.isPending} onClick={() => imp.mutate()}>
            <FileInput /> {imp.isPending ? "Importing…" : "Import results"}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}

function TaskAttempts({ task }: { task: CodingTaskDetail }) {
  const q = useCodingAttempts(task.project_id, { task_id: task.id, limit: 100, offset: 0 });
  return (
    <section aria-labelledby="attempts-h" className="space-y-2">
      <h2 id="attempts-h" className="text-sm font-semibold">
        Attempts on this task
      </h2>
      <DataTable
        caption="Attempts on this task"
        dense
        columns={[
          { id: "label", header: "Candidate", cell: (a) => (<span className="flex flex-wrap items-center gap-2"><Link href={`/coding/attempts/${a.id}`} className="font-mono font-medium hover:underline">{a.label}</Link>{a.is_mock ? <MockBadge /> : null}<SourceBadge source={a.result_source} /></span>) },
          { id: "mode", header: "Mode", cell: (a) => <Badge variant="outline">{a.mode}</Badge> },
          { id: "turn", header: "Turn", align: "right", cell: (a) => <span className="font-mono text-xs">{a.turn}</span> },
          { id: "status", header: "Status", cell: (a) => <StatusBadge status={a.status} /> },
          { id: "outcome", header: "Outcome", cell: (a) => <AttemptOutcome outcome={a.outcome} passed={a.passed} /> },
          { id: "overall", header: "Overall", align: "right", cell: (a) => <MetricValue align="right" value={a.scores?.overall} reason={isActiveStatus(a.status) ? "Still running." : `No score: ${a.error ?? `outcome “${a.outcome ?? a.status}”`}.`} /> },
          { id: "cmp", header: "Comparison", cell: (a) => (a.comparison_id ? <Link href={`/coding/comparisons/${a.comparison_id}`} className="font-mono text-xs text-accent-text hover:underline">{a.comparison_id.slice(0, 8)}</Link> : <span className="text-xs text-subtle-foreground">—</span>) },
          { id: "created", header: "Created", align: "right", cell: (a) => <TimeAgo value={a.created_at} className="text-xs text-muted-foreground" /> },
        ]}
        rows={q.data?.items}
        rowKey={(a) => a.id}
        isLoading={q.isPending}
        error={q.error}
        onRetry={() => void q.refetch()}
        empty={<EmptyState compact title="No attempts yet" description="Start an evaluation above or import results." />}
      />
    </section>
  );
}

export function CodingTaskPage({ id }: { id: string }) {
  const q = useCodingTask(id);
  const [importing, setImporting] = React.useState(false);
  const crumbs = [{ label: "Coding Agents", href: "/coding" }, { label: q.data?.name ?? "Task" }];
  if (q.error) {
    return (
      <>
        <PageHeader title="Coding task" breadcrumbs={crumbs} />
        <ErrorState error={q.error} onRetry={() => void q.refetch()} />
      </>
    );
  }
  if (!q.data) return <LoadingState variant="detail" />;
  const t = q.data;
  const weights = t.definition.evaluation?.weights ?? {};
  return (
    <div className="space-y-5">
      <PageHeader
        className="mb-0"
        title={t.name}
        breadcrumbs={crumbs}
        badges={t.is_synthetic ? <SyntheticBadge what="dataset" /> : null}
        description={t.description}
        actions={
          <Button variant="secondary" onClick={() => setImporting(true)}>
            <FileInput /> Import results
          </Button>
        }
      />
      <div className="grid gap-4 xl:grid-cols-2">
        <Section title="Problem statement" testId="problem-statement">
          <TextBlock mono={false} maxHeight={false}>{t.problem_statement}</TextBlock>
        </Section>
        <Section title="Expected behaviour">
          <TextBlock mono={false} maxHeight={false}>{t.expected_behavior}</TextBlock>
        </Section>
      </div>
      <div className="grid gap-4 xl:grid-cols-2">
        <Section title="Constraints" description="Machine-checked where a check exists; free-text constraints are shown to the candidate and reported as not checked.">
          {t.constraints.length ? (
            <ul className="space-y-1.5 text-sm">
              {t.constraints.map((c, i) => (
                <li key={i} className="flex items-start gap-2">
                  <Badge variant={c.check ? "info" : "outline"} className="mt-0.5">{c.check ? "checked" : "free text"}</Badge>
                  <span>{c.description}{c.check ? <code className="ml-2 font-mono text-xs text-muted-foreground">{JSON.stringify(c.check)}</code> : null}</span>
                </li>
              ))}
            </ul>
          ) : (
            <p className="text-sm text-muted-foreground">No constraints.</p>
          )}
        </Section>
        <Section title="Tests and scoring">
          <KeyValue
            columns={2}
            items={[
              { label: "Turns", value: <span className="font-mono">{t.turns}</span> },
              { label: "Attempts so far", value: <span className="font-mono">{t.attempt_count}</span> },
              { label: "Public test files (visible to the candidate)", value: <span className="font-mono text-xs">{t.public_tests.join(", ") || "none"}</span> },
              { label: "Held-out test files (hidden)", value: <span className="font-mono">{t.heldout_test_count}</span> },
              { label: "Protected paths", value: <span className="font-mono text-xs">{(t.definition.protected_paths ?? []).join(", ") || "none"}</span> },
              { label: "Expected files / diff budget", value: <span className="font-mono text-xs">{(t.definition.evaluation?.expected_files ?? []).join(", ") || "any"} · {t.definition.evaluation?.diff_line_budget ?? "no"} line budget</span> },
            ]}
          />
          <div>
            <h3 className="mb-1 text-xs font-semibold">Score weights</h3>
            <ul className="flex flex-wrap gap-1.5">
              {Object.entries(weights).map(([k, w]) => (
                <li key={k}>
                  <Badge variant="outline">{(SCORE_LABEL[k] ?? k).replace(/ \(.*\)/, "")} {formatPercent(w, 0)}</Badge>
                </li>
              ))}
            </ul>
          </div>
        </Section>
      </div>
      <Section title="Repository snapshots" testId="snapshots" description={`Source: ${t.repo_url ?? t.repo_path ?? "n/a"}${t.pinned_commit ? ` @ ${t.pinned_commit}` : ""}. Every attempt starts from a snapshot whose tree hash is recorded with the result.`}>
        <MiniTable
          caption="Repository snapshots"
          empty="No snapshot has been taken yet; one is created with the first evaluation."
          head={["Snapshot", "Tree SHA-256 (fingerprint)", "Commit", "Files", "Size", "Protected files (hash)", "Created"]}
          align={["left", "left", "left", "right", "right", "left", "right"]}
          rows={t.snapshots.map((s) => [
            <Mono key="i" value={s.id} truncate={8} />,
            <Mono key="t" value={s.tree_sha256} truncate={20} />,
            s.commit_sha ? <Mono key="c" value={s.commit_sha} truncate={10} /> : <span key="c" className="text-subtle-foreground">not a git checkout</span>,
            <span key="f" className="font-mono">{s.file_count}</span>,
            <span key="s" className="font-mono">{formatBytes(s.size_bytes)}</span>,
            <ul key="p" className="space-y-0.5">
              {Object.entries(s.protected_hashes).map(([path, h]) => (
                <li key={path} className="font-mono">{path} <span className="text-subtle-foreground">{h.slice(0, 10)}…</span></li>
              ))}
            </ul>,
            <TimeAgo key="d" value={s.created_at} />,
          ])}
        />
      </Section>
      <StartEvaluation task={t} />
      <TaskAttempts task={t} />
      <Section title="Task definition" description="Held-out test sources are part of the definition; they are never shown to candidates.">
        <JsonViewer value={t.definition} expandDepth={1} label="Task definition" />
      </Section>
      {importing ? <ImportDialog task={t} onClose={() => setImporting(false)} /> : null}
    </div>
  );
}
