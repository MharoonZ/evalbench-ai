"use client";

import { Download } from "lucide-react";
import Link from "next/link";
import * as React from "react";

import { DataTable, type Column } from "@/components/shared/data-table";
import { MetricValue } from "@/components/shared/metric-value";
import { KeyValue, TimeAgo } from "@/components/shared/misc";
import { PageHeader } from "@/components/shared/page-header";
import { MockBadge, SyntheticBadge } from "@/components/shared/provenance";
import { EmptyState, QueryBoundary } from "@/components/shared/states";
import { StatusBadge } from "@/components/shared/status-badge";
import { Alert } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { api } from "@/lib/api/client";
import { isActiveStatus, useApiMutation } from "@/lib/api/hooks";
import { useCodingAttempts, useCodingTasks, useSandboxStatus, type CodingAttempt, type CodingTask } from "@/lib/api/labs/coding";
import { ProjectScope } from "@/lib/project";

import { Section, useQueryParam } from "../labs/common";
import { SourceBadge } from "./shared";

export function SandboxPanel() {
  const q = useSandboxStatus();
  return (
    <Section title="Sandbox" testId="sandbox-status" description="Candidate code and agent tool calls run only inside this sandbox; without it the API refuses to execute anything.">
      <QueryBoundary query={q}>
        {(s) => (
          <>
            <div className="flex flex-wrap items-center gap-2">
              {s.available ? <Badge variant="success">available</Badge> : <Badge variant="warning">unavailable</Badge>}
              <span className="text-xs text-muted-foreground">
                mode <span className="font-mono text-foreground">{s.mode ?? "n/a"}</span> · Docker <span className="font-mono text-foreground">{s.docker_version ?? "n/a"}</span> · runtime <span className="font-mono text-foreground">{s.runtime ?? "default (runc)"}</span>
              </span>
            </div>
            {!s.available ? (
              <Alert tone="warning" title="Code execution is unavailable in this deployment">
                <p data-testid="sandbox-reason">{s.reason ?? "The server gave no reason."}</p>
                {s.how_to_enable ? <p className="mt-1"><span className="font-medium text-foreground">How to enable: </span>{s.how_to_enable}</p> : null}
                <p className="mt-1">Tasks, stored results and imports of externally produced results keep working; starting an evaluation returns the server&apos;s explanation.</p>
              </Alert>
            ) : null}
            <KeyValue
              columns={2}
              items={[
                { label: "Base image", value: <span className="font-mono text-xs break-all">{s.base_image ?? "n/a"}{s.base_image_present === false ? " (not built yet)" : ""}</span> },
                {
                  label: "Isolation controls",
                  value: (
                    <ul className="flex flex-wrap gap-1.5" data-testid="sandbox-isolation">
                      {s.isolation.map((i) => (
                        <li key={i}>
                          <Badge variant="outline">{i}</Badge>
                        </li>
                      ))}
                    </ul>
                  ),
                },
              ]}
            />
            {s.warning ? (
              <Alert tone="warning" title="Isolation boundary">
                {s.warning}
              </Alert>
            ) : null}
          </>
        )}
      </QueryBoundary>
    </Section>
  );
}

function TasksTable({ projectId }: { projectId: string }) {
  const q = useCodingTasks(projectId);
  const demo = useApiMutation((withResults: boolean) => api<CodingTask[]>("/coding/tasks/load-demo", { method: "POST", body: { project_id: projectId, include_reference_results: withResults } }), {
    invalidate: [["coding"], ["overview"]],
    successMessage: (r) => `${r.length} demo task(s) loaded`,
  });
  const columns: Column<CodingTask>[] = [
    {
      id: "name",
      header: "Task",
      sortValue: (t) => t.name,
      cell: (t) => (
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <Link href={`/coding/tasks/${t.id}`} className="font-mono font-medium hover:text-accent-text hover:underline">
              {t.name}
            </Link>
            {t.is_synthetic ? <SyntheticBadge what="dataset" /> : null}
          </div>
          <p className="max-w-xl truncate text-xs text-muted-foreground">{t.description}</p>
        </div>
      ),
    },
    { id: "turns", header: "Turns", align: "right", cell: (t) => <span className="font-mono text-xs tabular">{t.turns}</span> },
    { id: "public", header: "Public test files", align: "right", cell: (t) => <span className="font-mono text-xs tabular">{t.public_tests.length}</span> },
    { id: "heldout", header: "Held-out test files", align: "right", cell: (t) => <span className="font-mono text-xs tabular">{t.heldout_test_count}</span> },
    { id: "cands", header: "Bundled candidates", cell: (t) => <span className="font-mono text-xs text-muted-foreground">{t.candidate_labels.join(", ") || "none"}</span> },
    { id: "attempts", header: "Attempts", align: "right", sortValue: (t) => t.attempt_count, cell: (t) => <span className="font-mono text-xs tabular">{t.attempt_count}</span> },
    { id: "created", header: "Created", align: "right", cell: (t) => <TimeAgo value={t.created_at} className="text-xs text-muted-foreground" /> },
  ];
  const loadDemo = (
    <Button variant="secondary" size="sm" disabled={demo.isPending} onClick={() => demo.mutate(false)}>
      <Download /> {demo.isPending ? "Loading…" : "Load demo tasks"}
    </Button>
  );
  return (
    <DataTable
      caption="Coding tasks"
      columns={columns}
      rows={q.data?.items}
      rowKey={(t) => t.id}
      isLoading={q.isPending}
      error={q.error}
      onRetry={() => void q.refetch()}
      toolbar={
        <div className="flex w-full flex-wrap items-center justify-between gap-2">
          <p className="text-xs text-muted-foreground">A task pins a repository snapshot, a problem statement, public tests and held-out tests the candidate never sees.</p>
          {loadDemo}
        </div>
      }
      empty={<EmptyState title="No coding tasks yet" description="Load the bundled synthetic demo tasks (a small text-utility repository with a bug fix, a feature and a multi-turn task)." action={loadDemo} />}
    />
  );
}

interface ComparisonRow {
  id: string;
  task: string;
  taskId: string;
  attempts: CodingAttempt[];
}

function Evaluations({ projectId }: { projectId: string }) {
  const q = useCodingAttempts(projectId, { limit: 200, offset: 0 });
  const rows = React.useMemo<ComparisonRow[] | undefined>(() => {
    if (!q.data) return undefined;
    const map = new Map<string, ComparisonRow>();
    for (const a of q.data.items) {
      const id = a.comparison_id ?? a.id;
      const row = map.get(id) ?? { id, task: a.task_name, taskId: a.coding_task_id, attempts: [] };
      row.attempts.push(a);
      map.set(id, row);
    }
    return Array.from(map.values());
  }, [q.data]);
  const finals = (r: ComparisonRow) => {
    const byLabel = new Map<string, CodingAttempt>();
    for (const a of r.attempts) if (!byLabel.has(a.label) || (byLabel.get(a.label) as CodingAttempt).turn < a.turn) byLabel.set(a.label, a);
    return Array.from(byLabel.values()).sort((a, b) => a.label.localeCompare(b.label));
  };
  const columns: Column<ComparisonRow>[] = [
    {
      id: "task",
      header: "Evaluation",
      cell: (r) => (
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <Link href={`/coding/comparisons/${r.id}`} className="font-medium hover:text-accent-text hover:underline">
              {r.task} · {r.attempts[0].mode} mode
            </Link>
            {r.attempts.some((a) => a.is_mock) ? <MockBadge what="run" /> : null}
            {r.attempts.some((a) => a.result_source !== "sandbox") ? <SourceBadge source="imported" /> : null}
          </div>
          <span className="font-mono text-xs text-subtle-foreground">{r.id.slice(0, 8)}</span>
        </div>
      ),
    },
    {
      id: "status",
      header: "Status",
      cell: (r) => {
        const counts = new Map<string, number>();
        r.attempts.forEach((a) => counts.set(a.status, (counts.get(a.status) ?? 0) + 1));
        return (
          <div className="flex flex-wrap gap-1">
            {Array.from(counts).map(([s, n]) => (
              <StatusBadge key={s} status={s} label={`${n} ${s.replace(/_/g, " ").toLowerCase()}`} />
            ))}
          </div>
        );
      },
    },
    {
      id: "cands",
      header: "Candidates · overall score (final turn)",
      cell: (r) => (
        <ul className="min-w-56 space-y-0.5">
          {finals(r).map((a) => (
            <li key={a.label} className="flex items-center justify-between gap-3 text-xs">
              <Link href={`/coding/attempts/${a.id}`} className="truncate font-mono hover:underline">
                {a.label}
              </Link>
              <MetricValue value={a.scores?.overall} reason={isActiveStatus(a.status) ? "Still running." : `No score: outcome is “${a.outcome ?? a.status}”.`} />
            </li>
          ))}
        </ul>
      ),
    },
    { id: "created", header: "Started", align: "right", cell: (r) => <TimeAgo value={r.attempts[r.attempts.length - 1].created_at} className="text-xs text-muted-foreground" /> },
  ];
  return (
    <DataTable
      caption="Coding evaluations"
      columns={columns}
      rows={rows}
      rowKey={(r) => r.id}
      isLoading={q.isPending}
      error={q.error}
      onRetry={() => void q.refetch()}
      toolbar={<p className="text-xs text-muted-foreground">Attempts grouped by comparison (latest {q.data?.items.length ?? 0} of {q.data?.total ?? 0} attempts). Start an evaluation from a task page.</p>}
      empty={<EmptyState title="No evaluations yet" description="Open a task and compare bundled or pasted patches, or let an agent model attempt it." />}
    />
  );
}

export function CodingPage() {
  const [tab, setTab] = useQueryParam("tab", "tasks");
  return (
    <div className="space-y-5">
      <PageHeader className="mb-0" title="Coding Agents" description="Evaluate patches and coding agents on pinned repository snapshots: public and held-out tests, regressions, static analysis and resource usage, executed in a network-isolated sandbox." />
      <SandboxPanel />
      <Tabs value={tab} onValueChange={setTab}>
        <TabsList>
          <TabsTrigger value="tasks">Tasks</TabsTrigger>
          <TabsTrigger value="evaluations">Evaluations</TabsTrigger>
        </TabsList>
        <TabsContent value="tasks">
          <ProjectScope>{(projectId) => <TasksTable projectId={projectId} />}</ProjectScope>
        </TabsContent>
        <TabsContent value="evaluations">
          <ProjectScope>{(projectId) => <Evaluations projectId={projectId} />}</ProjectScope>
        </TabsContent>
      </Tabs>
    </div>
  );
}
