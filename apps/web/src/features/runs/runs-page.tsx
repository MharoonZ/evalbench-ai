"use client";

import { Plus } from "lucide-react";
import Link from "next/link";
import * as React from "react";

import { DataTable, FilterField, type Column } from "@/components/shared/data-table";
import { MetricValue } from "@/components/shared/metric-value";
import { Mono, TimeAgo } from "@/components/shared/misc";
import { PageHeader } from "@/components/shared/page-header";
import { MockBadge, SyntheticBadge } from "@/components/shared/provenance";
import { EmptyState } from "@/components/shared/states";
import { StatusBadge } from "@/components/shared/status-badge";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Select } from "@/components/ui/input";
import { Progress } from "@/components/ui/progress";
import { isActiveStatus, useRuns } from "@/lib/api/hooks";
import type { Run } from "@/lib/api/types";
import { formatDuration } from "@/lib/format";
import { ProjectScope } from "@/lib/project";

const STATUSES = ["RUNNING", "QUEUED", "PENDING", "COMPLETED", "PARTIALLY_COMPLETED", "FAILED", "CANCELLED"];
const PAGE = 25;

function RunsTable({ projectId }: { projectId: string }) {
  const [status, setStatus] = React.useState("");
  const [offset, setOffset] = React.useState(0);
  const q = useRuns(projectId, { status: status || undefined, limit: PAGE, offset });
  const columns: Column<Run>[] = [
    {
      id: "name",
      header: "Run",
      sortValue: (r) => r.name,
      cell: (r) => (
        <div className="min-w-0">
          <div className="flex items-center gap-2">
            <Link href={`/runs/${r.id}`} className="truncate font-medium hover:text-accent-text hover:underline">
              {r.name}
            </Link>
            {r.is_mock ? <MockBadge what="run" /> : null}
            {r.baseline_run_id ? <Badge variant="outline">has baseline</Badge> : null}
          </div>
          <Mono value={r.id} truncate={8} copy={false} className="text-subtle-foreground" />
        </div>
      ),
    },
    {
      id: "status",
      header: "Status",
      sortValue: (r) => r.status,
      cell: (r) => (
        <div className="space-y-1">
          <StatusBadge status={r.status} />
          {isActiveStatus(r.status) ? <Progress value={r.total_cells ? (r.completed_cells / r.total_cells) * 100 : 0} label={`Progress of ${r.name}`} className="w-28" /> : null}
        </div>
      ),
    },
    {
      id: "cells",
      header: "Cells",
      align: "right",
      sortValue: (r) => r.total_cells,
      cell: (r) => (
        <span className="font-mono text-xs whitespace-nowrap tabular">
          {r.completed_cells}/{r.total_cells}
          {r.failed_cells > 0 ? <span className="block text-danger">{r.failed_cells} failed</span> : null}
        </span>
      ),
    },
    {
      id: "dataset",
      header: "Dataset",
      cell: (r) =>
        r.dataset?.id ? (
          <span className="flex items-center gap-1.5 whitespace-nowrap">
            <Link href={`/datasets/${r.dataset.id}`} className="hover:underline">
              {r.dataset.name}
            </Link>
            <span className="font-mono text-xs text-muted-foreground">v{r.dataset.version}</span>
            {r.dataset.is_synthetic ? <SyntheticBadge /> : null}
          </span>
        ) : (
          <span className="text-xs text-subtle-foreground">n/a</span>
        ),
    },
    {
      id: "models",
      header: "Pass rate by model",
      cell: (r) => {
        const models = Object.entries(r.summary?.models ?? {});
        if (models.length === 0) return <span className="text-xs text-subtle-foreground">{isActiveStatus(r.status) ? "in progress" : "no results"}</span>;
        return (
          <ul className="min-w-44 space-y-0.5">
            {models.map(([name, s]) => (
              <li key={name} className="flex items-center justify-between gap-3 text-xs">
                <span className="truncate font-mono">{name}</span>
                <MetricValue value={s.pass_rate} format="percent" reason="No scored samples for this model." />
              </li>
            ))}
          </ul>
        );
      },
    },
    { id: "duration", header: "Duration", align: "right", cell: (r) => <span className="font-mono text-xs whitespace-nowrap tabular">{formatDuration(r.started_at, r.finished_at)}</span> },
    { id: "created", header: "Created", align: "right", sortValue: (r) => r.created_at, cell: (r) => <TimeAgo value={r.created_at} className="text-xs text-muted-foreground" /> },
  ];
  return (
    <DataTable
      caption="Evaluation runs"
      columns={columns}
      rows={q.data?.items}
      rowKey={(r) => r.id}
      isLoading={q.isPending}
      isFetching={q.isPlaceholderData}
      error={q.error}
      onRetry={() => void q.refetch()}
      toolbar={
        <FilterField label="Status">
          <Select
            value={status}
            onChange={(e) => {
              setStatus(e.target.value);
              setOffset(0);
            }}
            className="w-52"
          >
            <option value="">All statuses</option>
            {STATUSES.map((s) => (
              <option key={s} value={s}>
                {s.replace(/_/g, " ").toLowerCase()}
              </option>
            ))}
          </Select>
        </FilterField>
      }
      pagination={q.data ? { total: q.data.total, limit: PAGE, offset, onChange: setOffset, noun: "runs" } : undefined}
      empty={
        <EmptyState
          title={status ? "No runs with this status" : "No evaluation runs yet"}
          description={status ? "Clear the status filter to see all runs." : "A run evaluates one or more models on a dataset version with a task's scorers."}
          action={
            status ? (
              <Button variant="secondary" size="sm" onClick={() => setStatus("")}>
                Clear filter
              </Button>
            ) : (
              <Button asChild size="sm">
                <Link href="/runs/new">
                  <Plus /> New evaluation
                </Link>
              </Button>
            )
          }
        />
      }
    />
  );
}

export function RunsPage() {
  return (
    <>
      <PageHeader
        title="Evaluation Runs"
        description="Each run is the cross product of models × samples. Failed cells are isolated and counted; they never count as a score of 0."
        actions={
          <Button asChild>
            <Link href="/runs/new">
              <Plus /> New evaluation
            </Link>
          </Button>
        }
      />
      <ProjectScope>{(projectId) => <RunsTable projectId={projectId} />}</ProjectScope>
    </>
  );
}
