"use client";

import { Plus } from "lucide-react";
import Link from "next/link";
import * as React from "react";

import { DataTable, FilterField, type Column } from "@/components/shared/data-table";
import { MetricValue } from "@/components/shared/metric-value";
import { KeyValue, TimeAgo } from "@/components/shared/misc";
import { PageHeader } from "@/components/shared/page-header";
import { MockBadge, SyntheticBadge } from "@/components/shared/provenance";
import { EmptyState, QueryBoundary } from "@/components/shared/states";
import { StatusBadge } from "@/components/shared/status-badge";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Select } from "@/components/ui/input";
import { Progress } from "@/components/ui/progress";
import { isActiveStatus } from "@/lib/api/hooks";
import { useBenchmarks, useInferenceCapabilities, type Benchmark } from "@/lib/api/labs/inference";
import { ProjectScope } from "@/lib/project";

import { NaReason, Section } from "../labs/common";

const PAGE = 25;
export const KIND_LABEL: Record<string, string> = { benchmark: "Benchmark", sweep_point: "Sweep point", precision: "Precision experiment" };

export function CapabilitiesPanel() {
  const q = useInferenceCapabilities();
  return (
    <Section title="Capabilities of this deployment" testId="inference-capabilities">
      <QueryBoundary query={q}>
        {(c) => (
          <KeyValue
            columns={4}
            items={[
              {
                label: "Mock target",
                value: c.mock_target.available ? (
                  <span className="flex flex-wrap items-center gap-1.5">
                    <Badge variant="success">available</Badge> <span className="font-mono text-xs">{c.mock_target.mode}</span> {c.mock_target.is_synthetic ? <SyntheticBadge what="dataset" /> : null}
                  </span>
                ) : (
                  <Badge variant="warning">unavailable</Badge>
                ),
              },
              { label: "Real targets", value: <span className="text-xs">registered models with provider {c.supported_providers.join(", ")}</span> },
              { label: "GPU monitoring", value: <span data-testid="inference-gpu">{c.gpu.available ? <Badge variant="success">{c.gpu.device_count} device(s)</Badge> : <NaReason reason={c.gpu.reason ?? "no GPU detected"} />}</span> },
              { label: "Precision experiment", value: c.precision.available ? <span className="text-xs">{c.precision.variants.join(", ")} · {c.precision.note}</span> : <NaReason reason={c.precision.reason} /> },
              { label: "Limits", value: <span className="font-mono text-xs">≤ {c.limits.max_total_requests.toLocaleString("en-US")} requests · concurrency ≤ {c.limits.max_concurrency} · ≤ {c.limits.max_sweep_points} sweep points</span> },
              { label: "Sweep parameters", value: <span className="font-mono text-xs">{c.sweep_parameters.join(", ")}</span> },
              { label: "Batch size", value: <span className="text-xs text-muted-foreground">{c.batch_size_note}</span> },
            ]}
          />
        )}
      </QueryBoundary>
    </Section>
  );
}

function BenchmarksTable({ projectId }: { projectId: string }) {
  const [kind, setKind] = React.useState("");
  const [offset, setOffset] = React.useState(0);
  const q = useBenchmarks(projectId, { kind: kind || undefined, limit: PAGE, offset });
  const columns: Column<Benchmark>[] = [
    {
      id: "name",
      header: "Benchmark",
      cell: (b) => (
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-2">
            <Link href={`/inference/benchmarks/${b.id}`} className="font-medium hover:text-accent-text hover:underline">
              {b.name}
            </Link>
            {b.is_mock_target ? <MockBadge what="model" /> : null}
            {b.kind === "precision" && b.is_synthetic ? <SyntheticBadge what="dataset" /> : null}
          </div>
          {b.group_id ? (
            <Link href={`/inference/sweeps/${b.group_id}`} className="text-xs text-accent-text hover:underline">
              Open sweep comparison ({b.sweep?.parameter})
            </Link>
          ) : null}
        </div>
      ),
    },
    { id: "kind", header: "Kind", cell: (b) => <Badge variant="outline">{KIND_LABEL[b.kind] ?? b.kind}</Badge> },
    {
      id: "status",
      header: "Status",
      cell: (b) => (
        <div className="space-y-1">
          <StatusBadge status={b.status} />
          {isActiveStatus(b.status) && b.progress ? <Progress value={b.progress.total ? (b.progress.completed / b.progress.total) * 100 : 0} label={`Progress of ${b.name}`} className="w-28" /> : null}
        </div>
      ),
    },
    { id: "rps", header: "Requests/s", align: "right", cell: (b) => (b.kind === "precision" ? <span className="text-xs text-subtle-foreground">—</span> : <MetricValue align="right" value={b.summary.requests_per_second} format="number" reason={b.status_reason ?? "No successful request was measured."} />) },
    { id: "p50", header: "P50 latency", align: "right", cell: (b) => (b.kind === "precision" ? <span className="text-xs text-subtle-foreground">—</span> : <MetricValue align="right" value={b.summary.latency_ms?.p50} format="ms" reason={b.status_reason ?? "No successful request was measured."} />) },
    { id: "p95", header: "P95 latency", align: "right", cell: (b) => (b.kind === "precision" ? <span className="text-xs text-subtle-foreground">—</span> : <MetricValue align="right" value={b.summary.latency_ms?.p95} format="ms" reason={b.status_reason ?? "No successful request was measured."} />) },
    { id: "err", header: "Error rate", align: "right", cell: (b) => (b.kind === "precision" ? <span className="text-xs text-subtle-foreground">—</span> : <MetricValue align="right" value={b.summary.error_rate} format="percent" reason="No request was attempted." />) },
    { id: "created", header: "Created", align: "right", cell: (b) => <TimeAgo value={b.created_at} className="text-xs text-muted-foreground" /> },
  ];
  return (
    <DataTable
      caption="Inference benchmarks"
      columns={columns}
      rows={q.data?.items}
      rowKey={(b) => b.id}
      isLoading={q.isPending}
      isFetching={q.isPlaceholderData}
      error={q.error}
      onRetry={() => void q.refetch()}
      toolbar={
        <FilterField label="Kind">
          <Select
            value={kind}
            onChange={(e) => {
              setKind(e.target.value);
              setOffset(0);
            }}
            className="w-52"
          >
            <option value="">All kinds</option>
            {Object.entries(KIND_LABEL).map(([k, l]) => (
              <option key={k} value={k}>
                {l}
              </option>
            ))}
          </Select>
        </FilterField>
      }
      pagination={q.data ? { total: q.data.total, limit: PAGE, offset, onChange: setOffset, noun: "benchmarks" } : undefined}
      empty={
        <EmptyState
          title={kind ? "No benchmarks of this kind" : "No inference benchmarks yet"}
          description="A benchmark sends a controlled load to an OpenAI-compatible endpoint (or the built-in mock server) and measures latency, throughput and errors per request."
          action={
            <Button asChild size="sm">
              <Link href="/inference/new">
                <Plus /> New benchmark
              </Link>
            </Button>
          }
        />
      }
    />
  );
}

export function InferencePage() {
  return (
    <div className="space-y-5">
      <PageHeader
        className="mb-0"
        title="Inference Benchmarks"
        description="Load-test serving endpoints: throughput, latency percentiles, time to first token, inter-token latency, queueing and cost. Timings against the mock target are genuine measurements of a synthetic server, not of a model."
        actions={
          <Button asChild>
            <Link href="/inference/new">
              <Plus /> New benchmark
            </Link>
          </Button>
        }
      />
      <CapabilitiesPanel />
      <ProjectScope>{(projectId) => <BenchmarksTable projectId={projectId} />}</ProjectScope>
    </div>
  );
}
