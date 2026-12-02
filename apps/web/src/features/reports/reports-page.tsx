"use client";

import { ChevronDown, Download, FileText, Loader, ScrollText } from "lucide-react";
import Link from "next/link";
import * as React from "react";

import { DataTable, type Column } from "@/components/shared/data-table";
import { Mono, TimeAgo } from "@/components/shared/misc";
import { PageHeader } from "@/components/shared/page-header";
import { EmptyState } from "@/components/shared/states";
import { StatusBadge } from "@/components/shared/status-badge";
import { Alert } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuLabel, DropdownMenuTrigger } from "@/components/ui/dropdown-menu";
import { Tooltip } from "@/components/ui/tooltip";
import { ApiError } from "@/lib/api/client";
import { downloadFile } from "@/lib/api/download";
import { useReports, useRunRegression } from "@/lib/api/hooks";
import type { ReportItem } from "@/lib/api/types";
import { ProjectScope } from "@/lib/project";
import { notify } from "@/lib/toast";

const FORMAT_LABEL: Record<string, string> = { html: "HTML", md: "Markdown", json: "JSON", jsonl: "JSONL", csv: "CSV", pdf: "PDF" };

function GateStatus({ item }: { item: ReportItem }) {
  const q = useRunRegression(item.id, item.has_baseline);
  if (!item.has_baseline) return <span className="text-xs text-subtle-foreground" title="This run was created without a baseline run">no baseline</span>;
  if (q.isError) {
    return (
      <Tooltip content={q.error?.message ?? "The regression gate could not be evaluated."}>
        <span tabIndex={0} className="text-xs text-warning underline decoration-dotted underline-offset-2">
          unavailable
        </span>
      </Tooltip>
    );
  }
  if (!q.data) return <Loader className="size-3.5 animate-spin text-muted-foreground" aria-label="Loading regression status" />;
  const g = q.data.gate;
  return (
    <Tooltip content={g.violations.length ? <ul className="list-disc space-y-0.5 pl-3.5">{g.violations.map((v, i) => <li key={i}>{v.message}</li>)}</ul> : `${g.checked.length} threshold(s) checked, none violated.`}>
      <span tabIndex={0} className="inline-flex rounded-sm" data-testid="gate-status" data-passed={g.passed}>
        <StatusBadge status={g.passed ? "PASSED" : "FAILED"} label={g.passed ? "Gate passed" : `Gate failed (${g.violations.length})`} />
      </span>
    </Tooltip>
  );
}

function ExportMenu({ item, formats, optional, unavailable, onUnavailable }: { item: ReportItem; formats: string[]; optional: Record<string, string>; unavailable: Record<string, string>; onUnavailable: (format: string, message: string) => void }) {
  const [busy, setBusy] = React.useState<string | null>(null);
  const run = async (format: string) => {
    setBusy(format);
    try {
      const r = await downloadFile(`/runs/${item.id}/report`, { query: { format }, fallbackName: `evalbench-run-${item.id}.${format}` });
      notify.success("Download started", r.filename);
    } catch (e) {
      if (e instanceof ApiError && e.status === 503) {
        onUnavailable(format, e.message);
        notify.warning(`${FORMAT_LABEL[format] ?? format} export is not available on this server`, e.message);
      } else notify.error(e, "Download failed");
    } finally {
      setBusy(null);
    }
  };
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <Button variant="secondary" size="sm" disabled={busy !== null} data-testid="export-menu" aria-label={`Export report of ${item.name}`}>
          {busy ? <Loader className="animate-spin" /> : <Download />} Export <ChevronDown className="!size-3.5" />
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end" className="w-64">
        <DropdownMenuLabel>Report format</DropdownMenuLabel>
        {formats.map((f) => (
          <DropdownMenuItem key={f} onSelect={() => void run(f)} data-testid={`export-${f}`}>
            <FileText />
            <span className="min-w-0">
              <span className="block">{FORMAT_LABEL[f] ?? f}</span>
              {unavailable[f] ? <span className="block text-xs text-warning">Unavailable: {unavailable[f]}</span> : optional[f] ? <span className="block text-xs text-muted-foreground">Optional: {optional[f]}</span> : null}
            </span>
          </DropdownMenuItem>
        ))}
      </DropdownMenuContent>
    </DropdownMenu>
  );
}

function ReportsTable({ projectId }: { projectId: string }) {
  const q = useReports(projectId);
  const [unavailable, setUnavailable] = React.useState<Record<string, string>>({});
  const formats = q.data?.formats ?? [];
  const optional = q.data?.optional_formats ?? {};
  const columns: Column<ReportItem>[] = [
    {
      id: "name",
      header: "Evaluation run",
      sortValue: (r) => r.name,
      cell: (r) => (
        <div className="min-w-0">
          <Link href={`/runs/${r.id}`} className="font-medium hover:text-accent-text hover:underline">
            {r.name}
          </Link>
          <span className="block font-mono text-2xs text-subtle-foreground">{r.id}</span>
        </div>
      ),
    },
    { id: "status", header: "Status", sortValue: (r) => r.status, cell: (r) => <StatusBadge status={r.status} /> },
    { id: "gate", header: "Baseline regression", cell: (r) => <GateStatus item={r} /> },
    { id: "checksum", header: "Config checksum", cell: (r) => <Mono value={r.config_checksum} truncate={12} /> },
    { id: "finished", header: "Finished", align: "right", sortValue: (r) => r.finished_at, cell: (r) => <TimeAgo value={r.finished_at} className="text-xs text-muted-foreground" /> },
    {
      id: "actions",
      header: <span className="sr-only">Exports</span>,
      align: "right",
      cell: (r) => (
        <span className="flex justify-end gap-1.5">
          <ExportMenu item={r} formats={formats} optional={optional} unavailable={unavailable} onUnavailable={(f, m) => setUnavailable((u) => ({ ...u, [f]: m }))} />
          <Tooltip content="Download the JSONL execution log (all trace events)">
            <Button
              variant="ghost"
              size="icon-sm"
              aria-label={`Download execution log of ${r.name}`}
              onClick={async () => {
                try {
                  const res = await downloadFile(`/runs/${r.id}/logs`, { fallbackName: `evalbench-run-${r.id}-log.jsonl` });
                  notify.success("Download started", res.filename);
                } catch (e) {
                  notify.error(e, "Download failed");
                }
              }}
            >
              <ScrollText />
            </Button>
          </Tooltip>
        </span>
      ),
    },
  ];
  return (
    <div className="space-y-4">
      {Object.entries(unavailable).map(([f, m]) => (
        <Alert key={f} tone="warning" title={`${FORMAT_LABEL[f] ?? f} export is unavailable on this server`} data-testid={`unavailable-${f}`}>
          {m}
        </Alert>
      ))}
      <DataTable
        caption="Exportable reports"
        columns={columns}
        rows={q.data?.items}
        rowKey={(r) => r.id}
        isLoading={q.isPending}
        error={q.error}
        onRetry={() => void q.refetch()}
        initialSort={undefined}
        empty={<EmptyState title="No reports yet" description="Finished evaluation runs (completed, partially completed, failed or cancelled) can be exported as reports." action={<Button asChild size="sm"><Link href="/runs/new">New evaluation</Link></Button>} />}
      />
      {q.data ? (
        <p className="text-xs text-muted-foreground">
          Formats offered by this API: {formats.map((f) => FORMAT_LABEL[f] ?? f).join(", ")}.
          {Object.entries(optional).map(([f, why]) => (
            <span key={f}>
              {" "}
              {FORMAT_LABEL[f] ?? f} {why}.
            </span>
          ))}
        </p>
      ) : null}
    </div>
  );
}

export function ReportsPage() {
  return (
    <>
      <PageHeader title="Reports" description="Self-contained exports of finished evaluation runs, rendered by the API from stored results." />
      <ProjectScope>{(projectId) => <ReportsTable projectId={projectId} />}</ProjectScope>
    </>
  );
}
