"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import * as React from "react";

import { DataTable, type Column } from "@/components/shared/data-table";
import { TimeAgo } from "@/components/shared/misc";
import { PageHeader } from "@/components/shared/page-header";
import { SyntheticBadge } from "@/components/shared/provenance";
import { EmptyState } from "@/components/shared/states";
import { Badge } from "@/components/ui/badge";
import { useDatasets } from "@/lib/api/hooks";
import type { Dataset } from "@/lib/api/types";
import { ProjectScope, useCurrentProject } from "@/lib/project";

import { ImportButton } from "./import-dialog";

function DatasetsTable({ projectId }: { projectId: string }) {
  const q = useDatasets(projectId);
  const columns: Column<Dataset>[] = [
    {
      id: "name",
      header: "Name",
      sortValue: (d) => d.name,
      cell: (d) => (
        <div className="flex items-center gap-2">
          <Link href={`/datasets/${d.id}`} className="font-medium hover:text-accent-text hover:underline">
            {d.name}
          </Link>
          {d.is_synthetic ? <SyntheticBadge /> : null}
        </div>
      ),
    },
    { id: "description", header: "Description", cell: (d) => <span className="line-clamp-1 max-w-md text-muted-foreground">{d.description || "—"}</span> },
    { id: "type", header: "Task type", sortValue: (d) => d.task_type, cell: (d) => <Badge variant="outline">{d.task_type}</Badge> },
    { id: "version", header: "Latest version", align: "right", sortValue: (d) => d.latest_version, cell: (d) => <span className="font-mono text-xs tabular">{d.latest_version > 0 ? `v${d.latest_version}` : "no version"}</span> },
    { id: "updated", header: "Updated", align: "right", sortValue: (d) => d.updated_at, cell: (d) => <TimeAgo value={d.updated_at} className="text-xs text-muted-foreground" /> },
  ];
  return (
    <DataTable
      caption="Datasets"
      columns={columns}
      rows={q.data?.items}
      rowKey={(d) => d.id}
      isLoading={q.isPending}
      error={q.error}
      onRetry={() => void q.refetch()}
      empty={<EmptyState title="No datasets yet" description="Import a CSV, JSON or JSONL file. Every import is validated and stored as an immutable, fingerprinted version." action={<ImportButton projectId={projectId} />} />}
    />
  );
}

export function DatasetsPage() {
  const router = useRouter();
  const { projectId } = useCurrentProject();
  return (
    <>
      <PageHeader
        title="Datasets"
        description="Versioned evaluation datasets. Versions are immutable and content-addressed, so a run can always be traced to the exact samples it used."
        actions={projectId ? <ImportButton projectId={projectId} onImported={(d) => router.push(`/datasets/${d.id}`)} /> : null}
      />
      <ProjectScope>{(projectId) => <DatasetsTable projectId={projectId} />}</ProjectScope>
    </>
  );
}
