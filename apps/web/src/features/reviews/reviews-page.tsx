"use client";

import { Play, Plus } from "lucide-react";
import Link from "next/link";
import * as React from "react";

import { SegmentedBar } from "@/components/charts";
import { DataTable, type Column } from "@/components/shared/data-table";
import { PageHeader } from "@/components/shared/page-header";
import { SyntheticBadge } from "@/components/shared/provenance";
import { EmptyState } from "@/components/shared/states";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { useReviewBatches, useReviews } from "@/lib/api/hooks";
import type { ReviewBatch } from "@/lib/api/types";
import { ProjectScope, useCurrentProject } from "@/lib/project";

import { CreateReviewBatchDialog } from "./create-batch-dialog";

export const REVIEW_STATUS_COLORS: Record<string, string> = {
  resolved: "var(--success-solid)",
  needs_adjudication: "var(--warning-solid)",
  open: "var(--series-1)",
  invalid: "var(--chart-axis)",
};

export function batchSegments(b: Pick<ReviewBatch, "resolved" | "needs_adjudication" | "open" | "invalid">) {
  return [
    { key: "resolved", label: "Resolved", value: b.resolved, color: REVIEW_STATUS_COLORS.resolved },
    { key: "needs_adjudication", label: "Needs adjudication", value: b.needs_adjudication, color: REVIEW_STATUS_COLORS.needs_adjudication },
    { key: "open", label: "Open", value: b.open, color: REVIEW_STATUS_COLORS.open },
    { key: "invalid", label: "Invalid", value: b.invalid, color: REVIEW_STATUS_COLORS.invalid },
  ];
}

/** Data origin of a batch, read from its first item (the batches endpoint does not carry it). */
export function BatchOrigin({ projectId, batch }: { projectId: string; batch: string }) {
  const q = useReviews(projectId, { batch, limit: 1, offset: 0 });
  const first = q.data?.items[0];
  if (!first) return null;
  return (
    <>
      {first.data_origin === "synthetic" ? <SyntheticBadge what="review data" /> : null}
      <Badge variant="outline">{first.kind === "coding" ? "Coding" : "Response"}</Badge>
    </>
  );
}

function BatchesTable({ projectId }: { projectId: string }) {
  const q = useReviewBatches(projectId);
  const columns: Column<ReviewBatch>[] = [
    {
      id: "batch",
      header: "Batch",
      sortValue: (b) => b.batch,
      cell: (b) => (
        <div className="flex flex-wrap items-center gap-2">
          <Link href={`/reviews/${encodeURIComponent(b.batch)}`} className="font-medium hover:text-accent-text hover:underline">
            {b.batch}
          </Link>
          <BatchOrigin projectId={projectId} batch={b.batch} />
        </div>
      ),
    },
    { id: "progress", header: "Progress", cell: (b) => <SegmentedBar ariaLabel={`Review status of batch ${b.batch}`} segments={batchSegments(b)} total={b.total} className="min-w-72" /> },
    { id: "total", header: "Items", align: "right", sortValue: (b) => b.total, cell: (b) => <span className="font-mono tabular">{b.total}</span> },
    { id: "mine", header: "Annotated by me", align: "right", sortValue: (b) => b.annotated_by_me ?? 0, cell: (b) => <span className="font-mono tabular">{b.annotated_by_me ?? 0}</span> },
    {
      id: "actions",
      header: <span className="sr-only">Actions</span>,
      align: "right",
      cell: (b) => (
        <Button asChild variant="secondary" size="sm">
          <Link href={`/reviews/${encodeURIComponent(b.batch)}/workspace`}>
            <Play /> Review
          </Link>
        </Button>
      ),
    },
  ];
  return (
    <DataTable
      caption="Review batches"
      columns={columns}
      rows={q.data}
      rowKey={(b) => b.batch}
      isLoading={q.isPending}
      error={q.error}
      onRetry={() => void q.refetch()}
      empty={<EmptyState title="No review batches yet" description="Create a batch from a finished run with two models. Reviewers then compare the two responses blind, without model identities." />}
    />
  );
}

export function ReviewsPage() {
  const { projectId } = useCurrentProject();
  const [open, setOpen] = React.useState(false);
  return (
    <>
      <PageHeader
        title="Human Review"
        description="Blind pairwise preference review. Human, automated (LLM judge) and synthetic annotations are stored and reported separately and never mixed."
        actions={
          <Button disabled={!projectId} onClick={() => setOpen(true)}>
            <Plus /> Create review batch
          </Button>
        }
      />
      <ProjectScope>{(pid) => <BatchesTable projectId={pid} />}</ProjectScope>
      {projectId ? <CreateReviewBatchDialog open={open} onOpenChange={setOpen} projectId={projectId} /> : null}
    </>
  );
}
