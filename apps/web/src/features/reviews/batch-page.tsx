"use client";

import { Bot, Download, Gavel, Loader, Pencil, Play } from "lucide-react";
import Link from "next/link";
import * as React from "react";

import { SegmentedBar } from "@/components/charts";
import { DataTable, FilterField, type Column } from "@/components/shared/data-table";
import { MetricValue } from "@/components/shared/metric-value";
import { PageHeader } from "@/components/shared/page-header";
import { MockBadge } from "@/components/shared/provenance";
import { EmptyState, ErrorState, LoadingState } from "@/components/shared/states";
import { StatusBadge } from "@/components/shared/status-badge";
import { Alert } from "@/components/ui/alert";
import { Badge, type BadgeVariant } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Checkbox, Switch } from "@/components/ui/checkbox";
import { Dialog, DialogBody, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Field } from "@/components/ui/form";
import { Select } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { api, ApiError, errorMessage } from "@/lib/api/client";
import { downloadFile } from "@/lib/api/download";
import { useAgreement, useApiMutation, useMe, useModels, useReviewBatches, useReviews } from "@/lib/api/hooks";
import type { AgreementStats, AnnotatorType, ReviewItem } from "@/lib/api/types";
import { formatPercent, formatPValue } from "@/lib/format";
import { ProjectScope } from "@/lib/project";
import { notify } from "@/lib/toast";

import { batchSegments, BatchOrigin } from "./reviews-page";

export const ANNOTATOR: Record<AnnotatorType, { label: string; variant: BadgeVariant; description: string }> = {
  human: { label: "Human", variant: "success", description: "Judgements entered by people in the blind workspace." },
  automated: { label: "Automated (LLM judge)", variant: "accent", description: "Model-based estimates from a judge model. Never counted as human consensus." },
  synthetic: { label: "Synthetic", variant: "warning", description: "Simulated annotations for demonstrations and tests. Not real reviewer data." },
};

export function AnnotatorBadge({ type }: { type: AnnotatorType }) {
  const a = ANNOTATOR[type] ?? { label: type, variant: "outline" as const };
  return (
    <Badge variant={a.variant} data-annotator={type}>
      {a.label}
    </Badge>
  );
}

function Stat({ label, value, hint }: { label: string; value: React.ReactNode; hint?: string }) {
  return (
    <div className="flex items-baseline justify-between gap-3 py-1.5" title={hint}>
      <dt className="text-xs text-muted-foreground">{label}</dt>
      <dd className="text-sm">{value}</dd>
    </div>
  );
}

function AgreementCard({ projectId, batch, type }: { projectId: string; batch: string; type: AnnotatorType }) {
  const q = useAgreement(projectId, batch, type);
  const meta = ANNOTATOR[type];
  const why = (s: AgreementStats) => s.agreement.notes[0] ?? "Not enough overlapping annotations to compute this statistic.";
  return (
    <Card data-testid={`agreement-${type}`}>
      <CardHeader>
        <div className="space-y-1">
          <CardTitle className="flex items-center gap-2">
            <AnnotatorBadge type={type} />
          </CardTitle>
          <CardDescription>{meta.description}</CardDescription>
        </div>
      </CardHeader>
      <CardContent>
        {q.isError ? (
          <ErrorState compact error={q.error} onRetry={() => void q.refetch()} />
        ) : !q.data ? (
          <LoadingState variant="form" rows={3} />
        ) : (
          <div className="space-y-3">
            <dl className="divide-y divide-border">
              <Stat label="Annotations / items" value={<span className="font-mono tabular" data-testid={`n-annotations-${type}`}>{q.data.agreement.n_annotations} / {q.data.agreement.n_items}</span>} />
              <Stat label="Annotators" value={<span className="font-mono tabular">{q.data.agreement.reviewers.length}</span>} />
              <Stat label="Percentage agreement (direction)" hint="Share of commonly annotated items where two annotators chose the same side" value={<MetricValue value={q.data.agreement.mean_percent_agreement} format="percent" reason={why(q.data)} />} />
              <Stat label="Cohen's κ (direction)" hint="Chance-corrected agreement on the chosen side; mean over annotator pairs" value={<MetricValue value={q.data.agreement.mean_cohen_kappa} reason={why(q.data)} />} />
              <Stat label="Weighted κ (ordinal)" hint="Kappa with ordinal weights on the 8-point scale; mean over annotator pairs" value={<MetricValue value={q.data.agreement.mean_weighted_kappa} reason={why(q.data)} />} />
              <Stat label="Krippendorff's α (ordinal)" value={<MetricValue value={q.data.agreement.krippendorff_alpha_ordinal} reason={why(q.data)} />} />
              <Stat label="Krippendorff's α (nominal)" value={<MetricValue value={q.data.agreement.krippendorff_alpha_nominal} reason={why(q.data)} />} />
            </dl>
            {q.data.agreement.notes.length ? (
              <ul className="list-disc pl-4 text-xs text-muted-foreground">
                {q.data.agreement.notes.map((n, i) => (
                  <li key={i}>{n}</li>
                ))}
              </ul>
            ) : null}

            <div>
              <p className="mb-1 text-2xs font-medium tracking-wide text-subtle-foreground uppercase">Position bias</p>
              <p className="text-xs text-muted-foreground">
                {q.data.position_bias.n === 0 ? (
                  "No preference annotations yet."
                ) : (
                  <>
                    The response shown first was preferred in <span className="font-mono text-foreground tabular">{q.data.position_bias.first_position_preferred}</span> of <span className="font-mono text-foreground tabular">{q.data.position_bias.n}</span> preferences (<span className="font-mono text-foreground">{formatPercent(q.data.position_bias.first_position_rate)}</span>; binomial test against 50%: p = <span className="font-mono text-foreground">{formatPValue(q.data.position_bias.p_value)}</span>).
                  </>
                )}
              </p>
            </div>

            {q.data.agreement.pairs.length ? (
              <details>
                <summary className="cursor-pointer text-xs font-medium">Annotator pairs ({q.data.agreement.pairs.length})</summary>
                <div className="scrollbar-thin mt-2 overflow-x-auto">
                  <table className="w-full text-xs">
                    <thead>
                      <tr className="border-b border-border text-left text-subtle-foreground">
                        <th scope="col" className="py-1 pr-3 font-medium">Pair</th>
                        <th scope="col" className="py-1 pr-3 text-right font-medium">Common</th>
                        <th scope="col" className="py-1 pr-3 text-right font-medium">Agree (dir.)</th>
                        <th scope="col" className="py-1 pr-3 text-right font-medium">Agree (exact)</th>
                        <th scope="col" className="py-1 pr-3 text-right font-medium">κ</th>
                        <th scope="col" className="py-1 text-right font-medium">Weighted κ</th>
                      </tr>
                    </thead>
                    <tbody>
                      {q.data.agreement.pairs.map((p, i) => (
                        <tr key={i} className="border-b border-border last:border-0">
                          <td className="py-1 pr-3 font-mono">{p.reviewer_a} ↔ {p.reviewer_b}</td>
                          <td className="py-1 pr-3 text-right font-mono tabular">{p.n_common}</td>
                          <td className="py-1 pr-3 text-right"><MetricValue value={p.percent_agreement_direction} format="percent" /></td>
                          <td className="py-1 pr-3 text-right"><MetricValue value={p.percent_agreement_exact} format="percent" /></td>
                          <td className="py-1 pr-3 text-right"><MetricValue value={p.cohen_kappa_direction} reason="Undefined for this pair (e.g. no variation in the ratings)." /></td>
                          <td className="py-1 text-right"><MetricValue value={p.weighted_kappa_ordinal} reason="Undefined for this pair (e.g. no variation in the ratings)." /></td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </details>
            ) : null}

            <div>
              <p className="mb-1 text-2xs font-medium tracking-wide text-subtle-foreground uppercase">Calibration against gold items</p>
              {q.data.calibration.length === 0 ? (
                <p className="text-xs text-muted-foreground">No calibration items with a gold preference were annotated in this batch.</p>
              ) : (
                <ul className="space-y-1 text-xs">
                  {q.data.calibration.map((c, i) => {
                    const row = c as { reviewer?: string; n?: number; direction_accuracy?: number | null; mean_absolute_deviation?: number | null };
                    return (
                      <li key={i} className="flex flex-wrap justify-between gap-2">
                        <span className="font-mono">{row.reviewer}</span>
                        <span className="text-muted-foreground">
                          n={row.n} · direction accuracy <MetricValue value={row.direction_accuracy} format="percent" /> · mean abs. deviation <MetricValue value={row.mean_absolute_deviation} format="number" />
                        </span>
                      </li>
                    );
                  })}
                </ul>
              )}
            </div>
          </div>
        )}
      </CardContent>
    </Card>
  );
}

interface ExportOutcome {
  filename: string;
  records: number | null;
  excludedNoWinner: number | null;
  excludedUnresolved: number | null;
  countedFromFile: boolean;
}

function ExportDialog({ open, onOpenChange, projectId, batch }: { open: boolean; onOpenChange: (o: boolean) => void; projectId: string; batch: string }) {
  const [format, setFormat] = React.useState<"preference" | "raw">("preference");
  const [type, setType] = React.useState<AnnotatorType>("human");
  const [calibration, setCalibration] = React.useState(false);
  const [busy, setBusy] = React.useState(false);
  const [error, setError] = React.useState<unknown>(null);
  const [result, setResult] = React.useState<ExportOutcome | null>(null);
  const num = (v: string | null) => (v !== null && v !== "" && Number.isFinite(Number(v)) ? Number(v) : null);
  const run = async () => {
    setBusy(true);
    setError(null);
    setResult(null);
    try {
      const r = await downloadFile("/reviews/export/preferences", { query: { project_id: projectId, batch, format, annotator_type: type, include_calibration: calibration }, fallbackName: `preferences-${batch}-${type}-${format}.jsonl`, readText: true });
      const header = num(r.headers.get("X-Records"));
      const lines = (r.text ?? "").split("\n").filter((l) => l.trim() !== "").length;
      setResult({ filename: r.filename, records: header ?? lines, countedFromFile: header === null, excludedNoWinner: num(r.headers.get("X-Excluded-No-Winner")), excludedUnresolved: num(r.headers.get("X-Excluded-Unresolved")) });
      notify.success("Export downloaded", r.filename);
    } catch (e) {
      setError(e);
    } finally {
      setBusy(false);
    }
  };
  const hidden = "not readable from the browser (the API does not expose this header via CORS)";
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent size="md">
        <DialogHeader>
          <DialogTitle>Export preference dataset</DialogTitle>
          <DialogDescription>JSONL for batch “{batch}”. Exactly one annotator type per file, so human, automated and synthetic labels never mix.</DialogDescription>
        </DialogHeader>
        <DialogBody className="space-y-4">
          <div className="grid gap-4 sm:grid-cols-2">
            <Field label="Format" hint={format === "preference" ? "One record per resolved comparison: prompt, chosen, rejected, preference strength, provenance (usable for DPO-style training)." : "One record per current annotation, unaggregated."}>
              <Select value={format} onChange={(e) => setFormat(e.target.value as "preference" | "raw")} data-testid="export-format">
                <option value="preference">preference (chosen / rejected pairs)</option>
                <option value="raw">raw (every annotation)</option>
              </Select>
            </Field>
            <Field label="Annotator type" hint={ANNOTATOR[type].description}>
              <Select value={type} onChange={(e) => setType(e.target.value as AnnotatorType)} data-testid="export-annotator">
                <option value="human">human</option>
                <option value="automated">automated (LLM judge)</option>
                <option value="synthetic">synthetic</option>
              </Select>
            </Field>
          </div>
          <div className="flex items-start gap-2">
            <Checkbox id="include-calibration" checked={calibration} onCheckedChange={(c) => setCalibration(c === true)} className="mt-0.5" />
            <div>
              <Label htmlFor="include-calibration">Include calibration items</Label>
              <p className="text-xs text-muted-foreground">Gold-labelled items used to check reviewers are excluded by default.</p>
            </div>
          </div>
          {type !== "human" ? (
            <Alert tone="warning" title={type === "synthetic" ? "Synthetic annotations" : "Automated annotations"}>
              {type === "synthetic" ? "This file will contain simulated labels. Do not use it as human preference data." : "This file will contain LLM-judge labels (model-based estimates), not human preferences."}
            </Alert>
          ) : null}
          {error ? (
            <Alert tone="danger" title="Export failed">
              {errorMessage(error)}
              {error instanceof ApiError && error.status === 403 ? " Exporting requires the editor role." : ""}
            </Alert>
          ) : null}
          {result ? (
            <div className="rounded-md border border-border p-3" data-testid="export-result">
              <p className="text-sm font-medium">
                Downloaded <code className="font-mono text-xs">{result.filename}</code>
              </p>
              <dl className="mt-2 divide-y divide-border text-sm">
                <Stat label="Records in file" value={<span className="font-mono tabular" data-testid="export-records">{result.records}{result.countedFromFile ? " (counted from the file)" : ""}</span>} />
                {format === "preference" ? (
                  <>
                    <Stat label="Excluded: no winner (ties, invalid)" value={result.excludedNoWinner !== null ? <span className="font-mono tabular">{result.excludedNoWinner}</span> : <span className="text-xs text-subtle-foreground">{hidden}</span>} />
                    <Stat label="Excluded: unresolved or under-reviewed" value={result.excludedUnresolved !== null ? <span className="font-mono tabular">{result.excludedUnresolved}</span> : <span className="text-xs text-subtle-foreground">{hidden}</span>} />
                  </>
                ) : null}
              </dl>
              {result.records === 0 ? <p className="mt-2 text-xs text-warning">The file is empty: no {type} annotation in this batch produced an exportable record.</p> : null}
            </div>
          ) : null}
        </DialogBody>
        <DialogFooter>
          <Button variant="secondary" onClick={() => onOpenChange(false)}>
            Close
          </Button>
          <Button onClick={() => void run()} disabled={busy} data-testid="export-download">
            {busy ? <Loader className="animate-spin" /> : <Download />} Download JSONL
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}

function AutoAnnotateDialog({ open, onOpenChange, projectId, batch }: { open: boolean; onOpenChange: (o: boolean) => void; projectId: string; batch: string }) {
  const models = useModels(projectId);
  const [judge, setJudge] = React.useState("");
  const selected = models.data?.items.find((m) => m.id === judge);
  const run = useApiMutation(() => api<{ job_id: string; items: number }>("/reviews/auto-annotate", { method: "POST", body: { project_id: projectId, batch, judge_model_config_id: judge } }), {
    toastError: false,
    successMessage: (r) => `Queued automated judging of ${r.items} items`,
    invalidate: [["reviews"]],
    onSuccess: () => onOpenChange(false),
  });
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent size="sm">
        <DialogHeader>
          <DialogTitle>Run automated judge</DialogTitle>
          <DialogDescription>A judge model compares both responses of every item in “{batch}”. Results are stored as <strong>automated</strong> annotations: they never count towards human consensus and are exported separately.</DialogDescription>
        </DialogHeader>
        <DialogBody className="space-y-3">
          <Field label="Judge model" required hint="Runs as a background job; refresh the dashboard to see new automated annotations. A judgement that fails is simply absent — it is never recorded as a tie.">
            <Select value={judge} onChange={(e) => setJudge(e.target.value)} data-testid="judge-select">
              <option value="">Select a model…</option>
              {(models.data?.items ?? []).map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name}
                  {m.is_mock ? " (mock)" : ""}
                </option>
              ))}
            </Select>
          </Field>
          {selected?.is_mock ? (
            <p className="flex items-center gap-1.5 text-xs text-muted-foreground">
              <MockBadge what="judge" /> A mock judge produces synthetic verdicts.
            </p>
          ) : null}
          {run.error ? (
            <Alert tone="danger" title="Could not queue the job">
              {errorMessage(run.error)}
            </Alert>
          ) : null}
        </DialogBody>
        <DialogFooter>
          <Button variant="secondary" onClick={() => onOpenChange(false)}>
            Cancel
          </Button>
          <Button disabled={!judge || run.isPending} onClick={() => run.mutate()}>
            {run.isPending ? <Loader className="animate-spin" /> : <Bot />} Queue judge
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}

const PAGE = 25;

function ItemsTable({ projectId, batch, canAdjudicate }: { projectId: string; batch: string; canAdjudicate: boolean }) {
  const [status, setStatus] = React.useState("");
  const [pending, setPending] = React.useState(false);
  const [offset, setOffset] = React.useState(0);
  const q = useReviews(projectId, { batch, status: status || undefined, pending_for_me: pending || undefined, limit: PAGE, offset });
  const base = `/reviews/${encodeURIComponent(batch)}`;
  const columns: Column<ReviewItem>[] = [
    { id: "n", header: "#", cell: (_r, i) => <span className="font-mono text-xs text-muted-foreground tabular">{offset + i + 1}</span> },
    { id: "prompt", header: "Task", cell: (r) => <span className="line-clamp-2 max-w-lg text-sm">{r.task_prompt_preview.trim() || "(empty prompt)"}</span> },
    {
      id: "status",
      header: "Status",
      sortValue: (r) => r.status,
      cell: (r) => (
        <span className="flex flex-wrap items-center gap-1">
          <StatusBadge status={r.status} />
          {r.adjudicated ? <Badge variant="outline">adjudicated</Badge> : null}
          {r.is_calibration ? <Badge variant="outline">calibration</Badge> : null}
        </span>
      ),
    },
    {
      id: "counts",
      header: "Annotations",
      cell: (r) => (
        <span className="flex flex-wrap gap-1 text-xs">
          <Badge variant={r.annotation_counts.human >= r.required_reviews ? "success" : "neutral"} title="Human annotations / required for consensus">
            human {r.annotation_counts.human}/{r.required_reviews}
          </Badge>
          {r.annotation_counts.automated ? <Badge variant="accent">automated {r.annotation_counts.automated}</Badge> : null}
          {r.annotation_counts.synthetic ? <Badge variant="warning">synthetic {r.annotation_counts.synthetic}</Badge> : null}
        </span>
      ),
    },
    { id: "mine", header: "By me", cell: (r) => (r.annotated_by_me ? <Badge variant="success">annotated</Badge> : <span className="text-xs whitespace-nowrap text-subtle-foreground">not yet</span>) },
    {
      id: "actions",
      header: <span className="sr-only">Actions</span>,
      align: "right",
      cell: (r) => (
        <span className="flex justify-end gap-1">
          <Button asChild variant="ghost" size="sm" title={r.adjudicated ? "Adjudicated items are closed for new annotations" : undefined}>
            <Link href={`${base}/workspace?review=${r.id}`} aria-disabled={r.adjudicated} className={r.adjudicated ? "pointer-events-none opacity-50" : undefined} tabIndex={r.adjudicated ? -1 : undefined}>
              {r.annotated_by_me ? <Pencil /> : <Play />} {r.annotated_by_me ? "Revise" : "Review"}
            </Link>
          </Button>
          <Button asChild variant="ghost" size="sm" title={canAdjudicate ? "Unblinded detail, history and adjudication" : "Unblinded detail requires the editor role"}>
            <Link href={`${base}/items/${r.id}`}>
              <Gavel /> Detail
            </Link>
          </Button>
        </span>
      ),
    },
  ];
  return (
    <DataTable
      caption={`Review items of batch ${batch}`}
      columns={columns}
      rows={q.data?.items}
      rowKey={(r) => r.id}
      isLoading={q.isPending}
      isFetching={q.isPlaceholderData}
      error={q.error}
      onRetry={() => void q.refetch()}
      dense
      toolbar={
        <>
          <FilterField label="Status">
            <Select value={status} onChange={(e) => { setStatus(e.target.value); setOffset(0); }} className="w-56" data-testid="item-status-filter">
              <option value="">All items</option>
              <option value="needs_adjudication">Needs adjudication (disagreement queue)</option>
              <option value="open">Open</option>
              <option value="resolved">Resolved</option>
              <option value="invalid">Invalid</option>
            </Select>
          </FilterField>
          <div className="flex items-center gap-2 pb-1.5">
            <Switch id="pending-me" checked={pending} onCheckedChange={(c) => { setPending(c); setOffset(0); }} />
            <Label htmlFor="pending-me" className="text-xs text-muted-foreground">
              Only items I still need to review
            </Label>
          </div>
        </>
      }
      pagination={q.data ? { total: q.data.total, limit: PAGE, offset, onChange: setOffset, noun: "items" } : undefined}
      empty={<EmptyState compact title={status === "needs_adjudication" ? "No disagreements waiting for adjudication" : status || pending ? "No items match these filters" : "This batch has no items"} />}
    />
  );
}

function BatchDashboard({ projectId, batch }: { projectId: string; batch: string }) {
  const batches = useReviewBatches(projectId);
  const me = useMe();
  const [exportOpen, setExportOpen] = React.useState(false);
  const [judgeOpen, setJudgeOpen] = React.useState(false);
  const info = batches.data?.find((b) => b.batch === batch);
  const isEditor = me.data ? ["editor", "admin"].includes(me.data.role) : false;
  const editorOnly = me.data && !isEditor ? `Requires the editor role (you are acting as ${me.data.role}).` : undefined;
  const base = `/reviews/${encodeURIComponent(batch)}`;

  return (
    <>
      <PageHeader
        title={batch}
        breadcrumbs={[{ label: "Human Review", href: "/reviews" }, { label: batch }]}
        badges={<BatchOrigin projectId={projectId} batch={batch} />}
        description="Batch dashboard: progress, agreement per annotator type, the disagreement queue and exports."
        actions={
          <>
            <Button asChild>
              <Link href={`${base}/workspace`} data-testid="start-reviewing">
                <Play /> {info?.annotated_by_me ? "Continue reviewing" : "Start reviewing"}
              </Link>
            </Button>
            <Button variant="secondary" disabled={!isEditor} title={editorOnly} onClick={() => setJudgeOpen(true)}>
              <Bot /> Automated judge…
            </Button>
            <Button variant="secondary" disabled={!isEditor} title={editorOnly} onClick={() => setExportOpen(true)} data-testid="open-export">
              <Download /> Export preferences…
            </Button>
          </>
        }
      />
      {batches.isError && !batches.data ? (
        <ErrorState error={batches.error} onRetry={() => void batches.refetch()} />
      ) : !batches.data ? (
        <LoadingState variant="detail" />
      ) : !info ? (
        <Card>
          <EmptyState title="Batch not found" description={`No review items exist in a batch named “${batch}” in this project.`} action={<Button asChild variant="secondary"><Link href="/reviews">All batches</Link></Button>} />
        </Card>
      ) : (
        <div className="space-y-6">
          <Card>
            <CardContent className="grid gap-5 pt-4 md:grid-cols-[minmax(0,2fr)_minmax(0,1fr)]">
              <div className="space-y-2">
                <p className="text-xs font-medium text-muted-foreground">Workflow status of {info.total} items (derived from human annotations and adjudication only)</p>
                <SegmentedBar ariaLabel="Items by review status" segments={batchSegments(info)} total={info.total} />
              </div>
              <div>
                <p className="text-xs font-medium text-muted-foreground">Your progress</p>
                <p className="mt-1 text-2xl font-semibold tracking-tight" data-testid="annotated-by-me">
                  {info.annotated_by_me ?? 0}
                  <span className="text-base font-normal text-muted-foreground"> / {info.total} annotated</span>
                </p>
                <p className="text-xs text-muted-foreground">as {me.data?.display_name ?? "…"}</p>
              </div>
            </CardContent>
          </Card>

          <section aria-labelledby="agreement-h" className="space-y-2">
            <h2 id="agreement-h" className="text-sm font-semibold">
              Agreement by annotator type
            </h2>
            <p className="text-xs text-muted-foreground">Each column is computed only from annotations of that type. A statistic shows n/a when there are too few overlapping annotations to compute it.</p>
            <div className="grid gap-4 xl:grid-cols-3">
              {(["human", "automated", "synthetic"] as const).map((t) => (
                <AgreementCard key={t} projectId={projectId} batch={batch} type={t} />
              ))}
            </div>
          </section>

          <section aria-labelledby="items-h" className="space-y-2">
            <h2 id="items-h" className="text-sm font-semibold">
              Review items
            </h2>
            <ItemsTable projectId={projectId} batch={batch} canAdjudicate={isEditor} />
          </section>
        </div>
      )}
      {exportOpen ? <ExportDialog open onOpenChange={setExportOpen} projectId={projectId} batch={batch} /> : null}
      {judgeOpen ? <AutoAnnotateDialog open onOpenChange={setJudgeOpen} projectId={projectId} batch={batch} /> : null}
    </>
  );
}

export function ReviewBatchPage({ batch }: { batch: string }) {
  return <ProjectScope>{(projectId) => <BatchDashboard projectId={projectId} batch={batch} />}</ProjectScope>;
}

