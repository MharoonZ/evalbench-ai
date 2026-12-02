"use client";

import { Plus, Trash2, Upload } from "lucide-react";
import Link from "next/link";
import * as React from "react";

import { Heatmap } from "@/components/charts/lab-charts";
import { HBarList } from "@/components/charts";
import { DataTable, type Column } from "@/components/shared/data-table";
import { useConfirm } from "@/components/shared/confirm-dialog";
import { MetricValue } from "@/components/shared/metric-value";
import { KeyValue, Mono, TimeAgo } from "@/components/shared/misc";
import { PageHeader } from "@/components/shared/page-header";
import { SyntheticBadge } from "@/components/shared/provenance";
import { EmptyState, QueryBoundary } from "@/components/shared/states";
import { StatusBadge } from "@/components/shared/status-badge";
import { Alert } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Dialog, DialogBody, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Field } from "@/components/ui/form";
import { Input, Select } from "@/components/ui/input";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { api } from "@/lib/api/client";
import { useApiMutation } from "@/lib/api/hooks";
import { useMlAlgorithms, useMlDatasets, useMlGroups, type MlDataset, type MlEda, type MlGroup } from "@/lib/api/labs/ml";
import { formatNumber, formatPercent, formatScore } from "@/lib/format";
import { ProjectScope } from "@/lib/project";

import { MiniTable, MutationError, Section, useQueryParam } from "../labs/common";

const num = (v: number | null | undefined) => (v === null || v === undefined ? "n/a" : Math.abs(v) >= 1000 ? formatNumber(v, 1) : v.toPrecision(4).replace(/\.?0+$/, ""));

function GroupsTable({ projectId }: { projectId: string }) {
  const q = useMlGroups(projectId);
  const columns: Column<MlGroup>[] = [
    {
      id: "name",
      header: "Experiment group",
      sortValue: (g) => g.name,
      cell: (g) => (
        <div>
          <Link href={`/ml/groups/${g.group_id}`} className="font-medium hover:text-accent-text hover:underline">
            {g.name}
          </Link>
          <p className="font-mono text-xs text-muted-foreground">seed {g.seed}</p>
        </div>
      ),
    },
    { id: "dataset", header: "Dataset", cell: (g) => <span className="font-mono text-xs">{g.dataset_name}</span> },
    { id: "task", header: "Task", cell: (g) => <Badge variant="outline">{g.task_type}</Badge> },
    {
      id: "status",
      header: "Experiments",
      cell: (g) => (
        <div className="flex flex-wrap gap-1">
          {Object.entries(g.status_counts).map(([s, n]) => (
            <StatusBadge key={s} status={s} label={`${n} ${s.replace(/_/g, " ").toLowerCase()}`} />
          ))}
        </div>
      ),
    },
    { id: "algos", header: "Algorithms", cell: (g) => <span className="text-xs text-muted-foreground">{g.algorithms.join(", ")}</span> },
    {
      id: "best",
      header: "Best model (primary metric, test set)",
      cell: (g) =>
        g.best ? (
          <Link href={`/ml/experiments/${g.best.experiment_id}`} className="group flex items-baseline gap-2 text-xs">
            <span className="font-mono font-medium group-hover:underline">{g.best.algorithm}</span>
            <span className="text-muted-foreground">{g.best.metric}</span>
            <span className="font-mono tabular">{formatScore(g.best.value)}</span>
          </Link>
        ) : (
          <span className="text-xs text-subtle-foreground">n/a — no completed experiment</span>
        ),
    },
    { id: "created", header: "Created", align: "right", sortValue: (g) => g.created_at, cell: (g) => <TimeAgo value={g.created_at} className="text-xs text-muted-foreground" /> },
  ];
  return (
    <DataTable
      caption="ML experiment groups"
      columns={columns}
      rows={q.data?.items}
      rowKey={(g) => g.group_id}
      isLoading={q.isPending}
      error={q.error}
      onRetry={() => void q.refetch()}
      empty={
        <EmptyState
          title="No ML experiments yet"
          description="A group trains several algorithms on the same dataset, split and seed so that they can be compared with paired tests."
          action={
            <Button asChild size="sm">
              <Link href="/ml/new">
                <Plus /> New experiment group
              </Link>
            </Button>
          }
        />
      }
    />
  );
}

export function EdaSummary({ eda }: { eda: MlEda }) {
  const feats = Array.from(new Set(eda.top_correlations.flatMap((c) => [c.feature_a, c.feature_b]))).slice(0, 8);
  const corr = (a: string, b: string) => (a === b ? 1 : (eda.top_correlations.find((c) => (c.feature_a === a && c.feature_b === b) || (c.feature_a === b && c.feature_b === a))?.pearson ?? null));
  const missing = Object.entries(eda.missing_by_feature ?? {});
  return (
    <div className="space-y-4" data-testid="eda-summary">
      <KeyValue
        columns={4}
        items={[
          { label: "Rows × features", value: <span className="font-mono">{formatNumber(eda.n_rows)} × {eda.n_features}</span> },
          { label: "Numeric / categorical", value: <span className="font-mono">{eda.n_numeric} / {eda.n_categorical}</span> },
          { label: "Missing cells", value: <span className="font-mono">{formatNumber(eda.missing_cells)} ({formatPercent(eda.missing_fraction)})</span> },
          { label: "Duplicate rows", value: <span className="font-mono">{formatNumber(eda.duplicate_rows)}</span> },
        ]}
      />
      {eda.issues?.length ? (
        <Alert tone="warning" title="Data issues reported by the API">
          <ul className="list-disc pl-4">
            {eda.issues.map((i, k) => (
              <li key={k}>{typeof i === "string" ? i : i.message}</li>
            ))}
          </ul>
        </Alert>
      ) : null}
      <div className="grid gap-4 xl:grid-cols-2">
        {eda.class_distribution?.length ? (
          <div>
            <h3 className="mb-2 text-xs font-semibold">Class distribution{eda.imbalance_ratio !== null ? <span className="font-normal text-muted-foreground"> · imbalance ratio {num(eda.imbalance_ratio)}</span> : null}</h3>
            <HBarList ariaLabel="Class distribution" items={eda.class_distribution.map((c) => ({ key: c.label, label: c.label, value: c.count, sub: formatPercent(c.fraction) }))} format={(v) => formatNumber(v)} />
          </div>
        ) : eda.target_stats ? (
          <div>
            <h3 className="mb-2 text-xs font-semibold">Target “{eda.target}”</h3>
            <KeyValue columns={3} items={Object.entries(eda.target_stats).filter(([, v]) => typeof v === "number").slice(0, 9).map(([k, v]) => ({ label: k, value: <span className="font-mono">{num(v as number)}</span> }))} />
          </div>
        ) : (
          <p className="text-xs text-muted-foreground">No target column (clustering dataset).</p>
        )}
        <div>
          <h3 className="mb-2 text-xs font-semibold">Missing values by feature</h3>
          {missing.length ? <MiniTable caption="Missing values" head={["Feature", "Missing"]} align={["left", "right"]} rows={missing.map(([f, n]) => [f, <span key="n" className="font-mono">{n}</span>])} maxHeight /> : <p className="text-xs text-muted-foreground">No missing values.</p>}
        </div>
      </div>
      {feats.length >= 2 ? (
        <div>
          <h3 className="mb-2 text-xs font-semibold">Strongest feature correlations (Pearson){eda.truncated_features ? <span className="font-normal text-muted-foreground"> · {eda.truncated_features} features not analysed</span> : null}</h3>
          <Heatmap ariaLabel="Feature correlations" rows={feats} cols={feats} values={feats.map((a) => feats.map((b) => corr(a, b)))} format={(v) => (v === null || v === undefined ? "–" : v.toFixed(2))} mode="diverging" max={1} />
          <p className="mt-1 text-2xs text-subtle-foreground">Blue = positive, orange = negative; “–” = pair not among the top correlations returned by the API.</p>
        </div>
      ) : null}
      <div>
        <h3 className="mb-2 text-xs font-semibold">Numeric feature statistics</h3>
        <MiniTable
          caption="Numeric feature statistics"
          maxHeight
          empty="No numeric features."
          head={["Feature", "Missing", "Unique", "Mean", "Std", "Min", "Median", "Max", "Skew"]}
          align={["left", "right", "right", "right", "right", "right", "right", "right", "right"]}
          rows={eda.numeric_stats.map((s) => [s.feature, ...[s.missing, s.n_unique, s.mean, s.std, s.min, s.median, s.max, s.skew].map((v, i) => <span key={i} className="font-mono tabular">{num(v)}</span>)])}
        />
      </div>
    </div>
  );
}

function UploadDialog({ projectId, open, onClose }: { projectId: string; open: boolean; onClose: () => void }) {
  const [file, setFile] = React.useState<File | null>(null);
  const [name, setName] = React.useState("");
  const [target, setTarget] = React.useState("");
  const [taskType, setTaskType] = React.useState("");
  const upload = useApiMutation(
    () => {
      const fd = new FormData();
      if (file) fd.append("file", file);
      fd.append("project_id", projectId);
      fd.append("name", name.trim());
      if (target.trim()) fd.append("target", target.trim());
      if (taskType) fd.append("task_type", taskType);
      return api<MlDataset>("/ml/datasets/upload", { method: "POST", body: fd });
    },
    { invalidate: [["ml", "datasets"]], toastError: false, successMessage: (d) => `Dataset “${d.display_name ?? d.name}” uploaded`, onSuccess: onClose },
  );
  const missing = !file ? "Choose a CSV file." : !name.trim() ? "Give the dataset a name." : null;
  return (
    <Dialog open={open} onOpenChange={(o) => (!o ? onClose() : undefined)}>
      <DialogContent>
        <DialogHeader>
          <DialogTitle>Upload a CSV dataset</DialogTitle>
          <DialogDescription>The API validates the file (header, target column, types, size) and reports every issue it finds.</DialogDescription>
        </DialogHeader>
        <DialogBody className="space-y-4">
          <Field label="CSV file" required>
            <Input type="file" accept=".csv,text/csv" onChange={(e) => setFile(e.target.files?.[0] ?? null)} />
          </Field>
          <Field label="Name" required>
            <Input value={name} onChange={(e) => setName(e.target.value)} autoComplete="off" />
          </Field>
          <div className="grid gap-4 sm:grid-cols-2">
            <Field label="Target column" hint="Required unless the task is clustering.">
              <Input value={target} onChange={(e) => setTarget(e.target.value)} className="font-mono" autoComplete="off" />
            </Field>
            <Field label="Task type" hint="Empty = inferred from the target column.">
              <Select value={taskType} onChange={(e) => setTaskType(e.target.value)}>
                <option value="">infer</option>
                <option>classification</option>
                <option>regression</option>
                <option>clustering</option>
              </Select>
            </Field>
          </div>
          <MutationError error={upload.error} />
        </DialogBody>
        <DialogFooter>
          {missing ? <span className="mr-auto text-xs text-muted-foreground">{missing}</span> : null}
          <Button variant="secondary" onClick={onClose}>
            Cancel
          </Button>
          <Button disabled={!!missing || upload.isPending} onClick={() => upload.mutate()}>
            <Upload /> {upload.isPending ? "Uploading…" : "Upload and validate"}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}

function Datasets({ projectId }: { projectId: string }) {
  const q = useMlDatasets(projectId, true);
  const [selected, setSelected] = useQueryParam("dataset");
  const [uploading, setUploading] = React.useState(false);
  const confirm = useConfirm();
  const del = useApiMutation((id: string) => api<void>(`/ml/datasets/custom/${id}`, { method: "DELETE" }), { invalidate: [["ml", "datasets"]], successMessage: "Dataset deleted" });
  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between gap-2">
        <p className="text-sm text-muted-foreground">Bundled reference datasets and CSV files uploaded to this project.</p>
        <Button variant="secondary" onClick={() => setUploading(true)}>
          <Upload /> Upload CSV
        </Button>
      </div>
      <QueryBoundary query={q} isEmpty={(d) => d.items.length === 0} empty={<EmptyState title="No datasets available" />}>
        {(data) => {
          const active = data.items.find((d) => d.id === selected) ?? data.items[0];
          return (
            <div className="grid gap-4 lg:grid-cols-[minmax(0,20rem)_minmax(0,1fr)]">
              <ul className="space-y-2" aria-label="Datasets">
                {data.items.map((d) => (
                  <li key={d.id}>
                    <button type="button" onClick={() => setSelected(d.id)} aria-current={active.id === d.id} className="w-full rounded-lg border border-border bg-surface px-3 py-2.5 text-left shadow-card hover:bg-surface-2 aria-[current=true]:border-accent aria-[current=true]:bg-accent-soft/40">
                      <span className="flex flex-wrap items-center gap-2">
                        <span className="text-sm font-medium">{d.display_name}</span>
                        <Badge variant="outline">{d.task_type}</Badge>
                        {d.kind === "custom" ? <Badge variant="info">uploaded</Badge> : null}
                        {d.is_synthetic ? <SyntheticBadge /> : null}
                      </span>
                      <span className="mt-0.5 block font-mono text-xs text-muted-foreground">
                        {formatNumber(d.n_rows)} rows · {d.n_features} features
                      </span>
                    </button>
                  </li>
                ))}
              </ul>
              <Section
                title={active.display_name}
                description={active.description}
                badges={active.is_synthetic ? <SyntheticBadge /> : null}
                actions={
                  active.kind === "custom" ? (
                    <Button
                      size="sm"
                      variant="destructive-outline"
                      disabled={del.isPending}
                      onClick={async () => {
                        if (await confirm({ title: `Delete dataset “${active.display_name}”?`, description: "Experiments that already ran keep their results.", destructive: true, confirmLabel: "Delete" })) del.mutate(active.id);
                      }}
                    >
                      <Trash2 /> Delete
                    </Button>
                  ) : null
                }
              >
                <KeyValue
                  columns={3}
                  items={[
                    { label: "Source", value: active.source },
                    { label: "Target", value: active.target ? <span className="font-mono">{active.target}</span> : "none" },
                    { label: "Fingerprint", value: <Mono value={active.fingerprint} /> },
                    { label: "Provenance", value: active.provenance ?? "n/a" },
                    { label: "License", value: active.license ?? "n/a" },
                    { label: "Classes", value: active.class_names?.length ? active.class_names.join(", ") : "n/a" },
                  ]}
                />
                {active.eda ? <EdaSummary eda={active.eda} /> : <p className="text-sm text-muted-foreground">n/a — the API returned no EDA summary for this dataset.</p>}
              </Section>
            </div>
          );
        }}
      </QueryBoundary>
      {uploading ? <UploadDialog projectId={projectId} open onClose={() => setUploading(false)} /> : null}
    </div>
  );
}

function Algorithms() {
  const q = useMlAlgorithms();
  return (
    <QueryBoundary query={q}>
      {(data) => (
        <div className="grid gap-4 xl:grid-cols-2">
          {data.items.map((a) => (
            <Section
              key={a.name}
              title={a.display_name}
              description={a.description}
              badges={
                <>
                  <Badge variant="outline">{a.family}</Badge>
                  {a.task_types.map((t) => (
                    <Badge key={t} variant="neutral">{t}</Badge>
                  ))}
                  {a.available ? null : <Badge variant="warning">unavailable</Badge>}
                </>
              }
            >
              {a.available ? null : <Alert tone="warning" title="Not available on this server">{a.unavailable_reason ?? "No reason given."}</Alert>}
              <p className="text-xs text-muted-foreground">
                <span className="font-mono text-foreground">{a.name}</span> · probabilities: {a.supports_probability ? "yes" : "no"} · native importance: {a.native_importance ?? "none"}
                {a.requires ? ` · requires ${a.requires}` : ""}
              </p>
              <MiniTable
                caption={`Hyperparameters of ${a.display_name}`}
                empty="No tunable hyperparameters."
                head={["Hyperparameter", "Type", "Default", "Range / choices", "Default grid", "Description"]}
                rows={a.hyperparameters.map((h) => [
                  <span key="n" className="font-mono font-medium">{h.name}</span>,
                  h.type + (h.nullable ? " | null" : ""),
                  <code key="d" className="font-mono">{JSON.stringify(h.default)}</code>,
                  <span key="r" className="font-mono">{h.choices ? h.choices.map((c) => JSON.stringify(c)).join(", ") : h.low !== null || h.high !== null ? `${h.low ?? "−∞"} … ${h.high ?? "∞"}${h.log ? " (log)" : ""}` : "—"}</span>,
                  <span key="g" className="font-mono">{a.default_search_grid[h.name] ? JSON.stringify(a.default_search_grid[h.name]) : "—"}</span>,
                  <span key="x" className="text-muted-foreground">{h.description}</span>,
                ])}
              />
            </Section>
          ))}
        </div>
      )}
    </QueryBoundary>
  );
}

export function MlPage() {
  const [tab, setTab] = useQueryParam("tab", "groups");
  return (
    <>
      <PageHeader
        title="ML Laboratory"
        description="Train and validate classical models and a PyTorch MLP on tabular data with fixed splits, cross-validation, bootstrap confidence intervals and paired significance tests."
        actions={
          <Button asChild>
            <Link href="/ml/new">
              <Plus /> New experiment group
            </Link>
          </Button>
        }
      />
      <Tabs value={tab} onValueChange={setTab}>
        <TabsList>
          <TabsTrigger value="groups">Experiment groups</TabsTrigger>
          <TabsTrigger value="datasets">Datasets</TabsTrigger>
          <TabsTrigger value="algorithms">Algorithms</TabsTrigger>
        </TabsList>
        <TabsContent value="groups">
          <ProjectScope>{(projectId) => <GroupsTable projectId={projectId} />}</ProjectScope>
        </TabsContent>
        <TabsContent value="datasets">
          <ProjectScope>{(projectId) => <Datasets projectId={projectId} />}</ProjectScope>
        </TabsContent>
        <TabsContent value="algorithms">
          <Algorithms />
        </TabsContent>
      </Tabs>
    </>
  );
}

export { num as mlNum };
export const mlMetric = (v: unknown) => <MetricValue value={typeof v === "number" ? v : null} format="score" />;
