"use client";

import Link from "next/link";
import * as React from "react";

import { DataTable } from "@/components/shared/data-table";
import { MetricValue } from "@/components/shared/metric-value";
import { TimeAgo } from "@/components/shared/misc";
import { PageHeader } from "@/components/shared/page-header";
import { SyntheticBadge } from "@/components/shared/provenance";
import { EmptyState, ErrorState, LoadingState } from "@/components/shared/states";
import { StatusBadge } from "@/components/shared/status-badge";
import { Alert } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { isActiveStatus } from "@/lib/api/hooks";
import { useMlExperiments, useMlGroupComparison, type MlComparison, type MlPairwise } from "@/lib/api/labs/ml";
import { formatDuration, formatPValue, formatScore, formatSigned } from "@/lib/format";
import { ProjectScope } from "@/lib/project";

import { MiniTable, NotesList, Section } from "../labs/common";

const f3 = (v: number | null | undefined) => formatScore(v, 3);
const mono = (v: React.ReactNode) => <span className="font-mono whitespace-nowrap tabular">{v}</span>;

function Ranking({ c }: { c: NonNullable<MlComparison["comparison"]> }) {
  const rows = [...c.rows].sort((a, b) => (a.rank ?? 1e9) - (b.rank ?? 1e9));
  const others = c.metric_names.filter((m) => m !== c.primary_metric);
  const best = (metric: string, key: string) => (c.best[metric] === key ? <span className="font-sans text-2xs font-medium whitespace-nowrap text-success" title={`Best ${metric}`}>★ best</span> : null);
  return (
    <Section title="Ranked metric table" testId="ml-ranking" description={`Test-set metrics, ranked by the primary metric ${c.primary_metric} (${c.higher_is_better[c.primary_metric] === false ? "lower" : "higher"} is better). Brackets: 95% bootstrap CI. “★ best” marks the best value per metric — overlapping intervals mean the ranking is not reliable on its own; see the paired tests below.`}>
      <MiniTable
        caption="Ranked metric table"
        head={["Rank", "Model", `${c.primary_metric} (primary)`, `CV ${c.primary_metric}`, ...others]}
        align={["left", "left", "right", "right", ...others.map(() => "right" as const)]}
        rows={rows.map((r) => {
          const ci = r.confidence_intervals?.[c.primary_metric];
          return [
            mono(r.rank ?? "–"),
            <div key="m">
              <Link href={`/ml/experiments/${r.key}`} className="font-mono font-medium hover:underline">{r.algorithm}</Link>
              <p className="max-w-56 truncate font-mono text-2xs text-subtle-foreground" title={JSON.stringify(r.params)}>{JSON.stringify(r.params)}</p>
            </div>,
            <span key="p" className="flex flex-col items-end whitespace-nowrap">
              <MetricValue align="right" value={r.metrics[c.primary_metric]} ciLow={ci?.[0]} ciHigh={ci?.[1]} reason="Not computed for this model." />
              {best(c.primary_metric, r.key)}
            </span>,
            r.cv_mean?.[c.primary_metric] !== undefined ? mono(`${f3(r.cv_mean[c.primary_metric])} ± ${f3(r.cv_std?.[c.primary_metric])}`) : <span key="cv" className="text-subtle-foreground">n/a</span>,
            ...others.map((m) => (
              <span key={m} className="flex flex-col items-end whitespace-nowrap">
                <MetricValue align="right" value={r.metrics[m]} reason="Not computed for this model." />
                {best(m, r.key)}
              </span>
            )),
          ];
        })}
      />
    </Section>
  );
}

function Pairwise({ c }: { c: NonNullable<MlComparison["comparison"]> }) {
  const name = (key: string) => c.rows.find((r) => r.key === key)?.algorithm ?? key.slice(0, 8);
  const verdict = (p: MlPairwise) => {
    if (!p.same_test_set || p.p_value === null) return <Badge variant="outline">not comparable</Badge>;
    if (!p.significant) return <Badge variant="neutral">no significant difference</Badge>;
    return <Badge variant="success">{p.better ? `${name(p.better)} better` : "significant"}</Badge>;
  };
  return (
    <Section title="Pairwise paired tests" testId="ml-pairwise" description={`Per-sample losses on the shared test set. Primary test: exact McNemar for classification, paired permutation for regression; p-values are Holm-adjusted across all pairs (α = ${c.alpha}). The CV t-test is the corrected resampled t-test over shared folds.`}>
      <MiniTable
        caption="Pairwise paired tests"
        maxHeight
        empty="Fewer than two comparable experiments."
        head={["A vs B", "Mean loss A / B", "Δ loss (B − A) [95% CI]", "Test", "p", "p (Holm)", "Verdict", "CV t-test p", "Notes"]}
        align={["left", "right", "right", "left", "right", "right", "left", "right", "left"]}
        rows={c.pairwise.map((p) => [
          <span key="n" className="font-mono font-medium whitespace-nowrap">{name(p.a)} vs {name(p.b)}</span>,
          p.test_set ? mono(`${f3(p.test_set.mean_loss_a)} / ${f3(p.test_set.mean_loss_b)}`) : <span key="l" className="text-subtle-foreground">n/a</span>,
          p.test_set ? mono(`${formatSigned(p.test_set.mean_delta)} [${f3(p.test_set.ci_low)}, ${f3(p.test_set.ci_high)}]`) : <span key="d" className="text-subtle-foreground">n/a</span>,
          <span key="t" className="whitespace-nowrap">
            {p.primary_test ?? "n/a"}
            {p.test_set?.mcnemar ? <span className="block text-2xs text-subtle-foreground">only A / only B correct: {p.test_set.mcnemar.only_a_correct} / {p.test_set.mcnemar.only_b_correct}</span> : null}
          </span>,
          mono(formatPValue(p.p_value)),
          mono(formatPValue(p.p_value_holm)),
          verdict(p),
          p.cv_ttest?.p_value !== null && p.cv_ttest?.p_value !== undefined ? mono(formatPValue(p.cv_ttest.p_value)) : <span key="cv" className="text-subtle-foreground">n/a{p.cv_ttest?.reason ? ` — ${p.cv_ttest.reason}` : !p.same_cv_folds ? " — different CV folds" : ""}</span>,
          <span key="x" className="text-muted-foreground">{[!p.same_test_set ? "Different test sets: not comparable." : null, ...p.notes].filter(Boolean).join(" ") || "—"}</span>,
        ])}
      />
    </Section>
  );
}

function Group({ projectId, groupId }: { projectId: string; groupId: string }) {
  const list = useMlExperiments(projectId, { group_id: groupId, limit: 100, offset: 0 });
  const items = list.data?.items ?? [];
  const anyActive = items.some((e) => isActiveStatus(e.status));
  const finished = items.filter((e) => e.status === "COMPLETED").length;
  const cmp = useMlGroupComparison(groupId, !!list.data && !anyActive && finished >= 1);
  const first = items[0];
  return (
    <div className="space-y-5">
      <PageHeader
        className="mb-0"
        title={first ? first.name.split("/")[0] : "Experiment group"}
        breadcrumbs={[{ label: "ML Laboratory", href: "/ml" }, { label: "Experiment group" }]}
        badges={first ? (<><Badge variant="outline">{first.task_type}</Badge>{first.dataset_is_synthetic ? <SyntheticBadge /> : null}</>) : null}
        description={first ? <>Dataset <span className="font-mono text-foreground">{first.dataset_name}</span> · seed {first.seed} · {items.length} experiment(s) sharing the same split and folds</> : undefined}
      />
      <DataTable
        caption="Experiments of the group"
        columns={[
          { id: "algo", header: "Experiment", cell: (e) => <Link href={`/ml/experiments/${e.id}`} className="font-mono font-medium hover:text-accent-text hover:underline">{e.algorithm}</Link> },
          { id: "status", header: "Status", cell: (e) => (<div><StatusBadge status={e.status} />{e.error ? <p className="mt-1 max-w-sm truncate text-xs text-danger" title={e.error}>{e.error}</p> : null}</div>) },
          { id: "metric", header: "Primary metric (test)", align: "right", cell: (e) => (<span className="inline-flex items-baseline gap-2"><span className="text-xs text-muted-foreground">{e.primary_metric ?? ""}</span><MetricValue align="right" value={e.primary_metric ? (e.metrics[`test_${e.primary_metric}`] ?? e.metrics[e.primary_metric]) : null} reason={e.status === "COMPLETED" ? "The metric could not be computed." : "No result: the experiment has not completed."} /></span>) },
          { id: "dur", header: "Duration", align: "right", cell: (e) => <span className="font-mono text-xs tabular">{formatDuration(e.started_at, e.finished_at)}</span> },
          { id: "created", header: "Created", align: "right", cell: (e) => <TimeAgo value={e.created_at} className="text-xs text-muted-foreground" /> },
        ]}
        rows={list.data?.items}
        rowKey={(e) => e.id}
        isLoading={list.isPending}
        error={list.error}
        onRetry={() => void list.refetch()}
        empty={<EmptyState compact title="This group has no experiments" description="It may have been deleted." />}
      />
      {anyActive ? (
        <Alert tone="info" title="Experiments are still running">The comparison is computed when every experiment of the group has finished.</Alert>
      ) : list.data && finished === 0 ? (
        <Alert tone="warning" title="Nothing to compare">No experiment of this group completed.</Alert>
      ) : cmp.error ? (
        <ErrorState error={cmp.error} onRetry={() => void cmp.refetch()} title="The comparison could not be computed" />
      ) : !cmp.data ? (
        <LoadingState variant="table" />
      ) : (
        <div className="space-y-5" data-testid="ml-comparison">
          {cmp.data.excluded?.length ? (
            <Alert tone="warning" title={`${cmp.data.excluded.length} experiment(s) excluded from the comparison`}>
              <ul className="list-disc pl-4">
                {cmp.data.excluded.map((x, i) => (
                  <li key={i}>{String(x.name ?? x.id ?? "experiment")}: {String(x.reason ?? "no reason given")}</li>
                ))}
              </ul>
            </Alert>
          ) : null}
          {cmp.data.comparison ? (
            <>
              <NotesList notes={cmp.data.comparison.notes} title="How to read this comparison" tone="info" />
              <Ranking c={cmp.data.comparison} />
              {cmp.data.comparison.task_type === "clustering" ? <Alert tone="neutral" title="No paired tests for clustering">Clustering has no per-sample loss on a held-out set, so models are only ranked by internal indices.</Alert> : <Pairwise c={cmp.data.comparison} />}
            </>
          ) : (
            <Alert tone="neutral" title="No comparison available">The API returned no comparable experiments for this group.</Alert>
          )}
        </div>
      )}
    </div>
  );
}

export function MlGroupPage({ id }: { id: string }) {
  return <ProjectScope>{(projectId) => <Group projectId={projectId} groupId={id} />}</ProjectScope>;
}
