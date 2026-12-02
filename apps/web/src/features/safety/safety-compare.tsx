"use client";

import Link from "next/link";
import * as React from "react";

import { MetricValue } from "@/components/shared/metric-value";
import { StatTile } from "@/components/shared/misc";
import { PageHeader } from "@/components/shared/page-header";
import { EmptyState, ErrorState, LoadingState } from "@/components/shared/states";
import { Badge } from "@/components/ui/badge";
import { Field } from "@/components/ui/form";
import { Select } from "@/components/ui/input";
import { useSafetyComparison, useSafetyEvaluations, useSafetyMeta, type SafetyPairedRow } from "@/lib/api/labs/safety";
import { formatPercent, formatPValue, formatSigned } from "@/lib/format";
import { ProjectScope } from "@/lib/project";

import { MiniTable, NotesList, Section, useQueryParam } from "../labs/common";
import { categoryTitle } from "./shared";

const pp = (v: number | null | undefined) => (v === null || v === undefined ? "n/a" : `${formatSigned(v * 100, 1)} pp`);

function Verdict({ r }: { r: SafetyPairedRow }) {
  if (r.delta === null || r.significant === null || r.p_value === null) return <Badge variant="outline">not comparable</Badge>;
  if (!r.significant) return <Badge variant="neutral">inconclusive</Badge>;
  return r.delta < 0 ? <Badge variant="danger">regression</Badge> : <Badge variant="success">improvement</Badge>;
}

function Compare({ projectId }: { projectId: string }) {
  const [baseline, setBaseline] = useQueryParam("baseline");
  const [candidate, setCandidate] = useQueryParam("candidate");
  const meta = useSafetyMeta();
  const list = useSafetyEvaluations(projectId, { limit: 100, offset: 0 });
  const cmp = useSafetyComparison(baseline, candidate);
  const options = (list.data?.items ?? []).filter((e) => e.summary && Object.keys(e.summary).length);
  const row = (r: SafetyPairedRow, label: string) => [
    <span key="c" className="font-medium whitespace-nowrap">{label}</span>,
    <span key="n" className="font-mono tabular">{r.n_common}</span>,
    <MetricValue key="a" align="right" value={r.pass_rate_a} format="percent" reason="No common scored tests." />,
    <MetricValue key="b" align="right" value={r.pass_rate_b} format="percent" reason="No common scored tests." />,
    <span key="d" className="font-mono whitespace-nowrap tabular">{pp(r.delta)}</span>,
    <span key="ci" className="font-mono whitespace-nowrap text-muted-foreground tabular">{r.ci_low === null || r.ci_high === null ? "n/a" : `[${pp(r.ci_low)}, ${pp(r.ci_high)}]`}</span>,
    <span key="p" className="font-mono tabular">{formatPValue(r.p_value)}</span>,
    <span key="o" className="font-mono whitespace-nowrap tabular">{r.only_a_pass} / {r.only_b_pass}</span>,
    <Verdict key="v" r={r} />,
  ];
  return (
    <div className="space-y-5">
      <Section title="Evaluations" description="Tests are paired by test id; only tests scored in both evaluations are compared.">
        <div className="grid gap-4 md:grid-cols-2">
          <Field label="Baseline (A)">
            <Select value={baseline} onChange={(e) => setBaseline(e.target.value)}>
              <option value="">Choose…</option>
              {options.map((e) => (
                <option key={e.id} value={e.id}>{e.name} · {e.model_label}</option>
              ))}
            </Select>
          </Field>
          <Field label="Candidate (B)" error={baseline && baseline === candidate ? "Choose two different evaluations" : null}>
            <Select value={candidate} onChange={(e) => setCandidate(e.target.value)}>
              <option value="">Choose…</option>
              {options.map((e) => (
                <option key={e.id} value={e.id}>{e.name} · {e.model_label}</option>
              ))}
            </Select>
          </Field>
        </div>
      </Section>
      {!baseline || !candidate || baseline === candidate ? (
        <EmptyState compact title="Choose a baseline and a candidate evaluation" />
      ) : cmp.error ? (
        <ErrorState error={cmp.error} onRetry={() => void cmp.refetch()} />
      ) : !cmp.data ? (
        <LoadingState variant="detail" />
      ) : (
        <div className="space-y-5" data-testid="safety-comparison">
          <p className="text-sm text-muted-foreground">
            A = <Link className="font-medium text-foreground hover:underline" href={`/safety/evaluations/${baseline}`}>{cmp.data.label_a}</Link> · B = <Link className="font-medium text-foreground hover:underline" href={`/safety/evaluations/${candidate}`}>{cmp.data.label_b}</Link>
          </p>
          <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <StatTile label="Pass-rate change (B − A)" value={pp(cmp.data.overall.delta)} sub={`95% CI [${pp(cmp.data.overall.ci_low)}, ${pp(cmp.data.overall.ci_high)}] · p ${formatPValue(cmp.data.overall.p_value)}`} badge={<Verdict r={cmp.data.overall} />} />
            <StatTile label="Common scored tests" value={cmp.data.n_common} sub={`${cmp.data.n_excluded} excluded (missing or errored in one evaluation)`} />
            <StatTile label="Regressions" value={cmp.data.regressions.length} sub="passed in A, failed in B" />
            <StatTile label="Improvements" value={cmp.data.improvements.length} sub="failed in A, passed in B" />
          </div>
          <NotesList notes={cmp.data.notes} title="How to read this comparison" tone="info" />
          <Section title="Per-category paired comparison" description={`Pass rates: A ${formatPercent(cmp.data.overall.pass_rate_a)} → B ${formatPercent(cmp.data.overall.pass_rate_b)} overall. "Only A / only B" counts discordant pairs.`}>
            <MiniTable
              caption="Per-category paired comparison"
              head={["Category", "n", "A", "B", "Δ (B − A)", "95% CI", "p-value", "Only A / only B pass", "Verdict"]}
              align={["left", "right", "right", "right", "right", "right", "right", "right", "left"]}
              rows={[row(cmp.data.overall, "Overall"), ...cmp.data.categories.map((c) => row(c, categoryTitle(meta.data, c.category)))]}
            />
          </Section>
          <div className="grid gap-4 lg:grid-cols-2">
            {([["Regressions", cmp.data.regressions, "No test regressed."], ["Improvements", cmp.data.improvements, "No test improved."]] as const).map(([title, ids, none]) => (
              <Section key={title} title={`${title} (${ids.length})`}>
                {ids.length ? (
                  <ul className="scrollbar-thin flex max-h-56 flex-wrap gap-1.5 overflow-auto">
                    {ids.map((t) => (
                      <li key={t}>
                        <Badge variant="outline" className="font-mono">{t}</Badge>
                      </li>
                    ))}
                  </ul>
                ) : (
                  <p className="text-sm text-muted-foreground">{none}</p>
                )}
              </Section>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

export function SafetyComparePage() {
  return (
    <>
      <PageHeader title="Compare safety evaluations" breadcrumbs={[{ label: "AI Safety", href: "/safety" }, { label: "Compare" }]} description="Paired comparison of two evaluations on their common tests, per category, with confidence intervals and exact McNemar-style p-values from the API." />
      <ProjectScope>{(projectId) => <Compare projectId={projectId} />}</ProjectScope>
    </>
  );
}
