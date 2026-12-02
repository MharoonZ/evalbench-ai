"use client";

import { ArrowRight, Search } from "lucide-react";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import * as React from "react";

import { SegmentedBar, seriesColor } from "@/components/charts";
import { FilterField } from "@/components/shared/data-table";
import { MetricValue } from "@/components/shared/metric-value";
import { Pagination, TextBlock } from "@/components/shared/misc";
import { PageHeader } from "@/components/shared/page-header";
import { MetricKindBadge } from "@/components/shared/provenance";
import { EmptyState, ErrorState, LoadingState } from "@/components/shared/states";
import { StatusBadge } from "@/components/shared/status-badge";
import { Alert } from "@/components/ui/alert";
import { Badge, type BadgeVariant } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input, Select } from "@/components/ui/input";
import { Tooltip } from "@/components/ui/tooltip";
import { useCompareModels, useCompareRuns, useRun, useRuns, useScorers } from "@/lib/api/hooks";
import type { ComparedSample, Comparison, MetricComparison, Run } from "@/lib/api/types";
import { formatPValue, formatSigned } from "@/lib/format";
import { ProjectScope } from "@/lib/project";
import { cn } from "@/lib/utils";

const COLOR_A = seriesColor(0);
const COLOR_B = seriesColor(1);

const OUTCOMES: { key: string; label: (a: string, b: string) => string; color: string }[] = [
  { key: "both_pass", label: () => "Both pass", color: "var(--success-solid)" },
  { key: "only_a", label: (a) => `Only A passes (${a})`, color: COLOR_A },
  { key: "only_b", label: (_a, b) => `Only B passes (${b})`, color: COLOR_B },
  { key: "both_fail", label: () => "Both fail", color: "var(--danger-solid)" },
  { key: "incomparable", label: () => "Incomparable (failed or unscored on one side)", color: "var(--chart-axis)" },
];

function verdictBadge(verdict: string, higherIsBetter: boolean): { label: string; variant: BadgeVariant; hint: string } {
  const dir = higherIsBetter ? "higher is better" : "lower is better";
  switch (verdict) {
    case "a_better":
      return { label: "A better", variant: "info", hint: `Statistically significant difference in favour of A (${dir}).` };
    case "b_better":
      return { label: "B better", variant: "info", hint: `Statistically significant difference in favour of B (${dir}).` };
    case "no_significant_difference":
      return { label: "No significant difference", variant: "neutral", hint: "The 95% confidence interval of the paired difference includes 0." };
    case "insufficient_data":
      return { label: "Insufficient data", variant: "warning", hint: "Too few paired samples with values on both sides." };
    default:
      return { label: verdict.replace(/_/g, " "), variant: "outline", hint: "Verdict reported by the API." };
  }
}

/** Forest plot of the paired mean difference (B − A) with its 95% CI, one row per metric. */
function DeltaPlot({ metrics }: { metrics: MetricComparison[] }) {
  const rows = metrics.filter((m) => m.comparison && m.comparison.mean_delta !== null);
  if (rows.length === 0) return null;
  const extent = Math.max(0.05, ...rows.flatMap((m) => [Math.abs(m.comparison?.ci_low ?? 0), Math.abs(m.comparison?.ci_high ?? 0), Math.abs(m.comparison?.mean_delta ?? 0)]));
  const max = Math.ceil(extent * 10) / 10;
  const x = (v: number) => 50 + (v / max) * 46; // percent
  return (
    <div role="img" aria-label={`Paired mean difference B minus A with 95% confidence interval for ${rows.length} metrics`} className="space-y-1.5">
      <div className="grid grid-cols-[minmax(0,11rem)_minmax(0,1fr)] items-center gap-3 text-2xs text-subtle-foreground">
        <span />
        <div className="relative h-4 font-mono tabular">
          <span className="absolute -translate-x-1/2" style={{ left: `${x(-max)}%` }}>−{max.toFixed(1)}</span>
          <span className="absolute -translate-x-1/2" style={{ left: "50%" }}>0</span>
          <span className="absolute -translate-x-1/2" style={{ left: `${x(max)}%` }}>+{max.toFixed(1)}</span>
        </div>
      </div>
      {rows.map((m) => {
        const c = m.comparison!;
        const lo = c.ci_low ?? c.mean_delta!;
        const hi = c.ci_high ?? c.mean_delta!;
        return (
          <Tooltip key={m.metric} content={`${m.metric}: Δ ${formatSigned(c.mean_delta)} [${formatSigned(c.ci_low)}, ${formatSigned(c.ci_high)}], p ${formatPValue(c.p_value)}, n=${c.n_pairs}`}>
            <div tabIndex={0} className="grid grid-cols-[minmax(0,11rem)_minmax(0,1fr)] items-center gap-3 rounded-sm">
              <code className="truncate font-mono text-xs">{m.metric}</code>
              <div className="relative h-5">
                <span className="absolute top-0 bottom-0 w-px bg-[var(--chart-axis)]" style={{ left: "50%" }} />
                <span className="absolute top-1/2 h-0.5 -translate-y-1/2 rounded-full bg-[var(--chart-ink-2)]" style={{ left: `${x(lo)}%`, width: `${Math.max(0.3, x(hi) - x(lo))}%` }} />
                <span className="absolute top-1/2 size-2.5 -translate-x-1/2 -translate-y-1/2 rounded-full ring-2 ring-[var(--surface)]" style={{ left: `${x(c.mean_delta!)}%`, background: c.significant ? "var(--chart-ink)" : "var(--chart-ink-2)" }} />
              </div>
            </div>
          </Tooltip>
        );
      })}
      <p className="pt-1 text-2xs text-muted-foreground">
        Dot: mean of paired differences (B − A). Line: 95% bootstrap CI. Left of 0 = A scored higher, right = B scored higher. Dark dots are statistically significant.
      </p>
    </div>
  );
}

function StatsTable({ cmp }: { cmp: Comparison }) {
  const scorers = useScorers();
  const kind = (metric: string) => scorers.data?.find((s) => s.name === metric)?.kind ?? (metric.startsWith("judge_") ? "model_based" : undefined);
  return (
    <div className="scrollbar-thin overflow-x-auto">
      <table className="w-full text-sm" data-testid="compare-stats">
        <caption className="sr-only">Paired statistics per metric</caption>
        <thead>
          <tr className="border-y border-border bg-surface-2/50 text-left text-2xs font-semibold tracking-wide whitespace-nowrap text-muted-foreground uppercase">
            <th scope="col" className="px-3 py-2">Metric</th>
            <th scope="col" className="px-3 py-2">Verdict</th>
            <th scope="col" className="px-3 py-2 text-right">Mean A</th>
            <th scope="col" className="px-3 py-2 text-right">Mean B</th>
            <th scope="col" className="px-3 py-2 text-right">Δ (B − A)</th>
            <th scope="col" className="px-3 py-2 text-right">95% CI of Δ</th>
            <th scope="col" className="px-3 py-2 text-right">p-value</th>
            <th scope="col" className="px-3 py-2 text-right">Pairs</th>
            <th scope="col" className="px-3 py-2 text-right">Wins A / B / ties</th>
            <th scope="col" className="px-3 py-2">McNemar</th>
          </tr>
        </thead>
        <tbody>
          {cmp.metrics.map((m) => {
            const c = m.comparison;
            const v = verdictBadge(m.verdict, m.higher_is_better);
            const na = "No paired samples with a value on both sides for this metric.";
            return (
              <tr key={m.metric} className="border-b border-border align-top last:border-0" data-metric={m.metric}>
                <th scope="row" className="px-3 py-2 text-left font-normal">
                  <span className="flex flex-wrap items-center gap-1.5">
                    <code className="font-mono text-xs font-medium">{m.metric}</code>
                    <MetricKindBadge kind={kind(m.metric)} compact />
                    {!m.higher_is_better ? <Badge variant="outline">lower is better</Badge> : null}
                  </span>
                </th>
                <td className="px-3 py-2">
                  <Tooltip content={v.hint}>
                    <Badge variant={v.variant} tabIndex={0} data-verdict={m.verdict}>
                      {v.label}
                    </Badge>
                  </Tooltip>
                </td>
                <td className="px-3 py-2 text-right"><MetricValue value={c?.mean_a} reason={na} align="right" /></td>
                <td className="px-3 py-2 text-right"><MetricValue value={c?.mean_b} reason={na} align="right" /></td>
                <td className="px-3 py-2 text-right font-mono tabular">{c && c.mean_delta !== null ? <span className={cn(c.significant && "font-semibold")}>{formatSigned(c.mean_delta)}</span> : <MetricValue value={null} reason={na} />}</td>
                <td className="px-3 py-2 text-right font-mono text-xs whitespace-nowrap tabular">{c && c.ci_low !== null && c.ci_high !== null ? `[${formatSigned(c.ci_low)}, ${formatSigned(c.ci_high)}]` : <MetricValue value={null} reason={na} />}</td>
                <td className="px-3 py-2 text-right font-mono text-xs tabular">
                  {c && c.p_value !== null ? (
                    <Tooltip content={`Test: ${c.test.replace(/_/g, " ")}`}>
                      <span tabIndex={0}>{formatPValue(c.p_value)}</span>
                    </Tooltip>
                  ) : (
                    <MetricValue value={null} reason={na} />
                  )}
                </td>
                <td className="px-3 py-2 text-right font-mono text-xs tabular">{c?.n_pairs ?? 0}</td>
                <td className="px-3 py-2 text-right font-mono text-xs whitespace-nowrap tabular">{c ? `${c.wins_a} / ${c.wins_b} / ${c.ties}` : "n/a"}</td>
                <td className="px-3 py-2 text-xs">
                  {m.mcnemar ? (
                    <span className="font-mono whitespace-nowrap tabular" title="McNemar's exact test on pass/fail discordant pairs">
                      A only {m.mcnemar.only_a_correct} · B only {m.mcnemar.only_b_correct} · p {formatPValue(m.mcnemar.p_value)}
                    </span>
                  ) : (
                    <span className="text-subtle-foreground" title="McNemar's test applies to binary (pass/fail) metrics only">not applicable</span>
                  )}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

const SAMPLES_PAGE = 10;

function SampleBrowser({ cmp }: { cmp: Comparison }) {
  const [outcome, setOutcome] = React.useState("");
  const [search, setSearch] = React.useState("");
  const [offset, setOffset] = React.useState(0);
  const metrics = cmp.metrics.map((m) => m.metric);
  const filtered = cmp.samples.filter((s) => (!outcome || s.outcome === outcome) && (!search || s.sample_id.toLowerCase().includes(search.toLowerCase()) || (s.output_a ?? "").toLowerCase().includes(search.toLowerCase()) || (s.output_b ?? "").toLowerCase().includes(search.toLowerCase())));
  const page = filtered.slice(offset, offset + SAMPLES_PAGE);
  const outcomeLabel = (k: string) => OUTCOMES.find((o) => o.key === k)?.label(cmp.label_a, cmp.label_b) ?? k;
  const cell = (s: ComparedSample, side: 0 | 1) => {
    const status = side === 0 ? s.status_a : s.status_b;
    const output = side === 0 ? s.output_a : s.output_b;
    return (
      <div className="min-w-0 space-y-2">
        <div className="flex items-center gap-2">
          <span aria-hidden className="size-2 rounded-[2px]" style={{ background: side === 0 ? COLOR_A : COLOR_B }} />
          <span className="text-xs font-semibold">{side === 0 ? "A" : "B"}</span>
          <span className="truncate font-mono text-xs text-muted-foreground">{side === 0 ? cmp.label_a : cmp.label_b}</span>
          {status && status !== "COMPLETED" ? <StatusBadge status={status} /> : null}
          {status === null ? <Badge variant="neutral">no result</Badge> : null}
        </div>
        <TextBlock empty={status === "COMPLETED" ? "empty output" : "no output"} className="max-h-48">{output}</TextBlock>
      </div>
    );
  };
  return (
    <Card data-testid="compare-samples">
      <CardHeader>
        <div>
          <CardTitle>Side-by-side samples</CardTitle>
          <CardDescription>Outputs of A and B for the same sample, with per-metric values. Filter by outcome to find where the models differ.</CardDescription>
        </div>
      </CardHeader>
      <div className="flex flex-wrap items-end gap-2 border-y border-border px-4 py-2.5">
        <FilterField label="Outcome">
          <Select value={outcome} onChange={(e) => { setOutcome(e.target.value); setOffset(0); }} className="min-w-64" data-testid="outcome-filter">
            <option value="">All outcomes ({cmp.samples.length})</option>
            {Object.entries(cmp.outcomes).map(([k, n]) => (
              <option key={k} value={k}>
                {outcomeLabel(k)} ({n})
              </option>
            ))}
          </Select>
        </FilterField>
        <FilterField label="Search" className="min-w-52 flex-1 sm:max-w-xs">
          <div className="relative">
            <Search className="pointer-events-none absolute top-2 left-2 size-4 text-subtle-foreground" aria-hidden />
            <Input value={search} onChange={(e) => { setSearch(e.target.value); setOffset(0); }} placeholder="sample id or output text" className="pl-8" aria-label="Search compared samples" />
          </div>
        </FilterField>
      </div>
      {cmp.samples.length === 0 ? (
        <EmptyState compact title="No per-sample data" description="The API returned no paired samples for this comparison." />
      ) : page.length === 0 ? (
        <EmptyState compact title="No samples match these filters" />
      ) : (
        <ul className="divide-y divide-border">
          {page.map((s) => (
            <li key={s.sample_id} className="space-y-3 px-4 py-3" data-outcome={s.outcome}>
              <div className="flex flex-wrap items-center gap-2">
                <code className="font-mono text-sm font-medium">{s.sample_id}</code>
                <Badge variant={s.outcome === "both_pass" ? "success" : s.outcome === "both_fail" ? "danger" : s.outcome === "incomparable" ? "neutral" : "info"}>{outcomeLabel(s.outcome)}</Badge>
              </div>
              <div className="grid gap-4 md:grid-cols-2">
                {cell(s, 0)}
                {cell(s, 1)}
              </div>
              <div className="scrollbar-thin overflow-x-auto">
                <table className="text-xs">
                  <thead>
                    <tr className="text-left text-subtle-foreground">
                      <th scope="col" className="pr-4 pb-1 font-medium">Metric</th>
                      <th scope="col" className="pr-4 pb-1 text-right font-medium">A</th>
                      <th scope="col" className="pr-4 pb-1 text-right font-medium">B</th>
                      <th scope="col" className="pb-1 text-right font-medium">Δ (B − A)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {metrics.map((k) => {
                      const [a, b] = s.values[k] ?? [null, null];
                      const why = "No value on this side: the cell failed or the metric was unsupported / missing data for this sample.";
                      return (
                        <tr key={k}>
                          <th scope="row" className="py-0.5 pr-4 text-left font-mono font-normal text-muted-foreground">{k}</th>
                          <td className="py-0.5 pr-4 text-right"><MetricValue value={a} reason={why} /></td>
                          <td className="py-0.5 pr-4 text-right"><MetricValue value={b} reason={why} /></td>
                          <td className="py-0.5 text-right font-mono tabular">{a !== null && b !== null && a !== undefined && b !== undefined ? formatSigned(b - a) : <span className="text-subtle-foreground">n/a</span>}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </li>
          ))}
        </ul>
      )}
      {filtered.length > 0 ? <Pagination total={filtered.length} limit={SAMPLES_PAGE} offset={offset} onChange={setOffset} noun="samples" className="border-t border-border" /> : null}
    </Card>
  );
}

function ComparisonView({ cmp, mock, links }: { cmp: Comparison; mock: boolean; links?: React.ReactNode }) {
  const total = Object.values(cmp.outcomes).reduce((n, v) => n + v, 0);
  return (
    <div className="space-y-5" data-testid="comparison">
      {mock ? (
        <Alert tone="warning" title="Mock models">
          This comparison involves mock models; differences demonstrate the statistics pipeline, not real model quality.
        </Alert>
      ) : null}
      <Card>
        <CardContent className="flex flex-wrap items-center gap-x-6 gap-y-3 pt-4">
          <div className="flex items-center gap-2">
            <span aria-hidden className="size-3 rounded-[3px]" style={{ background: COLOR_A }} />
            <span className="text-xs font-semibold">A</span>
            <code className="font-mono text-sm" data-testid="label-a">{cmp.label_a}</code>
          </div>
          <ArrowRight className="size-4 text-muted-foreground" aria-hidden />
          <div className="flex items-center gap-2">
            <span aria-hidden className="size-3 rounded-[3px]" style={{ background: COLOR_B }} />
            <span className="text-xs font-semibold">B</span>
            <code className="font-mono text-sm" data-testid="label-b">{cmp.label_b}</code>
          </div>
          <span className="text-sm text-muted-foreground">
            <span className="font-mono tabular">{cmp.n_common}</span> shared samples
            {cmp.n_only_a || cmp.n_only_b ? (
              <>
                {" "}· only in A: <span className="font-mono tabular">{cmp.n_only_a}</span> · only in B: <span className="font-mono tabular">{cmp.n_only_b}</span>
              </>
            ) : null}
          </span>
          <div className="ml-auto flex gap-2">{links}</div>
        </CardContent>
      </Card>

      <Card className="overflow-hidden">
        <CardHeader>
          <div>
            <CardTitle>Paired statistics</CardTitle>
            <CardDescription>Computed on samples where both sides have a value. Δ is always B − A; “better” accounts for the metric&apos;s direction.</CardDescription>
          </div>
        </CardHeader>
        {cmp.metrics.length === 0 ? <EmptyState compact title="No metrics to compare" /> : <StatsTable cmp={cmp} />}
      </Card>

      <div className="grid gap-4 xl:grid-cols-2">
        <Card>
          <CardHeader>
            <div>
              <CardTitle>Difference per metric</CardTitle>
              <CardDescription>Paired mean difference with its confidence interval.</CardDescription>
            </div>
          </CardHeader>
          <CardContent>{cmp.metrics.some((m) => m.comparison?.mean_delta !== null && m.comparison) ? <DeltaPlot metrics={cmp.metrics} /> : <p className="text-sm text-muted-foreground">No paired differences could be computed.</p>}</CardContent>
        </Card>
        <Card data-testid="outcome-breakdown">
          <CardHeader>
            <div>
              <CardTitle>Outcome breakdown</CardTitle>
              <CardDescription>Pass / fail of the same sample under A and B ({total} samples).</CardDescription>
            </div>
          </CardHeader>
          <CardContent className="space-y-4">
            <SegmentedBar ariaLabel="Samples by paired outcome" segments={OUTCOMES.filter((o) => o.key in cmp.outcomes || o.key !== "incomparable").map((o) => ({ key: o.key, label: o.label(cmp.label_a, cmp.label_b), value: cmp.outcomes[o.key] ?? 0, color: o.color }))} />
            {cmp.notes.length ? (
              <div>
                <p className="mb-1 text-2xs font-medium tracking-wide text-subtle-foreground uppercase">Notes from the comparison</p>
                <ul className="list-disc space-y-0.5 pl-4 text-xs text-muted-foreground" data-testid="compare-notes">
                  {cmp.notes.map((n, i) => (
                    <li key={i}>{n}</li>
                  ))}
                </ul>
              </div>
            ) : null}
          </CardContent>
        </Card>
      </div>

      <SampleBrowser cmp={cmp} />
    </div>
  );
}

function runLabel(r: Run): string {
  return `${r.name} · ${r.id.slice(0, 8)}`;
}

function ModelsMode({ projectId, initialRun, initialA, initialB }: { projectId: string; initialRun: string; initialA: string; initialB: string }) {
  const runs = useRuns(projectId, { limit: 100, offset: 0 });
  const [runId, setRunId] = React.useState(initialRun);
  const [pickedA, setA] = React.useState(initialA);
  const [pickedB, setB] = React.useState(initialB);
  const run = useRun(runId);
  const labels = React.useMemo(() => (run.data?.run_models ?? []).map((m) => m.label), [run.data]);
  // the user's picks, falling back to the first two models of the run when a pick is missing or invalid
  const a = labels.includes(pickedA) ? pickedA : (labels[0] ?? "");
  const b = labels.includes(pickedB) && pickedB !== a ? pickedB : (labels.find((l) => l !== a) ?? "");
  const eligible = (runs.data?.items ?? []).filter((r) => Object.keys(r.summary?.models ?? {}).length >= 2);
  const ready = !!runId && !!a && !!b && a !== b && labels.includes(a) && labels.includes(b);
  const cmp = useCompareModels(ready ? runId : "", a, b);
  return (
    <div className="space-y-5">
      <Card>
        <CardContent className="flex flex-wrap items-end gap-3 pt-4">
          <FilterField label="Run" className="min-w-64 flex-1">
            <Select value={runId} onChange={(e) => setRunId(e.target.value)} data-testid="compare-run">
              <option value="">Select a run with at least two models…</option>
              {run.data && !eligible.some((r) => r.id === run.data?.id) ? <option value={run.data.id}>{runLabel(run.data)}</option> : null}
              {eligible.map((r) => (
                <option key={r.id} value={r.id}>
                  {runLabel(r)}
                </option>
              ))}
            </Select>
          </FilterField>
          <FilterField label="Model A">
            <Select value={a} onChange={(e) => setA(e.target.value)} className="min-w-44" disabled={labels.length < 2} data-testid="compare-model-a">
              {labels.length < 2 ? <option value="">—</option> : null}
              {labels.map((l) => (
                <option key={l} value={l} disabled={l === b}>
                  {l}
                </option>
              ))}
            </Select>
          </FilterField>
          <FilterField label="Model B">
            <Select value={b} onChange={(e) => setB(e.target.value)} className="min-w-44" disabled={labels.length < 2} data-testid="compare-model-b">
              {labels.length < 2 ? <option value="">—</option> : null}
              {labels.map((l) => (
                <option key={l} value={l} disabled={l === a}>
                  {l}
                </option>
              ))}
            </Select>
          </FilterField>
          <Button
            variant="secondary"
            disabled={!ready}
            title="Swap A and B"
            onClick={() => {
              setA(b);
              setB(a);
            }}
          >
            Swap A ↔ B
          </Button>
        </CardContent>
      </Card>
      {!runId ? (
        <Card>
          <EmptyState title="Choose a run" description={runs.data && eligible.length === 0 ? "No run in this project evaluated two or more models. Use “Baseline vs candidate runs” to compare single-model runs." : "Pick a run that evaluated two or more models to compare them on identical samples."} />
        </Card>
      ) : run.isError ? (
        <ErrorState error={run.error} onRetry={() => void run.refetch()} />
      ) : run.data && labels.length < 2 ? (
        <Card>
          <EmptyState title="This run has only one model" description="Choose another run, or compare two runs with “Baseline vs candidate runs”." />
        </Card>
      ) : cmp.isError ? (
        <ErrorState error={cmp.error} onRetry={() => void cmp.refetch()} />
      ) : !cmp.data ? (
        <LoadingState variant="detail" />
      ) : (
        <ComparisonView cmp={cmp.data} mock={!!run.data?.is_mock} links={<Button asChild variant="secondary" size="sm"><Link href={`/runs/${runId}`}>Open run</Link></Button>} />
      )}
    </div>
  );
}

function RunsMode({ projectId, initialBaseline, initialCandidate }: { projectId: string; initialBaseline: string; initialCandidate: string }) {
  const runs = useRuns(projectId, { limit: 100, offset: 0 });
  const [baseline, setBaseline] = React.useState(initialBaseline);
  const [candidate, setCandidate] = React.useState(initialCandidate);
  const [pickedModel, setModel] = React.useState("");
  const items = (runs.data?.items ?? []).filter((r) => Object.keys(r.summary?.models ?? {}).length > 0);
  const bRun = items.find((r) => r.id === baseline);
  const cRun = items.find((r) => r.id === candidate);
  const common = bRun && cRun ? Object.keys(bRun.summary?.models ?? {}).filter((m) => m in (cRun.summary?.models ?? {})) : [];
  const model = common.includes(pickedModel) ? pickedModel : "";
  const ready = !!baseline && !!candidate && baseline !== candidate;
  const cmp = useCompareRuns(ready ? baseline : "", candidate, model);
  const opt = (r: Run) => (
    <option key={r.id} value={r.id}>
      {runLabel(r)} · {Object.keys(r.summary?.models ?? {}).join(", ")}
    </option>
  );
  return (
    <div className="space-y-5">
      <Card>
        <CardContent className="flex flex-wrap items-end gap-3 pt-4">
          <FilterField label="Baseline run (A)" className="min-w-64 flex-1">
            <Select value={baseline} onChange={(e) => setBaseline(e.target.value)} data-testid="compare-baseline">
              <option value="">Select the baseline run…</option>
              {items.map(opt)}
            </Select>
          </FilterField>
          <FilterField label="Candidate run (B)" className="min-w-64 flex-1">
            <Select value={candidate} onChange={(e) => setCandidate(e.target.value)} data-testid="compare-candidate">
              <option value="">Select the candidate run…</option>
              {items.map(opt)}
            </Select>
          </FilterField>
          <FilterField label="Model">
            <Select value={model} onChange={(e) => setModel(e.target.value)} className="min-w-48" disabled={common.length === 0} title={common.length === 0 ? "The two runs share no model name; the API picks each run's model" : undefined}>
              <option value="">Chosen by the API</option>
              {common.map((m) => (
                <option key={m} value={m}>
                  {m}
                </option>
              ))}
            </Select>
          </FilterField>
        </CardContent>
      </Card>
      {baseline && candidate && baseline === candidate ? (
        <Alert tone="warning" title="Choose two different runs" />
      ) : !ready ? (
        <Card>
          <EmptyState title="Choose a baseline and a candidate run" description="The candidate is compared with the baseline on the samples both runs evaluated." />
        </Card>
      ) : cmp.isError ? (
        <ErrorState error={cmp.error} onRetry={() => void cmp.refetch()} />
      ) : !cmp.data ? (
        <LoadingState variant="detail" />
      ) : (
        <ComparisonView
          cmp={cmp.data}
          mock={!!(bRun?.is_mock || cRun?.is_mock)}
          links={
            <>
              <Button asChild variant="secondary" size="sm">
                <Link href={`/runs/${baseline}`}>Open baseline</Link>
              </Button>
              <Button asChild variant="secondary" size="sm">
                <Link href={`/runs/${candidate}`}>Open candidate</Link>
              </Button>
            </>
          }
        />
      )}
    </div>
  );
}

export function ComparePage() {
  const params = useSearchParams();
  const [mode, setMode] = React.useState<"models" | "runs">(params.get("mode") === "runs" ? "runs" : "models");
  return (
    <>
      <PageHeader
        title="Model Comparison"
        description="Paired statistical comparison on identical samples: two models inside one run, or a candidate run against a baseline run."
      />
      <div role="tablist" aria-label="Comparison mode" className="mb-4 inline-flex rounded-lg border border-border bg-surface p-0.5 shadow-card">
        {(
          [
            ["models", "Two models in one run"],
            ["runs", "Baseline vs candidate runs"],
          ] as const
        ).map(([k, label]) => (
          <button key={k} type="button" role="tab" aria-selected={mode === k} data-testid={`mode-${k}`} onClick={() => setMode(k)} className={cn("rounded-md px-3 py-1.5 text-sm font-medium transition-colors", mode === k ? "bg-accent-soft text-accent-text" : "text-muted-foreground hover:text-foreground")}>
            {label}
          </button>
        ))}
      </div>
      <ProjectScope>
        {(projectId) =>
          mode === "models" ? (
            <ModelsMode key={`m-${projectId}`} projectId={projectId} initialRun={params.get("run") ?? ""} initialA={params.get("a") ?? ""} initialB={params.get("b") ?? ""} />
          ) : (
            <RunsMode key={`r-${projectId}`} projectId={projectId} initialBaseline={params.get("baseline") ?? ""} initialCandidate={params.get("candidate") ?? ""} />
          )
        }
      </ProjectScope>
    </>
  );
}

