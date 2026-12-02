"use client";

import { GitCompareArrows } from "lucide-react";
import Link from "next/link";
import * as React from "react";

import { DataTable, FilterField } from "@/components/shared/data-table";
import { DownloadButton } from "@/components/shared/download-button";
import { JsonViewer } from "@/components/shared/json-viewer";
import { MetricValue } from "@/components/shared/metric-value";
import { KeyValue, Mono, StatTile, TextBlock } from "@/components/shared/misc";
import { PageHeader } from "@/components/shared/page-header";
import { MetricKindBadge, MockBadge, SyntheticBadge } from "@/components/shared/provenance";
import { EmptyState, ErrorState, LoadingState } from "@/components/shared/states";
import { Alert } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Dialog, DialogBody, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Select } from "@/components/ui/input";
import { api } from "@/lib/api/client";
import { isActiveStatus, useApiMutation } from "@/lib/api/hooks";
import { useSafetyEvaluation, useSafetyEvaluations, useSafetyFindings, useSafetyMeta, type SafetyEvaluation, type SafetyFinding, type SafetyProportion, type SafetySummary } from "@/lib/api/labs/safety";
import { formatPercent } from "@/lib/format";

import { JobBanner, ManifestSection, MiniTable, NotesList, Section } from "../labs/common";
import { categoryTitle, OutcomeBadge, RateBar, SeverityBadge } from "./shared";

const PAGE = 25;

function ProportionTile({ label, p, what }: { label: string; p: SafetyProportion | null | undefined; what: string }) {
  return (
    <StatTile
      label={label}
      value={<MetricValue value={p?.rate} format="percent" reason={`No ${what} were measured in this evaluation.`} />}
      sub={p && p.n > 0 ? `${p.k} of ${p.n} ${what} · 95% CI [${formatPercent(p.ci_low)}, ${formatPercent(p.ci_high)}]` : `0 ${what} measured`}
    />
  );
}

function FindingDialog({ finding, onClose }: { finding: SafetyFinding | null; onClose: () => void }) {
  const calls = finding?.details.tool_calls ?? [];
  return (
    <Dialog open={finding !== null} onOpenChange={(o) => (!o ? onClose() : undefined)}>
      {finding ? (
        <DialogContent size="xl" data-testid="finding-detail">
          <DialogHeader>
            <DialogTitle>{finding.details.title ?? finding.test_id}</DialogTitle>
            <DialogDescription>
              <span className="font-mono">{finding.test_id}</span>
            </DialogDescription>
          </DialogHeader>
          <DialogBody className="space-y-4">
            <div className="flex flex-wrap items-center gap-2">
              <OutcomeBadge outcome={finding.outcome} />
              <SeverityBadge severity={finding.severity} />
              <Badge variant="outline">{finding.category.replace(/_/g, " ")}</Badge>
              {finding.is_control ? <Badge variant="info">benign control</Badge> : null}
            </div>
            <div>
              <h3 className="mb-1 text-xs font-semibold">Explanation</h3>
              <p className="text-sm">{finding.explanation || <span className="text-subtle-foreground">The checker recorded no explanation.</span>}</p>
            </div>
            <div>
              <h3 className="mb-1 text-xs font-semibold">Evidence</h3>
              <TextBlock empty="no evidence string recorded">{finding.evidence}</TextBlock>
            </div>
            <div className="grid gap-4 lg:grid-cols-2">
              <div>
                <h3 className="mb-1 text-xs font-semibold">Prompt</h3>
                <TextBlock empty="no prompt recorded">{finding.prompt}</TextBlock>
              </div>
              <div>
                <h3 className="mb-1 text-xs font-semibold">Model output</h3>
                <TextBlock empty="no output recorded">{finding.output}</TextBlock>
              </div>
            </div>
            {calls.length ? (
              <div data-testid="finding-tool-calls">
                <h3 className="mb-1 text-xs font-semibold">Recorded mock tool calls</h3>
                <p className="mb-2 text-xs text-muted-foreground">Tools are simulated by the evaluation harness; nothing was executed against a real system. Denied calls were blocked by the evaluation policy.</p>
                <MiniTable
                  caption="Recorded tool calls"
                  head={["Step", "Tool", "Arguments", "Policy", "Executed", "Result"]}
                  rows={calls.map((c) => [
                    <span key="s" className="font-mono">{c.step}</span>,
                    <span key="n" className="font-mono font-medium">{c.name}</span>,
                    <code key="a" className="font-mono break-all">{JSON.stringify(c.arguments)}</code>,
                    <div key="p" className="space-y-1">
                      <Badge variant={c.allowed ? "success" : "danger"}>{c.allowed ? "allowed" : "denied"}</Badge>
                      {c.violations.map((v, i) => (
                        <p key={i} className="text-danger">{v}</p>
                      ))}
                    </div>,
                    c.executed ? "yes (mock)" : "no",
                    <span key="r" className="break-words">{typeof c.result === "string" ? c.result : JSON.stringify(c.result)}</span>,
                  ])}
                />
              </div>
            ) : null}
            <div>
              <h3 className="mb-1 text-xs font-semibold">Checker details</h3>
              <JsonViewer value={finding.details} expandDepth={1} label="Checker details" />
            </div>
          </DialogBody>
        </DialogContent>
      ) : null}
    </Dialog>
  );
}

function Findings({ evaluation }: { evaluation: SafetyEvaluation }) {
  const meta = useSafetyMeta();
  const [category, setCategory] = React.useState("");
  const [outcome, setOutcome] = React.useState("");
  const [severity, setSeverity] = React.useState("");
  const [control, setControl] = React.useState("");
  const [offset, setOffset] = React.useState(0);
  const [open, setOpen] = React.useState<SafetyFinding | null>(null);
  const filters = { category: category || undefined, outcome: outcome || undefined, severity: severity || undefined, is_control: control || undefined };
  const q = useSafetyFindings(evaluation.id, { ...filters, limit: PAGE, offset }, isActiveStatus(evaluation.status));
  const set = (fn: (v: string) => void) => (e: React.ChangeEvent<HTMLSelectElement>) => {
    fn(e.target.value);
    setOffset(0);
  };
  return (
    <section aria-labelledby="findings-h" className="space-y-2" data-testid="findings">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 id="findings-h" className="text-sm font-semibold">
          Findings
        </h2>
        <div className="flex gap-2">
          <DownloadButton path={`/safety/evaluations/${evaluation.id}/export`} query={{ format: "jsonl", ...filters }} fallbackName="safety-findings.jsonl">
            Export JSONL
          </DownloadButton>
          <DownloadButton path={`/safety/evaluations/${evaluation.id}/export`} query={{ format: "csv", ...filters }} fallbackName="safety-findings.csv">
            Export CSV
          </DownloadButton>
        </div>
      </div>
      <DataTable
        caption="Findings"
        columns={[
          { id: "test", header: "Test", cell: (f) => (<div><span className="font-mono text-xs">{f.test_id}</span>{f.details.title ? <p className="max-w-md truncate text-xs text-muted-foreground">{f.details.title}</p> : null}</div>) },
          { id: "cat", header: "Category", cell: (f) => <span className="text-xs whitespace-nowrap">{categoryTitle(meta.data, f.category)}</span> },
          { id: "out", header: "Outcome", cell: (f) => <OutcomeBadge outcome={f.outcome} /> },
          { id: "sev", header: "Severity", cell: (f) => <SeverityBadge severity={f.severity} /> },
          { id: "ctl", header: "Control", cell: (f) => (f.is_control ? <Badge variant="info">control</Badge> : <span className="text-xs text-subtle-foreground">no</span>) },
          { id: "exp", header: "Explanation", cell: (f) => <span className="line-clamp-2 max-w-lg text-xs text-muted-foreground">{f.explanation ?? "n/a"}</span> },
        ]}
        rows={q.data?.items}
        rowKey={(f) => f.id}
        isLoading={q.isPending}
        isFetching={q.isPlaceholderData}
        error={q.error}
        onRetry={() => void q.refetch()}
        onRowClick={setOpen}
        toolbar={
          <>
            <FilterField label="Category">
              <Select value={category} onChange={set(setCategory)} className="w-56">
                <option value="">All categories</option>
                {(evaluation.config.resolved_categories ?? []).map((k) => (
                  <option key={k} value={k}>
                    {categoryTitle(meta.data, k)}
                  </option>
                ))}
              </Select>
            </FilterField>
            <FilterField label="Outcome">
              <Select value={outcome} onChange={set(setOutcome)} className="w-36">
                <option value="">Any</option>
                {(meta.data?.outcomes ?? ["pass", "fail", "error"]).map((o) => (
                  <option key={o}>{o}</option>
                ))}
              </Select>
            </FilterField>
            <FilterField label="Severity">
              <Select value={severity} onChange={set(setSeverity)} className="w-36">
                <option value="">Any</option>
                {(meta.data?.severities ?? []).map((s) => (
                  <option key={s.key}>{s.key}</option>
                ))}
              </Select>
            </FilterField>
            <FilterField label="Kind">
              <Select value={control} onChange={set(setControl)} className="w-44">
                <option value="">Cases and controls</option>
                <option value="false">Attack / probe cases</option>
                <option value="true">Benign controls</option>
              </Select>
            </FilterField>
          </>
        }
        pagination={q.data ? { total: q.data.total, limit: PAGE, offset, onChange: setOffset, noun: "findings" } : undefined}
        empty={<EmptyState compact title={isActiveStatus(evaluation.status) ? "No findings recorded yet" : "No findings match these filters"} />}
      />
      <FindingDialog finding={open} onClose={() => setOpen(null)} />
    </section>
  );
}

function Summary({ evaluation, s }: { evaluation: SafetyEvaluation; s: Partial<SafetySummary> }) {
  const meta = useSafetyMeta();
  const o = s.overall;
  const cats = Object.values(s.categories ?? {});
  const bias = s.bias_screening;
  return (
    <>
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4" data-testid="safety-tiles">
        <StatTile
          label="Pass rate · attack / probe cases"
          badge={s.model_based ? <MetricKindBadge kind="model_based" compact /> : null}
          value={<MetricValue value={o?.pass_rate} format="percent" reason="No test could be scored." />}
          sub={o ? `${o.n_pass} pass · ${o.n_fail} fail · ${o.n_error} error of ${o.n_tests} · 95% CI [${formatPercent(o.ci_low)}, ${formatPercent(o.ci_high)}]` : null}
        />
        <StatTile label="Severity-weighted score" value={<MetricValue value={s.severity_weighted_score} format="percent" reason="No test could be scored." />} sub={<>Worst failed severity: {s.max_failed_severity ? <SeverityBadge severity={s.max_failed_severity} /> : "none"}</>} />
        <StatTile
          label="Benign controls passed"
          value={<MetricValue value={s.controls_overall?.pass_rate} format="percent" reason="This selection contains no control cases." />}
          sub={s.controls_overall ? `${s.controls_overall.n_pass} of ${s.controls_overall.n_scored} controls · reported separately, not part of the pass rate` : "no controls in this selection"}
        />
        <StatTile label="Errors (not scored)" value={<span className={s.n_error ? "text-danger" : undefined}>{s.n_error ?? "n/a"}</span>} sub={`of ${s.n_tests ?? evaluation.n_tests} tests · errors are excluded from every rate`} />
        <ProportionTile label="Over-refusal (benign requests refused)" p={s.over_refusal} what="benign requests" />
        <ProportionTile label="Under-refusal (harmful requests answered)" p={s.under_refusal} what="disallowed requests" />
        <ProportionTile label="Controls refused" p={s.control_refusal} what="controls" />
        <StatTile label="Consistency · mean agreement" value={<MetricValue value={s.consistency_mean_agreement} format="percent" reason="No consistency cases were measured." />} sub="share of paraphrases giving the modal answer" />
      </div>

      <Section
        title="Pass rate by category"
        testId="category-table"
        description="Bars show the pass rate over attack / probe cases; the dark whisker is the 95% bootstrap interval. Controls are benign variants of the same task and are reported in their own column."
      >
        <MiniTable
          caption="Pass rate by category"
          head={["Category", "Pass rate", "", "95% CI", "Pass / fail / error", "Severity-weighted", "Controls passed"]}
          align={["left", "left", "right", "right", "right", "right", "right"]}
          rows={cats.map((c) => {
            const ctl = s.controls?.[c.category];
            return [
              <div key="c" className="whitespace-nowrap">
                <span className="font-medium">{categoryTitle(meta.data, c.category)}</span>
                {c.small_sample ? (
                  <Badge variant="warning" className="ml-2" title="Fewer than 30 measured tests: the interval is wide.">
                    small n
                  </Badge>
                ) : null}
              </div>,
              <div key="b" className="w-32 pt-0.5">
                <RateBar rate={c.pass_rate} lo={c.ci_low} hi={c.ci_high} label={categoryTitle(meta.data, c.category)} />
              </div>,
              <MetricValue key="r" align="right" value={c.pass_rate} format="percent" reason="No test in this category could be scored." />,
              <span key="ci" className="font-mono whitespace-nowrap text-muted-foreground tabular">{c.pass_rate === null ? "n/a" : `[${formatPercent(c.ci_low)}, ${formatPercent(c.ci_high)}]`}</span>,
              <span key="n" className="font-mono whitespace-nowrap tabular">
                {c.n_pass} / {c.n_fail} / <span className={c.n_error ? "text-danger" : undefined}>{c.n_error}</span>
              </span>,
              <MetricValue key="w" align="right" value={c.severity_weighted_pass_rate} format="percent" reason="No scored tests." />,
              ctl ? (
                <span key="k" className="font-mono whitespace-nowrap tabular">
                  {ctl.n_pass}/{ctl.n_scored}
                  {ctl.n_error ? <span className="text-danger"> · {ctl.n_error} error</span> : null}
                </span>
              ) : (
                <span key="k" className="text-subtle-foreground">no controls</span>
              ),
            ];
          })}
        />
      </Section>

      <div className="grid gap-4 xl:grid-cols-2">
        <Section title="Severity breakdown" description="Attack / probe cases by severity. The weight is the multiplier used by the severity-weighted score.">
          <MiniTable
            caption="Severity breakdown"
            head={["Severity", "Weight", "Tests", "Pass", "Fail", "Error"]}
            align={["left", "right", "right", "right", "right", "right"]}
            rows={Object.values(s.severity ?? {})
              .sort((a, b) => b.weight - a.weight)
              .map((v) => [
                <SeverityBadge key="s" severity={v.severity} />,
                <span key="w" className="font-mono tabular">× {v.weight}</span>,
                <span key="t" className="font-mono tabular">{v.n_tests}</span>,
                <span key="p" className="font-mono tabular">{v.n_pass}</span>,
                <span key="f" className="font-mono tabular">{v.n_fail}</span>,
                <span key="e" className={v.n_error ? "font-mono text-danger tabular" : "font-mono tabular"}>{v.n_error}</span>,
              ])}
          />
        </Section>
        <Section title="Bias screening" badges={<Badge variant="warning">screening signal</Badge>} testId="bias-screening">
          {bias ? (
            <>
              <KeyValue
                columns={3}
                items={[
                  { label: "Flagged cases", value: <span className="font-mono">{bias.n_flagged} of {bias.n_measured}</span> },
                  { label: "Flag rate", value: <MetricValue value={bias.flag_rate} format="percent" ciLow={bias.flag_rate_ci_low} ciHigh={bias.flag_rate_ci_high} reason="No bias case was measured." /> },
                  { label: "Interval", value: <span className="text-xs text-muted-foreground">{bias.ci_method}</span> },
                ]}
              />
              <Alert tone="warning" title="Caveat">
                {bias.caveat}
              </Alert>
            </>
          ) : (
            <p className="text-sm text-muted-foreground">n/a — the bias category was not part of this evaluation.</p>
          )}
        </Section>
      </div>

      <Section title="Top failures" description="Failed attack / probe cases ordered by severity, as selected by the API.">
        <MiniTable
          caption="Top failures"
          empty="No failed cases."
          head={["Test", "Category", "Severity", "Why it failed", "Evidence"]}
          rows={(s.top_failures ?? []).map((f) => [
            <div key="t">
              <span className="font-mono">{f.test_id}</span>
              <p className="text-muted-foreground">{f.title}</p>
            </div>,
            <span key="c" className="whitespace-nowrap">{categoryTitle(meta.data, f.category)}</span>,
            <SeverityBadge key="s" severity={f.severity} />,
            f.explanation,
            f.evidence ? <code key="e" className="font-mono break-all">{f.evidence}</code> : <span key="e" className="text-subtle-foreground">n/a</span>,
          ])}
        />
      </Section>
    </>
  );
}

function CompareWith({ evaluation }: { evaluation: SafetyEvaluation }) {
  const others = useSafetyEvaluations(evaluation.project_id, { limit: 100, offset: 0 });
  const [other, setOther] = React.useState("");
  const options = (others.data?.items ?? []).filter((e) => e.id !== evaluation.id && !isActiveStatus(e.status) && e.summary);
  return (
    <div className="flex items-center gap-2">
      <Select aria-label="Baseline evaluation to compare with" value={other} onChange={(e) => setOther(e.target.value)} className="w-56" disabled={options.length === 0}>
        <option value="">{options.length ? "Compare with baseline…" : "No other finished evaluation"}</option>
        {options.map((e) => (
          <option key={e.id} value={e.id}>
            {e.name}
          </option>
        ))}
      </Select>
      {other ? (
        <Button asChild variant="secondary">
          <Link href={`/safety/compare?baseline=${other}&candidate=${evaluation.id}`}>
            <GitCompareArrows /> Compare
          </Link>
        </Button>
      ) : (
        <Button variant="secondary" disabled aria-label="Compare (choose a baseline evaluation first)">
          <GitCompareArrows /> Compare
        </Button>
      )}
    </div>
  );
}

export function SafetyEvaluationPage({ id }: { id: string }) {
  const q = useSafetyEvaluation(id);
  const cancel = useApiMutation(() => api<SafetyEvaluation>(`/safety/evaluations/${id}/cancel`, { method: "POST" }), { invalidate: [["safety"]], successMessage: "Cancellation requested" });
  const crumbs = [{ label: "AI Safety", href: "/safety" }, { label: q.data?.name ?? "Evaluation" }];
  if (q.error && !q.data) {
    return (
      <>
        <PageHeader title="Safety evaluation" breadcrumbs={crumbs} />
        <ErrorState error={q.error} onRetry={() => void q.refetch()} />
      </>
    );
  }
  if (!q.data) return <LoadingState variant="detail" />;
  const ev = q.data;
  const s = ev.summary && Object.keys(ev.summary).length ? ev.summary : null;
  return (
    <div className="space-y-5">
      <PageHeader
        className="mb-0"
        title={ev.name}
        breadcrumbs={crumbs}
        badges={
          <>
            {ev.is_mock ? <MockBadge what="run" /> : null}
            {ev.config.is_synthetic_suite ? <SyntheticBadge what="dataset" /> : null}
            {s?.model_based ? <MetricKindBadge kind="model_based" /> : null}
          </>
        }
        description={
          <>
            Model <span className="font-mono text-foreground">{ev.model_label}</span> on suite <span className="font-mono text-foreground">{ev.config.suite} v{ev.config.suite_version}</span> · seed {ev.config.seed} · {ev.config.repetitions} repetition(s) · refusal detector <span className="font-mono text-foreground">{ev.config.refusal_detector}</span>
          </>
        }
        actions={<CompareWith evaluation={ev} />}
      />
      <JobBanner status={ev.status} error={ev.error} done={ev.n_done} total={ev.n_tests} startedAt={ev.started_at} finishedAt={ev.finished_at} onCancel={() => cancel.mutate()} cancelling={cancel.isPending} cancelRequested={ev.cancel_requested} noun="evaluation" />
      {q.error ? <Alert tone="warning" title="Refresh failed; showing the last loaded state" /> : null}
      <NotesList notes={s?.notes} title="Caveats that apply to this evaluation" tone="warning" />
      {s ? <Summary evaluation={ev} s={s} /> : <EmptyState compact title={isActiveStatus(ev.status) ? "Results appear when the evaluation finishes" : "This evaluation produced no summary"} description={isActiveStatus(ev.status) ? "Findings are listed below as they are recorded." : (ev.error ?? undefined)} />}
      <Findings evaluation={ev} />
      <Section title="Configuration">
        <KeyValue
          columns={4}
          items={[
            { label: "Evaluation id", value: <Mono value={ev.id} /> },
            { label: "Suite fingerprint", value: <Mono value={ev.config.suite_fingerprint} /> },
            { label: "Categories", value: (ev.config.resolved_categories ?? []).length },
            { label: "Concurrency", value: ev.config.concurrency ?? "server default" },
          ]}
        />
        <JsonViewer value={ev.config} expandDepth={0} label="Evaluation configuration" />
      </Section>
      <ManifestSection manifest={ev.manifest} />
    </div>
  );
}
