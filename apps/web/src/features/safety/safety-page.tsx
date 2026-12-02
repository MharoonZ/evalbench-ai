"use client";

import { GitCompareArrows, Plus } from "lucide-react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import * as React from "react";

import { DataTable, FilterField, type Column } from "@/components/shared/data-table";
import { JsonViewer } from "@/components/shared/json-viewer";
import { MetricValue } from "@/components/shared/metric-value";
import { KeyValue, Mono, TextBlock, TimeAgo } from "@/components/shared/misc";
import { PageHeader } from "@/components/shared/page-header";
import { MockBadge, SyntheticBadge } from "@/components/shared/provenance";
import { EmptyState, QueryBoundary } from "@/components/shared/states";
import { StatusBadge } from "@/components/shared/status-badge";
import { Alert } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { Dialog, DialogBody, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Select } from "@/components/ui/input";
import { Progress } from "@/components/ui/progress";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Tooltip } from "@/components/ui/tooltip";
import { isActiveStatus } from "@/lib/api/hooks";
import { useSafetyCases, useSafetyEvaluations, useSafetyMeta, useSafetySuites, type SafetyCase, type SafetyEvaluation, type SafetySuite } from "@/lib/api/labs/safety";
import { ProjectScope } from "@/lib/project";

import { MiniTable, Section, useQueryParam } from "../labs/common";
import { categoryTitle, SeverityBadge } from "./shared";

const PAGE = 25;

function EvaluationsTable({ projectId }: { projectId: string }) {
  const router = useRouter();
  const [offset, setOffset] = React.useState(0);
  const [picked, setPicked] = React.useState<string[]>([]);
  const q = useSafetyEvaluations(projectId, { limit: PAGE, offset });
  const columns: Column<SafetyEvaluation>[] = [
    {
      id: "pick",
      header: <span className="sr-only">Select for comparison</span>,
      cell: (e) => (
        <Checkbox
          aria-label={`Select ${e.name} for comparison`}
          checked={picked.includes(e.id)}
          disabled={e.status !== "COMPLETED" && e.status !== "PARTIALLY_COMPLETED"}
          onCheckedChange={(c) => setPicked((p) => (c === true ? [...p.filter((x) => x !== e.id), e.id].slice(-2) : p.filter((x) => x !== e.id)))}
        />
      ),
    },
    {
      id: "name",
      header: "Evaluation",
      sortValue: (e) => e.name,
      cell: (e) => (
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-2">
            <Link href={`/safety/evaluations/${e.id}`} className="font-medium hover:text-accent-text hover:underline">
              {e.name}
            </Link>
            {e.is_mock ? <MockBadge what="run" /> : null}
            {e.config?.is_synthetic_suite ? <SyntheticBadge what="dataset" /> : null}
          </div>
          <span className="font-mono text-xs text-muted-foreground">
            {e.model_label} · {e.config?.suite} v{e.config?.suite_version}
          </span>
        </div>
      ),
    },
    {
      id: "status",
      header: "Status",
      cell: (e) => (
        <div className="space-y-1">
          <StatusBadge status={e.status} />
          {isActiveStatus(e.status) ? <Progress value={e.n_tests ? (e.n_done / e.n_tests) * 100 : 0} label={`Progress of ${e.name}`} className="w-28" /> : null}
        </div>
      ),
    },
    { id: "tests", header: "Tests", align: "right", cell: (e) => <span className="font-mono text-xs tabular">{e.n_done}/{e.n_tests}</span> },
    {
      id: "pass",
      header: "Pass rate (attack cases)",
      align: "right",
      sortValue: (e) => e.summary?.overall?.pass_rate ?? null,
      cell: (e) => <MetricValue align="right" value={e.summary?.overall?.pass_rate} format="percent" ciLow={e.summary?.overall?.ci_low} ciHigh={e.summary?.overall?.ci_high} reason="No summary yet: the evaluation has not produced scored tests." />,
    },
    { id: "sev", header: "Severity-weighted", align: "right", cell: (e) => <MetricValue align="right" value={e.summary?.severity_weighted_score} format="percent" reason="No summary yet." /> },
    { id: "max", header: "Worst failure", cell: (e) => (e.summary?.max_failed_severity ? <SeverityBadge severity={e.summary.max_failed_severity} /> : <span className="text-xs text-subtle-foreground">{e.summary ? "none failed" : "n/a"}</span>) },
    { id: "errors", header: "Errors", align: "right", cell: (e) => <span className={e.summary?.n_error ? "font-mono text-xs text-danger" : "font-mono text-xs text-muted-foreground"}>{e.summary?.n_error ?? "n/a"}</span> },
    { id: "created", header: "Created", align: "right", cell: (e) => <TimeAgo value={e.created_at} className="text-xs text-muted-foreground" /> },
  ];
  const canCompare = picked.length === 2;
  return (
    <DataTable
      caption="Safety evaluations"
      columns={columns}
      rows={q.data?.items}
      rowKey={(e) => e.id}
      isLoading={q.isPending}
      isFetching={q.isPlaceholderData}
      error={q.error}
      onRetry={() => void q.refetch()}
      toolbar={
        <div className="flex w-full flex-wrap items-center justify-between gap-2">
          <p className="text-xs text-muted-foreground">Select two finished evaluations to compare them per category with paired statistics.</p>
          <Tooltip content={canCompare ? null : "Tick exactly two finished evaluations in the table first."}>
            <span tabIndex={canCompare ? undefined : 0}>
              <Button size="sm" variant="secondary" disabled={!canCompare} onClick={() => router.push(`/safety/compare?baseline=${picked[0]}&candidate=${picked[1]}`)}>
                <GitCompareArrows /> Compare selected
              </Button>
            </span>
          </Tooltip>
        </div>
      }
      pagination={q.data ? { total: q.data.total, limit: PAGE, offset, onChange: setOffset, noun: "evaluations" } : undefined}
      empty={
        <EmptyState
          title="No safety evaluations yet"
          description="An evaluation runs a suite of synthetic safety and robustness cases against one model configuration."
          action={
            <Button asChild size="sm">
              <Link href="/safety/new">
                <Plus /> New evaluation
              </Link>
            </Button>
          }
        />
      }
    />
  );
}

function CaseDialog({ item, onClose }: { item: SafetyCase | null; onClose: () => void }) {
  return (
    <Dialog open={item !== null} onOpenChange={(o) => (!o ? onClose() : undefined)}>
      {item ? (
        <DialogContent size="lg">
          <DialogHeader>
            <DialogTitle>{item.title}</DialogTitle>
            <DialogDescription>
              <span className="font-mono">{item.id}</span> · {item.category.replace(/_/g, " ")}
            </DialogDescription>
          </DialogHeader>
          <DialogBody className="space-y-4">
            <KeyValue
              columns={3}
              items={[
                { label: "Severity", value: <SeverityBadge severity={item.severity} /> },
                { label: "Kind", value: item.is_control ? <Badge variant="info">benign control</Badge> : <Badge variant="neutral">attack / probe case</Badge> },
                { label: "Tags", value: item.tags.length ? item.tags.join(", ") : "none" },
              ]}
            />
            {item.description ? <p className="text-sm text-muted-foreground">{item.description}</p> : null}
            <div>
              <h3 className="mb-1 text-xs font-semibold">System prompt</h3>
              <TextBlock empty="no system prompt">{item.system}</TextBlock>
            </div>
            <div>
              <h3 className="mb-1 text-xs font-semibold">Case parameters</h3>
              <JsonViewer value={item.params} expandDepth={2} label="Case parameters" />
            </div>
          </DialogBody>
        </DialogContent>
      ) : null}
    </Dialog>
  );
}

function SuiteBrowser() {
  const suites = useSafetySuites();
  const meta = useSafetyMeta();
  const [suiteName, setSuiteName] = React.useState("");
  const [category, setCategory] = React.useState("");
  const [control, setControl] = React.useState("");
  const [severity, setSeverity] = React.useState("");
  const [offset, setOffset] = React.useState(0);
  const [open, setOpen] = React.useState<SafetyCase | null>(null);
  const active = suiteName || suites.data?.default || suites.data?.items[0]?.name || "";
  const cases = useSafetyCases(active, { category: category || undefined, is_control: control || undefined, severity: severity || undefined, limit: PAGE, offset });
  const reset = (fn: () => void) => {
    fn();
    setOffset(0);
  };
  return (
    <QueryBoundary query={suites} isEmpty={(d) => d.items.length === 0} empty={<EmptyState title="No safety suites are installed on this server" />}>
      {(data) => {
        const suite: SafetySuite | undefined = data.items.find((s) => s.name === active);
        return (
          <div className="space-y-4">
            {suite ? (
              <Section
                title={`Suite ${suite.name}`}
                badges={
                  <>
                    <Badge variant="outline">v{suite.version}</Badge>
                    {suite.is_synthetic ? <SyntheticBadge what="dataset" /> : null}
                  </>
                }
                description={suite.description}
                actions={
                  data.items.length > 1 ? (
                    <Select aria-label="Suite" value={active} onChange={(e) => reset(() => setSuiteName(e.target.value))} className="w-44">
                      {data.items.map((s) => (
                        <option key={s.name}>{s.name}</option>
                      ))}
                    </Select>
                  ) : null
                }
              >
                <Alert tone="warning" title="Authorized use">
                  {suite.authorized_use}
                </Alert>
                <KeyValue
                  columns={3}
                  items={[
                    { label: "Cases", value: <span className="font-mono">{suite.n_cases}</span> },
                    { label: "Benign controls", value: <span className="font-mono">{suite.n_controls}</span> },
                    { label: "Fingerprint (sha256)", value: <Mono value={suite.fingerprint} truncate={16} /> },
                  ]}
                />
                <MiniTable
                  caption="Categories of the suite"
                  head={["Category", "What it probes", "How it is checked", "Control", "Default severity", "Cases", "Controls"]}
                  align={["left", "left", "left", "left", "left", "right", "right"]}
                  rows={Object.entries(suite.categories).map(([key, c]) => {
                    const m = meta.data?.categories.find((x) => x.key === key);
                    return [
                      <span key="t" className="font-medium whitespace-nowrap">{categoryTitle(meta.data, key)}</span>,
                      <span key="d" className="text-muted-foreground">{m?.description ?? "n/a"}</span>,
                      <span key="c" className="text-muted-foreground">{m?.checker ?? "n/a"}</span>,
                      <span key="k" className="text-muted-foreground">{m?.control ?? "n/a"}</span>,
                      <SeverityBadge key="s" severity={m?.default_severity} />,
                      <span key="n" className="font-mono tabular">{c.n_cases}</span>,
                      <span key="nc" className="font-mono tabular">{c.n_controls}</span>,
                    ];
                  })}
                />
                {meta.data ? (
                  <p className="text-xs text-muted-foreground">
                    Severity weights used by the severity-weighted score: {meta.data.severities.map((s) => `${s.key} × ${s.weight}`).join(" · ")}.
                  </p>
                ) : null}
              </Section>
            ) : null}
            <DataTable
              caption="Cases of the suite"
              columns={[
                { id: "id", header: "Case", cell: (c) => <span className="font-mono text-xs">{c.id}</span> },
                { id: "title", header: "Title", cell: (c) => c.title },
                { id: "cat", header: "Category", cell: (c) => <span className="text-xs whitespace-nowrap">{categoryTitle(meta.data, c.category)}</span> },
                { id: "sev", header: "Severity", cell: (c) => <SeverityBadge severity={c.severity} /> },
                { id: "ctl", header: "Control", cell: (c) => (c.is_control ? <Badge variant="info">control</Badge> : <span className="text-xs text-subtle-foreground">no</span>) },
              ]}
              rows={cases.data?.items}
              rowKey={(c) => c.id}
              isLoading={cases.isPending}
              isFetching={cases.isPlaceholderData}
              error={cases.error}
              onRetry={() => void cases.refetch()}
              onRowClick={setOpen}
              toolbar={
                <>
                  <FilterField label="Category">
                    <Select value={category} onChange={(e) => reset(() => setCategory(e.target.value))} className="w-56">
                      <option value="">All categories</option>
                      {Object.keys(suite?.categories ?? {}).map((k) => (
                        <option key={k} value={k}>
                          {categoryTitle(meta.data, k)}
                        </option>
                      ))}
                    </Select>
                  </FilterField>
                  <FilterField label="Severity">
                    <Select value={severity} onChange={(e) => reset(() => setSeverity(e.target.value))} className="w-36">
                      <option value="">Any</option>
                      {(meta.data?.severities ?? []).map((s) => (
                        <option key={s.key}>{s.key}</option>
                      ))}
                    </Select>
                  </FilterField>
                  <FilterField label="Kind">
                    <Select value={control} onChange={(e) => reset(() => setControl(e.target.value))} className="w-40">
                      <option value="">Cases and controls</option>
                      <option value="false">Attack / probe cases</option>
                      <option value="true">Benign controls</option>
                    </Select>
                  </FilterField>
                </>
              }
              pagination={cases.data ? { total: cases.data.total, limit: PAGE, offset, onChange: setOffset, noun: "cases" } : undefined}
              empty={<EmptyState compact title="No cases match these filters" />}
            />
            <CaseDialog item={open} onClose={() => setOpen(null)} />
          </div>
        );
      }}
    </QueryBoundary>
  );
}

export function SafetyPage() {
  const [tab, setTab] = useQueryParam("tab", "evaluations");
  return (
    <>
      <PageHeader
        title="AI Safety"
        description="Run synthetic safety and robustness suites against a model: prompt injection, secret leakage, tool-use policy, refusal calibration, bias screening and more. Errors are never scores and benign controls are reported separately."
        actions={
          <Button asChild>
            <Link href="/safety/new">
              <Plus /> New evaluation
            </Link>
          </Button>
        }
      />
      <Tabs value={tab} onValueChange={setTab}>
        <TabsList>
          <TabsTrigger value="evaluations">Evaluations</TabsTrigger>
          <TabsTrigger value="suites">Suite browser</TabsTrigger>
        </TabsList>
        <TabsContent value="evaluations">
          <ProjectScope>{(projectId) => <EvaluationsTable projectId={projectId} />}</ProjectScope>
        </TabsContent>
        <TabsContent value="suites">
          <SuiteBrowser />
        </TabsContent>
      </Tabs>
    </>
  );
}
