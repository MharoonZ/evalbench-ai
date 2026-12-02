"use client";

import { Trash2 } from "lucide-react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import * as React from "react";

import { ChartCard, HBarList, seriesColor, type ChartSeries } from "@/components/charts";
import { Heatmap, HistogramChart, ScatterPlot, XYLineChart } from "@/components/charts/lab-charts";
import { useConfirm } from "@/components/shared/confirm-dialog";
import { DownloadButton } from "@/components/shared/download-button";
import { JsonViewer } from "@/components/shared/json-viewer";
import { MetricValue } from "@/components/shared/metric-value";
import { KeyValue, Mono, StatTile } from "@/components/shared/misc";
import { PageHeader } from "@/components/shared/page-header";
import { SyntheticBadge } from "@/components/shared/provenance";
import { EmptyState, ErrorState, LoadingState } from "@/components/shared/states";
import { Alert } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { api } from "@/lib/api/client";
import { isActiveStatus, useApiMutation } from "@/lib/api/hooks";
import { useMlAlgorithms, useMlExperiment, type MlCurve, type MlExperimentDetail, type MlResults, type MlSplitMetrics } from "@/lib/api/labs/ml";
import { formatBytes, formatNumber, formatPercent, formatPValue, formatScore, formatSeconds, formatSigned } from "@/lib/format";

import { JobBanner, ManifestSection, MiniTable, NaReason, NotesList, Section, useQueryParam } from "../labs/common";
import { mlNum } from "./ml-page";

const f3 = (v: number | null | undefined) => formatScore(v, 3);
const mono = (v: React.ReactNode) => <span className="font-mono tabular">{v}</span>;

function scalarKeys(m: MlSplitMetrics | null | undefined): string[] {
  return m ? Object.keys(m).filter((k) => k !== "n" && (typeof m[k] === "number" || m[k] === null)) : [];
}

function MetricsTable({ r, primary, higher }: { r: Partial<MlResults>; primary: string | null; higher: Record<string, boolean> }) {
  const m = r.metrics;
  const keys = Array.from(new Set([...scalarKeys(m?.test), ...scalarKeys(m?.validation), ...scalarKeys(m?.train)]));
  const un = { ...(m?.test?.unavailable ?? {}) };
  const cell = (split: MlSplitMetrics | null | undefined, k: string) => <MetricValue align="right" value={split ? (split[k] as number | null) : null} format="score" reason={split?.unavailable?.[k] ?? un[k] ?? "Not computed for this split."} />;
  return (
    <Section title="Metrics" testId="ml-metrics" description={`Train n=${m?.train?.n ?? "n/a"}, validation n=${m?.validation?.n ?? "n/a"}, test n=${m?.test?.n ?? "n/a"}. Test-set intervals are ${r.confidence_intervals && Object.values(r.confidence_intervals)[0] ? `${Math.round(Object.values(r.confidence_intervals)[0].confidence * 100)}% bootstrap CIs (${Object.values(r.confidence_intervals)[0].n_resamples} resamples)` : "not available"}; CV is mean ± std over folds of the development set.`}>
      <MiniTable
        caption="Metrics by split"
        head={["Metric", "Direction", "Train", "Validation", "Test", "Test 95% CI", "CV mean ± std"]}
        align={["left", "left", "right", "right", "right", "right", "right"]}
        rows={keys.map((k) => {
          const ci = r.confidence_intervals?.[k];
          const cvm = r.cv?.metrics_mean?.[k];
          return [
            <span key="k" className="font-mono font-medium">
              {k} {k === primary ? <Badge variant="accent" className="ml-1">primary</Badge> : null}
            </span>,
            <span key="d" className="text-muted-foreground">{k in higher ? (higher[k] ? "higher is better" : "lower is better") : ""}</span>,
            cell(m?.train, k),
            cell(m?.validation, k),
            cell(m?.test, k),
            ci ? mono(`[${f3(ci.ci_low)}, ${f3(ci.ci_high)}]`) : <span key="c" className="text-subtle-foreground">n/a</span>,
            cvm !== undefined ? mono(`${f3(cvm)} ± ${f3(r.cv?.metrics_std?.[k])}`) : <span key="v" className="text-subtle-foreground">n/a</span>,
          ];
        })}
      />
    </Section>
  );
}

function curveRows(curves: MlCurve[]): Record<string, unknown>[] {
  const rows: Record<string, unknown>[] = [];
  curves.forEach((c, ci) => c.x.forEach((x, i) => rows.push({ x, [`c${ci}`]: c.y[i] })));
  return rows.sort((a, b) => (a.x as number) - (b.x as number));
}

function CurveCard({ title, curves, xLabel, yLabel, diagonal, areaName }: { title: string; curves: MlCurve[]; xLabel: string; yLabel: string; diagonal?: boolean; areaName: string }) {
  if (curves.length === 0) return null;
  const series: ChartSeries[] = curves.map((c, i) => ({ key: `c${i}`, label: `${c.label} (${areaName} ${f3(c.area)})`, color: seriesColor(i) }));
  return (
    <ChartCard
      title={title}
      description={curves.length === 1 ? `Class “${curves[0].label}” · ${areaName} ${f3(curves[0].area)} · test set` : "One-vs-rest per class · test set"}
      series={series}
      legendMark="line"
      table={{ columns: ["Class", xLabel, yLabel], rows: curves.flatMap((c) => c.x.map((x, i) => [c.label, Number(x.toFixed(4)), Number(c.y[i].toFixed(4))])) }}
    >
      <XYLineChart ariaLabel={title} data={curveRows(curves)} xKey="x" series={series} format={(v) => formatScore(v, 2)} xLabel={xLabel} yLabel={yLabel} domain={[0, 1]} xDomain={[0, 1]} connectNulls diagonal={diagonal} height={260} />
    </ChartCard>
  );
}

function Classification({ r }: { r: Partial<MlResults> }) {
  const t = r.metrics?.test;
  const d = r.diagnostics;
  const labels = t?.labels ?? [];
  return (
    <>
      <div className="grid gap-4 xl:grid-cols-2">
        <Section title="Confusion matrix" description="Test set. Rows are true classes, columns predicted classes." testId="confusion-matrix">
          {t?.confusion_matrix ? <Heatmap ariaLabel="Confusion matrix" rows={labels} cols={labels} values={t.confusion_matrix} format={(v) => formatNumber(v)} rowTitle="true ↓ / predicted →" /> : <NaReason reason="no confusion matrix was returned" />}
        </Section>
        <Section title="Per-class metrics" description="Test set.">
          <MiniTable
            caption="Per-class metrics"
            head={["Class", "Precision", "Recall", "F1", "ROC AUC", "PR AUC", "Support"]}
            align={["left", "right", "right", "right", "right", "right", "right"]}
            rows={(t?.per_class ?? []).map((c) => [c.label, ...[c.precision, c.recall, c.f1, c.roc_auc, c.pr_auc].map((v, i) => <MetricValue key={i} align="right" value={v} reason="Not defined for this class (e.g. no probabilities or a single class in the test set)." />), mono(c.support)])}
          />
        </Section>
      </div>
      <div className="grid gap-4 xl:grid-cols-2">
        <CurveCard title="ROC curve" curves={d?.roc_curves ?? []} xLabel="False positive rate" yLabel="True positive rate" diagonal areaName="AUC" />
        <CurveCard title="Precision–recall curve" curves={d?.pr_curves ?? []} xLabel="Recall" yLabel="Precision" areaName="AP" />
      </div>
      {(d?.roc_curves ?? []).length === 0 && d?.unavailable?.roc_curves ? <Alert tone="neutral" title="ROC / PR curves not available">{d.unavailable.roc_curves}</Alert> : null}
      <div className="grid gap-4 xl:grid-cols-2">
        {(d?.calibration ?? []).map((c, i) => {
          const pts = c.bins.filter((b) => b.count > 0 && b.mean_confidence !== null);
          const series: ChartSeries[] = [{ key: "obs", label: "Observed frequency", color: seriesColor(0) }];
          return (
            <ChartCard
              key={i}
              title={`Calibration · ${c.kind === "top_label" ? "top-label confidence" : `P(${c.label})`}`}
              description={`Reliability diagram, ${c.n_bins} bins, test set. Dashed line = perfect calibration.`}
              badges={
                <>
                  <Badge variant="outline">ECE {f3(c.ece)}</Badge>
                  <Badge variant="outline">MCE {f3(c.mce)}</Badge>
                </>
              }
              table={{ columns: ["Bin", "Count", "Mean confidence", "Observed frequency"], rows: c.bins.map((b) => [`${b.lower.toFixed(1)}–${b.upper.toFixed(1)}`, b.count, b.mean_confidence === null ? null : Number(b.mean_confidence.toFixed(4)), b.observed_frequency === null ? null : Number(b.observed_frequency.toFixed(4))]) }}
            >
              <XYLineChart ariaLabel="Calibration" data={pts.map((b) => ({ x: b.mean_confidence, obs: b.observed_frequency }))} xKey="x" series={series} format={(v) => formatScore(v, 2)} xLabel="Mean predicted confidence" yLabel="Observed frequency" domain={[0, 1]} xDomain={[0, 1]} diagonal dots height={240} />
              <p className="text-2xs text-subtle-foreground">{c.bins.length - pts.length} of {c.bins.length} bins are empty and not drawn.</p>
            </ChartCard>
          );
        })}
      </div>
    </>
  );
}

function Regression({ r }: { r: Partial<MlResults> }) {
  const res = r.diagnostics?.residuals;
  if (!res) return <Alert tone="neutral" title="Residual analysis not available">{r.diagnostics?.unavailable?.residuals ?? "The API returned no residual diagnostics for this experiment."}</Alert>;
  const bins = res.histogram_counts.map((count, i) => ({ lo: res.histogram_edges[i], hi: res.histogram_edges[i + 1], count }));
  const nm = res.normality;
  return (
    <>
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatTile label="Residual mean (bias)" value={mlNum(res.mean)} sub={`std ${mlNum(res.std)} · n=${res.n}`} />
        <StatTile label="Residual range" value={`${mlNum(res.min)} … ${mlNum(res.max)}`} sub={`median ${mlNum(res.median)}`} />
        <StatTile label={`Normality (${nm?.test ?? "n/a"})`} value={nm?.p_value === null || !nm ? "n/a" : `p ${formatPValue(nm.p_value)}`} sub={nm?.reason ?? (nm?.normal_at_5pct === null || !nm ? "not tested" : nm.normal_at_5pct ? "normality not rejected at 5%" : "normality rejected at 5%")} />
        <StatTile label="Heteroscedasticity (Spearman |res| vs pred)" value={mlNum(res.heteroscedasticity_spearman)} sub={`p ${formatPValue(res.heteroscedasticity_p_value)} · skew ${mlNum(res.skewness)} · excess kurtosis ${mlNum(res.excess_kurtosis)}`} />
      </div>
      <div className="grid gap-4 xl:grid-cols-2">
        <ChartCard title="Residuals vs predicted" description="Test set. A funnel shape indicates heteroscedasticity; a trend indicates bias." table={{ columns: ["Predicted", "Residual"], rows: res.predicted.map((p, i) => [Number(p.toFixed(3)), Number(res.residuals[i].toFixed(3))]) }}>
          <ScatterPlot ariaLabel="Residuals vs predicted" groups={[{ key: "r", label: "Test sample", color: seriesColor(0), points: res.predicted.map((x, i) => ({ x, y: res.residuals[i] })) }]} xLabel="Predicted value" yLabel="Residual (true − predicted)" format={(v) => formatNumber(v, 0)} zeroLine />
        </ChartCard>
        <ChartCard title="Residual distribution" description="Histogram of test-set residuals." table={{ columns: ["From", "To", "Count"], rows: bins.map((b) => [Number(b.lo.toFixed(2)), Number(b.hi.toFixed(2)), b.count]) }}>
          <HistogramChart ariaLabel="Residual histogram" bins={bins} format={(v) => formatNumber(v, 0)} xLabel="Residual" yLabel="samples" height={280} />
        </ChartCard>
      </div>
    </>
  );
}

function Clustering({ r }: { r: Partial<MlResults> }) {
  const c = r.metrics?.clustering;
  const scan = r.diagnostics?.cluster_scan ?? [];
  const proj = r.diagnostics?.cluster_projection;
  const clusters = proj ? Array.from(new Set(proj.cluster)).sort((a, b) => a - b) : [];
  const na = (k: string) => c?.unavailable?.[k] ?? "Not computed.";
  return (
    <div className="space-y-4" data-testid="clustering-view">
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatTile label="Silhouette (higher is better)" value={<MetricValue value={c?.silhouette} reason={na("silhouette")} />} sub={`${c?.n_clusters ?? "n/a"} clusters · n=${c?.n ?? "n/a"}`} />
        <StatTile label="Davies–Bouldin (lower is better)" value={<MetricValue value={c?.davies_bouldin} reason={na("davies_bouldin")} />} />
        <StatTile label="Inertia" value={<MetricValue value={c?.inertia} format="number" reason={na("inertia")} />} sub={`cluster sizes ${c?.cluster_sizes?.join(" / ") ?? "n/a"}`} />
        <StatTile label="Adjusted Rand index vs. labels" value={<MetricValue value={c?.adjusted_rand_index} reason={na("adjusted_rand_index") === "Not computed." ? "The dataset has no reference labels." : na("adjusted_rand_index")} />} sub="external check only; labels were not used for fitting" />
      </div>
      <div className="grid gap-4 xl:grid-cols-2">
        {scan.length ? (
          <>
            <ChartCard title="Cluster scan · silhouette" description="Refit for each number of clusters; higher is better." table={{ columns: ["k", "Silhouette", "Davies–Bouldin", "Inertia"], rows: scan.map((s) => [s.n_clusters, s.silhouette, s.davies_bouldin, s.inertia]) }}>
              <XYLineChart ariaLabel="Silhouette by number of clusters" data={scan.map((s) => ({ k: s.n_clusters, v: s.silhouette }))} xKey="k" series={[{ key: "v", label: "Silhouette", color: seriesColor(0) }]} format={f3} xLabel="Number of clusters" xTicks={scan.map((x) => x.n_clusters)} yLabel="Silhouette" dots markers={c ? [{ x: c.n_clusters, label: "fitted" }] : undefined} />
            </ChartCard>
            <ChartCard title="Cluster scan · Davies–Bouldin" description="Lower is better." table={{ columns: ["k", "Davies–Bouldin"], rows: scan.map((s) => [s.n_clusters, s.davies_bouldin]) }}>
              <XYLineChart ariaLabel="Davies-Bouldin by number of clusters" data={scan.map((s) => ({ k: s.n_clusters, v: s.davies_bouldin }))} xKey="k" series={[{ key: "v", label: "Davies–Bouldin", color: seriesColor(1) }]} format={f3} xLabel="Number of clusters" xTicks={scan.map((x) => x.n_clusters)} yLabel="Davies–Bouldin index" dots markers={c ? [{ x: c.n_clusters, label: "fitted" }] : undefined} />
            </ChartCard>
          </>
        ) : (
          <Alert tone="neutral" title="Cluster scan not available">{r.diagnostics?.unavailable?.cluster_scan ?? "This algorithm does not take a number of clusters."}</Alert>
        )}
      </div>
      {proj ? (
        <ChartCard
          title="2-D projection"
          description={`PCA projection of the standardized features${proj.explained_variance_ratio ? ` (explained variance ${proj.explained_variance_ratio.map((v) => formatPercent(v)).join(" + ")})` : ""}. Colour = assigned cluster.`}
          series={clusters.map((k, i) => ({ key: String(k), label: k < 0 ? "noise" : `Cluster ${k}`, color: seriesColor(i) }))}
          table={{ columns: ["Component 1", "Component 2", "Cluster"], rows: proj.x.slice(0, 500).map((x, i) => [Number(x.toFixed(3)), Number(proj.y[i].toFixed(3)), proj.cluster[i]]) }}
        >
          <ScatterPlot ariaLabel="Cluster projection" height={340} xLabel="Component 1" yLabel="Component 2" format={(v) => formatNumber(v, 1)} groups={clusters.map((k, i) => ({ key: String(k), label: k < 0 ? "noise" : `Cluster ${k}`, color: seriesColor(i), points: proj.x.map((x, j) => ({ x, y: proj.y[j], c: proj.cluster[j] })).filter((p) => p.c === k) }))} />
        </ChartCard>
      ) : null}
    </div>
  );
}

function Importance({ r }: { r: Partial<MlResults> }) {
  const fi = r.feature_importance;
  const sl = r.diagnostics?.error_slices;
  const native = [...(fi?.native ?? [])].sort((a, b) => Math.abs(b.importance) - Math.abs(a.importance)).slice(0, 15);
  const perm = [...(fi?.permutation ?? [])].sort((a, b) => b.mean - a.mean).slice(0, 15);
  return (
    <div className="space-y-4">
      <div className="grid gap-4 xl:grid-cols-2">
        <Section title="Native feature importance" description={fi?.native_kind ? `From the fitted model (${fi.native_kind}); top ${native.length} of ${fi.native.length}.` : undefined}>
          {native.length ? <HBarList ariaLabel="Native feature importance" items={native.map((n) => ({ key: n.feature, label: n.feature, value: Math.abs(n.importance), sub: n.signed !== null && n.signed !== undefined ? `signed ${formatSigned(n.signed)}` : undefined }))} format={(v) => formatScore(v, 4)} /> : <NaReason reason={fi?.native_unavailable_reason ?? "the API returned no native importances"} />}
        </Section>
        <Section title="Permutation importance" description={fi?.permutation_scoring ? `Mean drop in ${fi.permutation_scoring} on the test set over ${fi.permutation_repeats} shuffles (± std); top ${perm.length} of ${fi.permutation.length}.` : undefined} testId="permutation-importance">
          {perm.length ? <HBarList ariaLabel="Permutation importance" color="var(--series-3)" items={perm.map((n) => ({ key: n.feature, label: n.feature, value: Math.max(0, n.mean), sub: `${formatSigned(n.mean, 4)} ± ${formatScore(n.std, 4)}` }))} format={(v) => formatScore(v, 4)} /> : <NaReason reason={fi?.permutation_unavailable_reason ?? "permutation importance was not computed"} />}
        </Section>
      </div>
      <Section title="Error slices" description={sl ? `Worst feature slices by ${sl.metric} on the test set (overall ${f3(sl.overall)}). ${sl.n_slices_evaluated} slices evaluated, ${sl.n_slices_below_support} skipped below the minimum support of ${sl.min_support}. Intervals are per-slice and not corrected for multiple comparisons — treat as leads, not findings.` : undefined}>
        {sl ? (
          <MiniTable
            caption="Worst error slices"
            head={["Feature", "Slice", "Support", sl.metric, "Gap vs overall", "95% CI"]}
            align={["left", "left", "right", "right", "right", "right"]}
            rows={sl.worst.map((s) => [<span key="f" className="font-medium">{s.feature}</span>, mono(s.slice), mono(s.support), mono(f3(s.metric)), mono(formatSigned(s.gap)), mono(`[${f3(s.ci_low)}, ${f3(s.ci_high)}]`)])}
          />
        ) : (
          <NaReason reason={r.diagnostics?.unavailable?.error_slices ?? "error slices were not computed"} />
        )}
      </Section>
    </div>
  );
}

function Validation({ r }: { r: Partial<MlResults> }) {
  const cv = r.cv;
  const lc = r.diagnostics?.learning_curve;
  const metricNames = cv ? Object.keys(cv.metrics_mean) : [];
  const lcSeries: ChartSeries[] = [
    { key: "train", label: "Training score", color: seriesColor(0) },
    { key: "val", label: "Cross-validated score", color: seriesColor(1) },
  ];
  return (
    <div className="space-y-4">
      {lc ? (
        <ChartCard title="Learning curve" description={`${lc.scoring} vs. training-set size, ${lc.folds}-fold CV on the development set.`} series={lcSeries} legendMark="line" table={{ columns: ["Train size", "Train mean", "Train std", "Validation mean", "Validation std"], rows: lc.train_sizes.map((n, i) => [n, lc.train_mean[i], lc.train_std[i], lc.validation_mean[i], lc.validation_std[i]]) }}>
          <XYLineChart ariaLabel="Learning curve" data={lc.train_sizes.map((n, i) => ({ n, train: lc.train_mean[i], val: lc.validation_mean[i] }))} xKey="n" series={lcSeries} format={f3} xLabel="Training samples" yLabel={lc.scoring} dots />
        </ChartCard>
      ) : (
        <Alert tone="neutral" title="Learning curve not available">{r.diagnostics?.unavailable?.learning_curve ?? "It was switched off for this experiment or is not defined for this task."}</Alert>
      )}
      <Section title="Cross-validation folds" description={cv ? `${cv.folds} ${cv.stratified ? "stratified " : ""}folds over the development set (the test set is never part of CV).` : undefined}>
        {cv ? (
          <>
            <MiniTable
              caption="Cross-validation folds"
              head={["Fold", "n train", "n test", ...metricNames]}
              align={["left", "right", "right", ...metricNames.map(() => "right" as const)]}
              rows={[
                ...cv.fold_results.map((f) => [mono(f.fold), mono(f.n_train), mono(f.n_test), ...metricNames.map((m) => <MetricValue key={m} align="right" value={f.metrics[m]} reason="This fold failed or the metric is undefined on it." />)]),
                [<span key="m" className="font-medium">mean ± std</span>, "", "", ...metricNames.map((m) => mono(`${f3(cv.metrics_mean[m])} ± ${f3(cv.metrics_std[m])}`))],
              ]}
            />
            {cv.selection_bias_note ? <Alert tone="warning" title="Selection bias">{cv.selection_bias_note}</Alert> : null}
          </>
        ) : (
          <NaReason reason="cross-validation was not run (folds = 0 or not applicable to this task)" />
        )}
      </Section>
      <Section title="Hyperparameter search" description={r.search ? `${r.search.method} search, selection by ${r.search.strategy} on ${r.search.scoring}; ${r.search.n_candidates} candidates, ${r.search.n_failed} failed.` : undefined}>
        {r.search ? (
          <MiniTable
            caption="Search candidates"
            head={["Rank", "Parameters", "Mean score", "Std", "Status"]}
            align={["left", "left", "right", "right", "left"]}
            rows={r.search.candidates.map((c) => [mono(c.rank ?? "–"), <code key="p" className="font-mono">{JSON.stringify(c.params)}</code>, <MetricValue key="s" align="right" value={c.mean_score} reason={c.error ?? "This candidate failed."} />, mono(f3(c.std_score)), c.failed ? <Badge variant="danger">failed</Badge> : c.rank === 1 ? <Badge variant="success">selected</Badge> : ""])}
          />
        ) : (
          <NaReason reason="no search was configured; the experiment used fixed hyperparameters" />
        )}
      </Section>
    </div>
  );
}

function Training({ r }: { r: Partial<MlResults> }) {
  const h = r.training_history ?? [];
  const s = r.training_summary;
  if (!s || h.length === 0) return <EmptyState compact title="No epoch-wise training history" description="Only iteratively trained neural models (the PyTorch MLP) record loss curves." />;
  const series: ChartSeries[] = [
    { key: "train_loss", label: "Training loss", color: seriesColor(0) },
    { key: "val_loss", label: "Validation loss", color: seriesColor(1) },
  ];
  return (
    <div className="space-y-4" data-testid="training-history">
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatTile label="Epochs run" value={`${s.epochs_run} / ${s.max_epochs}`} sub={s.stopped_early ? `stopped early (patience ${s.patience})` : "ran to the epoch limit"} />
        <StatTile label="Best epoch" value={s.best_epoch} sub={`selected on validation ${s.val_metric}; weights restored`} />
        <StatTile label="Device" value={s.device} sub={s.gpu_path_tested ? "GPU path exercised" : "GPU path not tested on this host"} />
        <StatTile label="Parameters" value={formatNumber(s.n_parameters)} sub={`loss: ${s.loss}`} />
      </div>
      <ChartCard title="Loss curves" description={`${s.loss} per epoch. The dashed marker is the best epoch.`} series={series} legendMark="line" table={{ columns: ["Epoch", "Train loss", "Validation loss", `Validation ${s.val_metric}`, "Learning rate"], rows: h.map((e) => [e.epoch, e.train_loss, e.val_loss, e.val_metric, e.lr]) }}>
        <XYLineChart ariaLabel="Loss curves" data={h as unknown as Record<string, unknown>[]} xKey="epoch" series={series} format={f3} xLabel="Epoch" yLabel="Loss" markers={[{ x: s.best_epoch, label: "best" }]} dots={h.length <= 40} />
      </ChartCard>
      <ChartCard title={`Validation ${s.val_metric}`} description="Monitored for early stopping." table={{ columns: ["Epoch", s.val_metric], rows: h.map((e) => [e.epoch, e.val_metric]) }}>
        <XYLineChart ariaLabel="Validation metric" data={h as unknown as Record<string, unknown>[]} xKey="epoch" series={[{ key: "val_metric", label: `Validation ${s.val_metric}`, color: seriesColor(2) }]} format={f3} xLabel="Epoch" yLabel={s.val_metric} markers={[{ x: s.best_epoch, label: "best" }]} dots={h.length <= 40} height={200} />
      </ChartCard>
    </div>
  );
}

function ModelTab({ ex, r }: { ex: MlExperimentDetail; r: Partial<MlResults> }) {
  const m = r.model;
  return (
    <div className="space-y-4">
      <Section
        title="Model artifact"
        description="Serialized pipeline (preprocessing + estimator). Load it only in an environment with the listed library versions."
        actions={
          ex.model_artifact_id ? (
            <DownloadButton path={`/ml/experiments/${ex.id}/model`} fallbackName={`${ex.algorithm}.joblib`}>
              Download model
            </DownloadButton>
          ) : (
            <Button size="sm" variant="secondary" disabled aria-label="Download model (no model artifact was stored for this experiment)">
              No model stored
            </Button>
          )
        }
      >
        {m ? (
          <>
            <KeyValue columns={3} items={[{ label: "SHA-256", value: <Mono value={m.model_sha256 ?? null} truncate={16} /> }, { label: "Size", value: formatBytes(m.model_size_bytes) }, { label: "Config checksum", value: <Mono value={r.config_checksum ?? null} /> }]} />
            <JsonViewer value={m} expandDepth={1} label="Model metadata" />
          </>
        ) : (
          <NaReason reason="no model metadata was recorded" />
        )}
      </Section>
      <div className="grid gap-4 xl:grid-cols-2">
        <Section title="Resolved hyperparameters">
          <JsonViewer value={r.params ?? {}} expandDepth={2} label="Hyperparameters" />
        </Section>
        <Section title="Dataset and split">
          <KeyValue
            columns={2}
            items={[
              { label: "Dataset", value: <span className="font-mono">{r.dataset?.name ?? ex.dataset_name}</span> },
              { label: "Dataset fingerprint", value: <Mono value={r.dataset?.fingerprint ?? null} /> },
              { label: "Train / validation / test", value: r.split ? mono(`${r.split.n_train} / ${r.split.n_validation} / ${r.split.n_test}`) : "n/a" },
              { label: "Test-set fingerprint", value: <Mono value={r.split?.test_fingerprint ?? null} /> },
              { label: "Stratified", value: r.split ? (r.split.stratified ? "yes" : "no") : "n/a" },
              { label: "Timing", value: r.timing_seconds ? Object.entries(r.timing_seconds).map(([k, v]) => `${k} ${formatSeconds(v)}`).join(" · ") : "n/a" },
            ]}
          />
        </Section>
      </div>
      <Section title="Experiment configuration">
        <JsonViewer value={ex.config} expandDepth={1} label="Experiment configuration" />
      </Section>
      <ManifestSection manifest={ex.manifest} />
    </div>
  );
}

export function MlExperimentPage({ id }: { id: string }) {
  const q = useMlExperiment(id);
  const algos = useMlAlgorithms();
  const router = useRouter();
  const confirm = useConfirm();
  const [tab, setTab] = useQueryParam("tab", "overview");
  const cancel = useApiMutation(() => api<unknown>(`/ml/experiments/${id}/cancel`, { method: "POST" }), { invalidate: [["ml"]], successMessage: "Cancellation requested" });
  const del = useApiMutation(() => api<void>(`/ml/experiments/${id}`, { method: "DELETE" }), { invalidate: [["ml", "list"], ["ml", "groups"], ["overview"]], successMessage: "Experiment deleted", onSuccess: () => router.push("/ml") });
  if (q.error && !q.data) {
    return (
      <>
        <PageHeader title="ML experiment" breadcrumbs={[{ label: "ML Laboratory", href: "/ml" }, { label: "Experiment" }]} />
        <ErrorState error={q.error} onRetry={() => void q.refetch()} />
      </>
    );
  }
  if (!q.data) return <LoadingState variant="detail" />;
  const ex = q.data;
  const r = ex.results && Object.keys(ex.results).length ? ex.results : null;
  const active = isActiveStatus(ex.status);
  const primary = ex.primary_metric;
  const primaryValue = primary ? (ex.task_type === "clustering" ? (r?.metrics?.clustering?.[primary] as number | null | undefined) : (r?.metrics?.test?.[primary] as number | null | undefined)) : null;
  const ci = primary ? r?.confidence_intervals?.[primary] : undefined;
  return (
    <div className="space-y-5">
      <PageHeader
        className="mb-0"
        title={ex.name}
        breadcrumbs={[{ label: "ML Laboratory", href: "/ml" }, { label: "Group", href: `/ml/groups/${ex.group_id}` }, { label: ex.algorithm }]}
        badges={
          <>
            <Badge variant="outline">{ex.task_type}</Badge>
            {ex.dataset_is_synthetic ? <SyntheticBadge /> : null}
          </>
        }
        description={
          <>
            Algorithm <span className="font-mono text-foreground">{ex.algorithm}</span> on dataset <span className="font-mono text-foreground">{ex.dataset_name}</span> · seed {ex.seed}
          </>
        }
        actions={
          <>
            <Button asChild variant="secondary">
              <Link href={`/ml/groups/${ex.group_id}`}>Compare within group</Link>
            </Button>
            <Button
              variant="destructive-outline"
              disabled={active || del.isPending}
              aria-label={active ? "Delete (cancel the running experiment first)" : "Delete experiment"}
              onClick={async () => {
                if (await confirm({ title: "Delete this experiment?", description: "Its results and stored model are removed.", destructive: true, confirmLabel: "Delete" })) del.mutate();
              }}
            >
              <Trash2 /> Delete
            </Button>
          </>
        }
      />
      <JobBanner status={ex.status} error={ex.error} startedAt={ex.started_at} finishedAt={ex.finished_at} onCancel={() => cancel.mutate()} cancelling={cancel.isPending} cancelRequested={ex.cancel_requested} noun="experiment" />
      {r ? (
        <>
          <NotesList notes={r.warnings} title="Warnings" tone="warning" />
          <NotesList notes={r.notes} title="Notes" tone="info" />
          <Tabs value={tab} onValueChange={setTab}>
            <TabsList>
              <TabsTrigger value="overview">Overview</TabsTrigger>
              {ex.task_type !== "clustering" ? <TabsTrigger value="diagnostics">{ex.task_type === "regression" ? "Residuals" : "Curves & calibration"}</TabsTrigger> : null}
              {ex.task_type !== "clustering" ? <TabsTrigger value="importance">Importance & slices</TabsTrigger> : null}
              {ex.task_type !== "clustering" ? <TabsTrigger value="validation">Validation & search</TabsTrigger> : null}
              <TabsTrigger value="training">Training history</TabsTrigger>
              <TabsTrigger value="model">Model & config</TabsTrigger>
            </TabsList>
            <TabsContent value="overview" className="space-y-4">
              {ex.task_type === "clustering" ? (
                <Clustering r={r} />
              ) : (
                <>
                  <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
                    <StatTile label={`Test ${primary ?? "metric"} (primary)`} value={<MetricValue value={primaryValue} reason="The primary metric could not be computed." />} sub={ci ? `95% CI [${f3(ci.ci_low)}, ${f3(ci.ci_high)}] · n=${ci.n}` : "no confidence interval"} />
                    <StatTile label={`CV ${primary ?? "metric"}`} value={primary && r.cv?.metrics_mean?.[primary] !== undefined ? f3(r.cv.metrics_mean[primary]) : "n/a"} sub={primary && r.cv?.metrics_std?.[primary] !== undefined ? `± ${f3(r.cv.metrics_std[primary])} over ${r.cv.folds} folds` : "cross-validation not available"} />
                    <StatTile label="Samples" value={r.split ? formatNumber(r.split.n_train + r.split.n_validation + r.split.n_test) : "n/a"} sub={r.split ? `train ${r.split.n_train} · validation ${r.split.n_validation} · test ${r.split.n_test}` : null} />
                    <StatTile label="Training time" value={formatSeconds(r.timing_seconds?.final_fit)} sub={r.training_summary ? `${r.training_summary.epochs_run} epochs on ${r.training_summary.device}` : "final fit on the development set"} />
                  </div>
                  <MetricsTable r={r} primary={primary} higher={algos.data?.higher_is_better ?? {}} />
                  {ex.task_type === "classification" && r.metrics?.test?.confusion_matrix ? (
                    <Section title="Confusion matrix" description="Test set. Rows are true classes, columns predicted classes.">
                      <Heatmap ariaLabel="Confusion matrix (overview)" rows={r.metrics.test.labels ?? []} cols={r.metrics.test.labels ?? []} values={r.metrics.test.confusion_matrix} format={(v) => formatNumber(v)} rowTitle="true ↓ / predicted →" />
                    </Section>
                  ) : null}
                </>
              )}
            </TabsContent>
            <TabsContent value="diagnostics" className="space-y-4">
              {ex.task_type === "classification" ? <Classification r={r} /> : <Regression r={r} />}
            </TabsContent>
            <TabsContent value="importance">
              <Importance r={r} />
            </TabsContent>
            <TabsContent value="validation">
              <Validation r={r} />
            </TabsContent>
            <TabsContent value="training">
              <Training r={r} />
            </TabsContent>
            <TabsContent value="model">
              <ModelTab ex={ex} r={r} />
            </TabsContent>
          </Tabs>
        </>
      ) : (
        <EmptyState compact title={active ? "Training in progress" : "This experiment produced no results"} description={active ? "Metrics and diagnostics appear when the job completes." : (ex.error ?? "The job ended without storing results.")} />
      )}
    </div>
  );
}
