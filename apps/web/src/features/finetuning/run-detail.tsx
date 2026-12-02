"use client";

import { Trash2 } from "lucide-react";
import { useRouter } from "next/navigation";
import * as React from "react";

import { ChartCard, seriesColor, type ChartSeries } from "@/components/charts";
import { XYLineChart } from "@/components/charts/lab-charts";
import { useConfirm } from "@/components/shared/confirm-dialog";
import { JsonViewer } from "@/components/shared/json-viewer";
import { MetricValue } from "@/components/shared/metric-value";
import { KeyValue, Mono, StatTile, TextBlock } from "@/components/shared/misc";
import { PageHeader } from "@/components/shared/page-header";
import { SyntheticBadge } from "@/components/shared/provenance";
import { EmptyState, ErrorState, LoadingState } from "@/components/shared/states";
import { Alert } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { api } from "@/lib/api/client";
import { isActiveStatus, useApiMutation } from "@/lib/api/hooks";
import { useFtRun, type FtComparisonMetric, type FtEstimate, type FtEval, type FtRunDetail } from "@/lib/api/labs/finetuning";
import { formatBytes, formatNumber, formatPercent, formatPValue, formatScore, formatSeconds, formatSigned } from "@/lib/format";

import { JobBanner, ManifestSection, MiniTable, NaReason, NotesList, Section } from "../labs/common";
import { ExecutedOn } from "./finetuning-page";

const f4 = (v: number | null | undefined) => formatScore(v, 4);
const mono = (v: React.ReactNode) => <span className="font-mono whitespace-nowrap tabular">{v}</span>;
const est = (e: FtEstimate | undefined | null) => (e && e.estimate !== null ? `${f4(e.estimate)} [${f4(e.ci_low)}, ${f4(e.ci_high)}]` : "n/a");

function Verdict({ m }: { m: FtComparisonMetric }) {
  if (m.improved === null || m.delta === null) return <Badge variant="outline">not comparable</Badge>;
  if (m.improved) return <Badge variant="success">improved</Badge>;
  const excludesZero = m.ci_low !== null && m.ci_high !== null && (m.ci_low > 0 || m.ci_high < 0);
  return excludesZero ? <Badge variant="danger">worse</Badge> : <Badge variant="neutral">inconclusive</Badge>;
}

function Curves({ run }: { run: FtRunDetail }) {
  const h = run.history;
  if (h.length === 0) return <EmptyState compact title={isActiveStatus(run.status) ? "Waiting for the first training step" : "No training history was recorded"} description={isActiveStatus(run.status) ? "Loss curves update while the job runs." : (run.error ?? undefined)} />;
  const loss: ChartSeries[] = [
    { key: "train_loss", label: "Training loss", color: seriesColor(0) },
    { key: "eval_loss", label: "Validation loss", color: seriesColor(1) },
  ];
  const best = run.metrics?.best_step;
  const extras = Array.from(new Set(h.flatMap((p) => Object.keys(p.extra ?? {}))));
  const rows = h.map((p) => ({ ...p, ...p.extra })) as unknown as Record<string, unknown>[];
  const nEval = h.filter((p) => p.eval_loss !== null).length;
  return (
    <div className="grid gap-4 xl:grid-cols-2" data-testid="loss-charts">
      <ChartCard title="Training and validation loss" description={`Per optimizer step. Validation loss is evaluated every few steps (${nEval} points)${best ? `; the dashed marker is the best checkpoint (step ${best})` : ""}.`} series={loss} legendMark="line" table={{ columns: ["Step", "Epoch", "Train loss", "Validation loss"], rows: h.map((p) => [p.step, p.epoch, p.train_loss, p.eval_loss]) }}>
        <XYLineChart ariaLabel="Training and validation loss" data={rows} xKey="step" series={loss} format={(v) => formatScore(v, 3)} xLabel="Step" yLabel="Loss" connectNulls markers={best ? [{ x: best, label: "best" }] : undefined} height={260} />
      </ChartCard>
      <ChartCard title="Learning rate" description="Schedule actually applied by the optimizer." table={{ columns: ["Step", "Learning rate"], rows: h.map((p) => [p.step, p.learning_rate]) }}>
        <XYLineChart ariaLabel="Learning rate" data={rows} xKey="step" series={[{ key: "learning_rate", label: "Learning rate", color: seriesColor(2) }]} format={(v) => (v === null || v === undefined ? "n/a" : v.toExponential(1))} xLabel="Step" yLabel="Learning rate" domain={[0, "auto"]} height={260} />
      </ChartCard>
      {extras.map((k, i) => (
        <ChartCard key={k} title={`Training ${k.replace(/_/g, " ")}`} description="Logged by the DPO loop on training batches." table={{ columns: ["Step", k], rows: h.map((p) => [p.step, p.extra?.[k] ?? null]) }}>
          <XYLineChart ariaLabel={k} data={rows} xKey="step" series={[{ key: k, label: k.replace(/_/g, " "), color: seriesColor(3 + i) }]} format={(v) => formatScore(v, 3)} xLabel="Step" yLabel={k.replace(/_/g, " ")} dots height={220} />
        </ChartCard>
      ))}
    </div>
  );
}

function DataReport({ run }: { run: FtRunDetail }) {
  const d = run.data_report;
  if (!d) return <Section title="Data report"><NaReason reason="no data report yet (the run has not prepared its data)" /></Section>;
  const splits = Object.keys(d.splits);
  const t = d.template;
  return (
    <Section title="Data report" testId="data-report" badges={d.is_synthetic ? <SyntheticBadge what="dataset" /> : null} description={`${d.kind} data · ${formatNumber(d.n_records)} records · split source: ${d.split_source}`}>
      <NotesList notes={d.warnings} title="Data warnings" tone="warning" />
      <MiniTable
        caption="Data report by split"
        head={["Split", "Records", "Exact duplicates found / removed", "Duplicate prompt groups", "Kept after tokenization", "Truncated", "Dropped", "Token length mean / p95 / max", "Unknown-token rate"]}
        align={["left", "right", "right", "right", "right", "right", "right", "right", "right"]}
        rows={splits.map((s) => {
          const dup = d.duplicates?.[s];
          const tok = d.tokenization?.[s];
          return [
            <span key="s" className="font-medium">{s}</span>,
            mono(d.splits[s]),
            mono(dup ? `${dup.exact_rows_found} / ${dup.exact_rows_removed}` : "n/a"),
            mono(dup?.duplicate_prompt_groups ?? "n/a"),
            mono(tok ? `${tok.n_kept} / ${tok.n_examples}` : "n/a"),
            <span key="t" className={tok?.n_truncated ? "font-mono text-warning" : "font-mono"}>{tok?.n_truncated ?? "n/a"}</span>,
            mono(tok?.n_dropped ?? "n/a"),
            mono(tok ? `${formatNumber(tok.token_length.mean, 1)} / ${tok.token_length.p95} / ${tok.token_length.max} (limit ${tok.max_length})` : "n/a"),
            mono(tok ? formatPercent(tok.unk_token_rate) : "n/a"),
          ];
        })}
      />
      <div className="grid gap-4 xl:grid-cols-2">
        <div className="space-y-2">
          <h3 className="text-xs font-semibold">Train / test contamination</h3>
          {d.contamination.total > 0 ? (
            <Alert tone="warning" title={`${d.contamination.total} test prompt(s) also appear in the training data`}>
              Action: {d.contamination.action}; {d.contamination.dropped_from_training} dropped from training. A contaminated test set overstates the improvement.
            </Alert>
          ) : (
            <p className="text-sm text-muted-foreground">No overlap found between training and held-out prompts (action on overlap: {d.contamination.action}).</p>
          )}
          {d.contamination.checks?.length ? <JsonViewer value={d.contamination.checks} expandDepth={1} label="Contamination checks" /> : null}
        </div>
        <div className="space-y-2">
          <h3 className="flex items-center gap-2 text-xs font-semibold">Chat template validation {t ? t.ok ? <Badge variant="success">ok</Badge> : <Badge variant="danger">problems found</Badge> : null}</h3>
          {t ? (
            <>
              <p className="text-xs text-muted-foreground">
                Source: {t.template_source} · renders: {t.renders ? "yes" : "no"} · {Object.entries(t).filter(([, v]) => typeof v === "boolean").filter(([k]) => !["ok", "renders"].includes(k)).map(([k, v]) => `${k.replace(/_/g, " ")}: ${v ? "yes" : "no"}`).join(" · ")}
              </p>
              {t.issues?.length ? <NotesList notes={t.issues} title="Template issues" tone="warning" /> : null}
              {t.rendered_example ? <TextBlock className="max-h-40 text-xs">{t.rendered_example}</TextBlock> : null}
            </>
          ) : (
            <NaReason reason="the template was not validated" />
          )}
        </div>
      </div>
    </Section>
  );
}

function Evaluation({ run }: { run: FtRunDetail }) {
  const c = run.comparison;
  const base = run.base_eval;
  const tuned = run.tuned_eval;
  if (!base && !tuned) return <Section title="Base vs fine-tuned evaluation"><NaReason reason={isActiveStatus(run.status) ? "evaluation runs after training" : "no held-out evaluation was produced"} /></Section>;
  const pref = base?.kind === "preference" || tuned?.kind === "preference";
  const estOf = (e: FtEval | null, metric: string): string => {
    if (!e) return "n/a";
    const key = metric === "loss" ? "example_loss" : metric;
    const v = (e as unknown as Record<string, unknown>)[key];
    return v && typeof v === "object" ? est(v as FtEstimate) : typeof v === "number" ? f4(v) : "n/a";
  };
  const tunedById = new Map((tuned?.examples ?? []).map((x) => [x.id, x]));
  return (
    <>
      <Section title="Base vs fine-tuned on the same held-out set" testId="ft-comparison" description={`Both models are scored on identical ${base?.n_examples ?? tuned?.n_examples ?? "n/a"} held-out examples; the difference is tested on paired per-example values. “Inconclusive” means the interval includes zero.`}>
        {c ? (
          <>
            <MiniTable
              caption="Paired comparison of base and fine-tuned model"
              head={["Metric", "Base [95% CI]", "Fine-tuned [95% CI]", "Δ (tuned − base)", "95% CI of Δ", "p-value", "Test", "Wins tuned / base", "Verdict"]}
              align={["left", "right", "right", "right", "right", "right", "left", "right", "left"]}
              rows={c.metrics.map((m) => [
                <span key="m" className="font-mono font-medium">{m.metric} <span className="font-sans font-normal text-subtle-foreground">({m.higher_is_better ? "higher" : "lower"} is better)</span></span>,
                mono(estOf(base, m.metric)),
                mono(estOf(tuned, m.metric)),
                mono(formatSigned(m.delta, 4)),
                mono(m.ci_low === null ? "n/a" : `[${formatSigned(m.ci_low, 4)}, ${formatSigned(m.ci_high, 4)}]`),
                mono(formatPValue(m.p_value)),
                <span key="t" className="text-muted-foreground">{m.test.replace(/_/g, " ")} · n={m.n_pairs}</span>,
                mono(`${m.wins_tuned} / ${m.wins_base}`),
                <Verdict key="v" m={m} />,
              ])}
            />
            {c.mcnemar && c.mcnemar_metric ? <p className="text-xs text-muted-foreground">McNemar on {c.mcnemar_metric}: {c.mcnemar.discordant} discordant pairs (only base correct {c.mcnemar.only_a_correct}, only tuned correct {c.mcnemar.only_b_correct}), p = {formatPValue(c.mcnemar.p_value)}.</p> : null}
            <NotesList notes={c.notes} title="Comparison notes" tone="info" />
          </>
        ) : (
          <NaReason reason="no paired comparison was produced" />
        )}
        {!pref ? (
          <KeyValue
            columns={4}
            items={[
              { label: "Base perplexity", value: mono(formatNumber(base?.perplexity, 2)) },
              { label: "Fine-tuned perplexity", value: mono(formatNumber(tuned?.perplexity, 2)) },
              { label: "Held-out tokens", value: mono(formatNumber(tuned?.n_tokens ?? base?.n_tokens)) },
              { label: "Generation", value: tuned?.generated ? "greedy decoding of each test prompt" : "not generated (loss only)" },
            ]}
          />
        ) : null}
      </Section>
      {pref ? (
        <Section title="DPO preference metrics" testId="dpo-metrics" description="Preference accuracy = share of held-out pairs where the model assigns the chosen response a higher log-probability than the rejected one; margin = mean log-probability difference.">
          <MiniTable
            caption="Preference metrics"
            head={["Model", "Preference accuracy [95% CI]", "Preference margin [95% CI]", "Mean log p(chosen)", "Mean log p(rejected)", "Pairs"]}
            align={["left", "right", "right", "right", "right", "right"]}
            rows={[base, tuned].filter((e): e is FtEval => !!e).map((e) => [<span key="l" className="font-medium">{e.label === "base" ? "Base (reference)" : "Fine-tuned"}</span>, mono(est(e.preference_accuracy)), mono(est(e.preference_margin)), mono(formatNumber(e.chosen_logprob, 3)), mono(formatNumber(e.rejected_logprob, 3)), mono(e.n_examples)])}
          />
          <NotesList notes={[...(base?.notes ?? []), ...(run.metrics?.dpo_backend ? [`DPO backend: ${run.metrics.dpo_backend.backend} (${run.metrics.dpo_backend.reason}).`] : [])]} title="Notes" tone="info" />
        </Section>
      ) : (
        <Section title="Sample predictions" testId="sample-predictions" description={`First ${Math.min(20, base?.examples?.length ?? tuned?.examples?.length ?? 0)} held-out examples: reference completion and what each model generated.`}>
          <MiniTable
            caption="Sample predictions"
            maxHeight
            empty="No example predictions were stored."
            head={["Example", "Reference", "Base prediction", "Fine-tuned prediction", "Token F1 base → tuned", "Loss base → tuned"]}
            align={["left", "left", "left", "left", "right", "right"]}
            rows={(base?.examples ?? tuned?.examples ?? []).slice(0, 20).map((b) => {
              const t = tunedById.get(b.id);
              const bx = base ? b : null;
              return [mono(b.id), <span key="r" className="font-mono">{b.reference ?? "n/a"}</span>, <span key="b" className="font-mono text-muted-foreground">{bx?.prediction ?? "n/a"}</span>, <span key="t" className="font-mono">{t?.prediction ?? "n/a"}</span>, mono(`${formatScore(bx?.token_f1, 2)} → ${formatScore(t?.token_f1, 2)}`), mono(`${formatScore(bx?.loss, 2)} → ${formatScore(t?.loss, 2)}`)];
            })}
          />
        </Section>
      )}
    </>
  );
}

export function FinetuningRunPage({ id }: { id: string }) {
  const q = useFtRun(id);
  const router = useRouter();
  const confirm = useConfirm();
  const cancel = useApiMutation(() => api<unknown>(`/finetuning/runs/${id}/cancel`, { method: "POST" }), { invalidate: [["finetuning"]], successMessage: "Cancellation requested" });
  const del = useApiMutation(() => api<void>(`/finetuning/runs/${id}`, { method: "DELETE" }), { invalidate: [["finetuning", "list"], ["overview"]], successMessage: "Run deleted", onSuccess: () => router.push("/finetuning") });
  const crumbs = [{ label: "Fine-Tuning", href: "/finetuning" }, { label: q.data?.name ?? "Run" }];
  if (q.error && !q.data) {
    return (
      <>
        <PageHeader title="Fine-tuning run" breadcrumbs={crumbs} />
        <ErrorState error={q.error} onRetry={() => void q.refetch()} />
      </>
    );
  }
  if (!q.data) return <LoadingState variant="detail" />;
  const run = q.data;
  const active = isActiveStatus(run.status);
  const m = run.metrics ?? {};
  const p = run.parameters;
  const mp = m.mixed_precision;
  const mem = m.memory;
  return (
    <div className="space-y-5">
      <PageHeader
        className="mb-0"
        title={run.name}
        breadcrumbs={crumbs}
        badges={
          <>
            <Badge variant="outline" className="uppercase">{run.method}</Badge>
            {run.is_synthetic_demo ? <SyntheticBadge what="dataset" /> : null}
            <ExecutedOn device={run.executed_on} />
          </>
        }
        description={<>Base model <span className="font-mono text-foreground">{run.base_model ?? "n/a"}</span></>}
        actions={
          <Button
            variant="destructive-outline"
            disabled={active || del.isPending}
            aria-label={active ? "Delete (cancel the running job first)" : "Delete run"}
            onClick={async () => {
              if (await confirm({ title: "Delete this fine-tuning run?", description: "Its history, checkpoints and files are removed.", destructive: true, confirmLabel: "Delete" })) del.mutate();
            }}
          >
            <Trash2 /> Delete
          </Button>
        }
      />
      {run.is_synthetic_demo && run.disclaimer ? (
        <Alert tone="warning" title="Synthetic tiny-model demonstration">
          <span data-testid="ft-disclaimer">{run.disclaimer}</span>
        </Alert>
      ) : null}
      <JobBanner status={run.status} error={run.error} done={run.progress?.step} total={run.progress?.total_steps} stage={run.progress?.stage} startedAt={run.started_at} finishedAt={run.finished_at} onCancel={() => cancel.mutate()} cancelling={cancel.isPending} cancelRequested={run.cancel_requested} noun="training run" />
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4" data-testid="ft-tiles">
        <StatTile label="Trainable / total parameters" value={p ? `${formatNumber(p.trainable)} / ${formatNumber(p.total)}` : "n/a"} sub={p ? `${p.trainable_percent.toFixed(2)}% trainable${p.adapter ? ` · adapter ${formatNumber(p.adapter)} · base ${formatNumber(p.base_total)}${m.lora_base_weights_unchanged === true ? " (base weights verified unchanged)" : ""}` : ""}` : "known once the model is built"} />
        <StatTile label="Best validation loss" value={<MetricValue value={typeof m.best_eval_loss === "number" ? m.best_eval_loss : (run.summary?.best_eval_loss ?? null)} reason="No evaluation step has completed." />} sub={m.best_step ? `at step ${m.best_step}${m.loaded_best_checkpoint ? " · best checkpoint loaded at the end" : ""}` : "no best checkpoint yet"} />
        <StatTile label="Training duration" value={formatSeconds(m.train_duration_s)} sub={`total ${formatSeconds(m.total_duration_s)} incl. data preparation and evaluation · ${m.steps ?? run.progress?.step ?? 0} of ${m.planned_steps ?? run.progress?.total_steps ?? "n/a"} steps${m.stopped_early ? ` · stopped early (${m.stop_reason})` : ""}`} />
        <StatTile label="Peak memory (RSS)" value={mem?.peak_rss_mb !== null && mem?.peak_rss_mb !== undefined ? `${formatNumber(mem.peak_rss_mb, 0)} MB` : "n/a"} sub={<>GPU peak: {mem?.gpu_peak_memory_mb !== null && mem?.gpu_peak_memory_mb !== undefined ? `${formatNumber(mem.gpu_peak_memory_mb, 0)} MB` : <NaReason reason={mem?.gpu_memory_reason ?? mem?.rss_reason ?? "not measured"} />}</>} />
        <StatTile label="Mixed precision" value={mp ? (mp.applied ? `applied (${mp.dtype})` : "not applied") : "n/a"} sub={mp ? `requested: ${mp.requested}${mp.reason ? ` · ${mp.reason}` : ""}` : "reported when training starts"} />
        <StatTile label="Schedule" value={m.epochs !== undefined ? `${m.epochs} epochs` : "n/a"} sub={`effective batch size ${m.effective_batch_size ?? "n/a"} · ${m.warmup_steps ?? "n/a"} warm-up steps`} />
        <StatTile label="Executed on" value={run.executed_on ?? "n/a"} sub={String(m.model?.architecture ?? run.base_model ?? "")} />
        <StatTile label="Held-out result" value={run.comparison ? (run.comparison.metrics.every((x) => x.improved) ? "improved" : run.comparison.metrics.some((x) => x.improved) ? "mixed" : "not improved") : "n/a"} sub={run.comparison ? `${run.comparison.n_pairs} paired examples · details below` : "available after evaluation"} />
      </div>
      <Curves run={run} />
      <Evaluation run={run} />
      <Section title="Checkpoints" testId="checkpoints" description="Files written by this run. The best checkpoint is the one with the lowest validation loss.">
        <MiniTable
          caption="Checkpoints"
          empty={active ? "No checkpoint has been written yet." : "This run stored no checkpoints."}
          head={["Step", "Epoch", "", "Train loss", "Validation loss", "Size", "SHA-256", "On disk"]}
          align={["left", "right", "left", "right", "right", "right", "left", "left"]}
          rows={run.checkpoints.map((c) => [mono(c.step), mono(c.epoch ?? "n/a"), c.is_best ? <Badge key="b" variant="success">best</Badge> : "", mono(f4(c.metrics.train_loss)), mono(f4(c.metrics.eval_loss)), mono(formatBytes(c.size_bytes)), <Mono key="s" value={c.sha256} truncate={16} />, c.exists ? "yes" : <span key="e" className="text-warning">removed (keep_last_k)</span>])}
        />
      </Section>
      <DataReport run={run} />
      <div className="grid gap-4 xl:grid-cols-2">
        <Section title="Configuration">
          <JsonViewer value={run.config} expandDepth={1} label="Run configuration" />
        </Section>
        <Section title="Hardware">
          {run.hardware ? <JsonViewer value={run.hardware} expandDepth={1} label="Hardware" /> : <NaReason reason="recorded when the run starts" />}
        </Section>
      </div>
      <ManifestSection manifest={run.manifest} />
    </div>
  );
}
