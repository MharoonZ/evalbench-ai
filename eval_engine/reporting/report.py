"""Report generation: JSON, JSONL, CSV, Markdown, HTML and optional PDF."""

from __future__ import annotations

import csv
import html
import io
import json
from typing import Any

from eval_engine.core.types import MetricKind, RunResult, SampleResult

FORMATS = ("json", "jsonl", "csv", "md", "html", "pdf")
CONTENT_TYPES = {
    "json": "application/json",
    "jsonl": "application/x-ndjson",
    "csv": "text/csv",
    "md": "text/markdown",
    "html": "text/html",
    "pdf": "application/pdf",
}

LIMITATIONS = [
    "Deterministic metrics measure agreement with the reference answers of this dataset version only.",
    "Model-based (LLM judge) metrics are estimates produced by another model; they can be biased and are not verified ground truth.",
    "Failed, unsupported and missing-data results are excluded from means and reported as counts; they are never scored as zero.",
    "Confidence intervals are percentile bootstrap intervals over samples and do not capture run-to-run model nondeterminism.",
    "Token counts flagged as estimated use a ~4 characters/token heuristic; costs derived from them are approximate.",
]


class ReportUnavailable(RuntimeError):
    pass


def _fmt(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _uses_mock(run: RunResult) -> bool:
    return any(m.provider == "mock" for m in run.spec.models)


def report_payload(run: RunResult, objective: str | None = None) -> dict[str, Any]:
    spec = run.spec
    failures: dict[str, dict[str, int]] = {name: dict(s.failure_categories) for name, s in run.summaries.items()}
    return {
        "report_version": 1,
        "objective": objective or spec.task.description or f"Evaluate {len(spec.models)} model(s) on task '{spec.task.name}'",
        "run": {
            "run_id": spec.run_id,
            "name": spec.name,
            "status": run.status.value,
            "status_reason": run.status_reason,
            "started_at": run.started_at.isoformat() if run.started_at else None,
            "finished_at": run.finished_at.isoformat() if run.finished_at else None,
            "seed": spec.seed,
            "concurrency": spec.concurrency,
            "config_sha256": spec.config_checksum(),
        },
        "synthetic_notice": "This run used the deterministic MOCK provider. Outputs are synthetic and do not describe any real model."
        if _uses_mock(run)
        else None,
        "dataset": {
            "name": spec.dataset_name,
            "version": spec.dataset_version,
            "sha256": spec.dataset_fingerprint,
            "sample_count": len({r.sample_id for r in run.results}),
        },
        "task": spec.task.model_dump(mode="json"),
        "models": [m.model_dump(mode="json") for m in spec.models],
        "metric_definitions": _metric_definitions(run),
        "aggregate_results": {name: s.model_dump(mode="json") for name, s in run.summaries.items()},
        "failure_classification": failures,
        "sample_results": [_sample_row(r, full=True) for r in run.results],
        "limitations": LIMITATIONS,
        "manifest": run.manifest,
        "reproduction": reproduction_instructions(run),
    }


def _metric_definitions(run: RunResult) -> list[dict[str, Any]]:
    from eval_engine.scorers.base import get_scorer_class

    out = []
    for spec in run.spec.task.scorers:
        cls = get_scorer_class(spec.name)
        out.append(
            {
                "key": spec.key,
                "scorer": spec.name,
                "kind": cls.kind.value,
                "description": cls.description,
                "normalized": cls.normalized,
                "higher_is_better": cls.higher_is_better,
                "weight": spec.weight,
                "params": spec.params,
            }
        )
    return out


def reproduction_instructions(run: RunResult) -> list[str]:
    git = (run.manifest.get("git") or {}).get("commit")
    steps = [
        f"git checkout {git}" if git else "check out the commit recorded in the manifest (not available for this run)",
        "uv sync  # installs the locked dependency versions",
        f"verify the dataset fingerprint equals {run.spec.dataset_fingerprint}",
        "save the `task`, `models`, `dataset` and `run` sections of this report as a YAML/JSON run config",
        f"evalbench run --config <config> --seed {run.spec.seed}",
        f"the resulting config checksum must equal {run.spec.config_checksum()}",
    ]
    if not _uses_mock(run):
        steps.append("remote models may be nondeterministic even with a fixed seed; expect small differences")
    return steps


def _sample_row(r: SampleResult, full: bool = False) -> dict[str, Any]:
    row: dict[str, Any] = {
        "sample_id": r.sample_id,
        "model": r.model_name,
        "status": r.status.value,
        "passed": r.passed,
        "failure_category": r.failure_category.value if r.failure_category else None,
        "error": r.error,
        "output": r.response.output_text if r.response else None,
        "latency_ms": r.response.timing.latency_ms if r.response else None,
        "input_tokens": r.response.usage.input_tokens if r.response else None,
        "output_tokens": r.response.usage.output_tokens if r.response else None,
        "tokens_estimated": r.response.usage.estimated if r.response else None,
        "cost_usd": r.cost_usd,
        "attempts": r.attempts,
    }
    if full:
        row["prompt"] = r.prompt
        row["metrics"] = [m.model_dump(mode="json") for m in r.metrics]
    else:
        for m in r.metrics:
            row[f"metric.{m.metric}"] = m.value
            row[f"metric.{m.metric}.status"] = m.status.value
    return row


def to_json(run: RunResult, **kw: Any) -> str:
    return json.dumps(report_payload(run, **kw), indent=2, ensure_ascii=False, default=str)


def to_jsonl(run: RunResult) -> str:
    return "".join(json.dumps(_sample_row(r, full=True), ensure_ascii=False, default=str) + "\n" for r in run.results)


def to_csv(run: RunResult) -> str:
    rows = [_sample_row(r) for r in run.results]
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        # neutralize spreadsheet formula injection from model output
        safe = {k: ("'" + v if isinstance(v, str) and v[:1] in "=+-@\t\r" else v) for k, v in row.items()}
        writer.writerow(safe)
    return buf.getvalue()


def _md_escape(text: Any) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def to_markdown(run: RunResult, **kw: Any) -> str:
    p = report_payload(run, **kw)
    lines = [f"# Evaluation report: {p['run']['name'] or p['run']['run_id']}", ""]
    if p["synthetic_notice"]:
        lines += [f"> **Synthetic data.** {p['synthetic_notice']}", ""]
    lines += [
        f"**Objective:** {p['objective']}",
        "",
        f"- Run: `{p['run']['run_id']}` — status **{p['run']['status']}**" + (f" ({p['run']['status_reason']})" if p["run"]["status_reason"] else ""),
        f"- Dataset: `{p['dataset']['name']}` v{p['dataset']['version']} — {p['dataset']['sample_count']} samples — sha256 `{p['dataset']['sha256']}`",
        f"- Seed: {p['run']['seed']} — config sha256 `{p['run']['config_sha256']}`",
        f"- Started: {p['run']['started_at']} — finished: {p['run']['finished_at']}",
        "",
        "## Models",
        "",
        "| Name | Provider | Model id | Revision | Temperature | Max tokens |",
        "|---|---|---|---|---|---|",
    ]
    for m in p["models"]:
        lines.append(f"| {_md_escape(m['name'])} | {m['provider']} | {_md_escape(m['model_id'])} | {m.get('revision') or '—'} | {m.get('temperature')} | {m['max_output_tokens']} |")
    lines += ["", "## Metric definitions", "", "| Metric | Kind | Higher is better | Weight | Description |", "|---|---|---|---|---|"]
    for d in p["metric_definitions"]:
        lines.append(f"| {d['key']} | {d['kind']} | {'yes' if d['higher_is_better'] else 'no'} | {d['weight']} | {_md_escape(d['description'])} |")
    lines += ["", "## Aggregate results", ""]
    metric_keys = [d["key"] for d in p["metric_definitions"]]
    lines.append("| Model | Completed | Failed | Pass rate | Composite | " + " | ".join(metric_keys) + " | p50 latency (ms) | Cost (USD) |")
    lines.append("|---|---|---|---|---|" + "---|" * len(metric_keys) + "---|---|")
    for name, s in run.summaries.items():
        cells = []
        for key in metric_keys:
            agg = s.metrics.get(key)
            if agg is None or agg.mean is None:
                cells.append("n/a")
            else:
                tag = "~" if agg.kind == MetricKind.MODEL_BASED else ""
                cells.append(f"{tag}{agg.mean:.3f} [{_fmt(agg.ci_low)}, {_fmt(agg.ci_high)}] (n={agg.n_ok})")
        lines.append(
            f"| {_md_escape(name)} | {s.n_completed}/{s.n_samples} | {s.n_failed} | {_fmt(s.pass_rate)} | {_fmt(s.composite_score)} | "
            + " | ".join(cells)
            + f" | {_fmt(s.latency_ms_p50, 1)} | {_fmt(s.cost_usd, 6)} |"
        )
    lines += ["", "Values are `mean [95% bootstrap CI] (n valid)`. `~` marks model-based estimates.", ""]
    extra = sorted({k for s in run.summaries.values() for k in s.metrics} - set(metric_keys))
    if extra:
        lines += ["### Dataset-level metrics", "", "| Model | " + " | ".join(extra) + " |", "|---|" + "---|" * len(extra)]
        for name, s in run.summaries.items():
            lines.append(f"| {_md_escape(name)} | " + " | ".join(_fmt(s.metrics[k].mean) if k in s.metrics else "n/a" for k in extra) + " |")
        lines.append("")
    lines += ["## Failure classification", ""]
    if any(p["failure_classification"].values()):
        for name, cats in p["failure_classification"].items():
            for cat, n in sorted(cats.items()):
                lines.append(f"- {name}: {n} × `{cat}`")
    else:
        lines.append("No failed cells.")
    lines += ["", "## Sample-level results", "", "| Sample | Model | Status | Passed | Output | " + " | ".join(metric_keys) + " |", "|---|---|---|---|---|" + "---|" * len(metric_keys)]
    for r in run.results:
        values = []
        for key in metric_keys:
            m = r.metric(key)
            values.append("—" if m is None else (_fmt(m.value) if m.value is not None else m.status.value))
        output = (r.response.output_text if r.response and r.response.output_text else r.error or "")[:80]
        lines.append(f"| {_md_escape(r.sample_id)} | {_md_escape(r.model_name)} | {r.status.value} | {r.passed} | {_md_escape(output)} | " + " | ".join(values) + " |")
    lines += ["", "## Limitations", ""] + [f"- {x}" for x in p["limitations"]]
    lines += ["", "## Reproduction", ""] + [f"{i}. {x}" for i, x in enumerate(p["reproduction"], 1)]
    lines += ["", "## Manifest", "", "```json", json.dumps(p["manifest"], indent=2, default=str), "```", ""]
    return "\n".join(lines)


_CSS = """
body{font:14px/1.5 system-ui,-apple-system,Segoe UI,sans-serif;color:#111827;max-width:1100px;margin:2rem auto;padding:0 1rem}
h1{font-size:1.5rem}h2{font-size:1.15rem;margin-top:2rem;border-bottom:1px solid #e5e7eb;padding-bottom:.3rem}
table{border-collapse:collapse;width:100%;margin:.75rem 0;font-size:13px}th,td{border:1px solid #e5e7eb;padding:.35rem .55rem;text-align:left;vertical-align:top}
th{background:#f9fafb}code,pre{font-family:ui-monospace,Menlo,monospace;font-size:12px}pre{background:#f9fafb;padding:.75rem;overflow:auto}
.notice{background:#fffbeb;border:1px solid #f59e0b;padding:.6rem .8rem;border-radius:6px}.ok{color:#047857}.bad{color:#b91c1c}.muted{color:#6b7280}
td.out{max-width:340px;white-space:pre-wrap;word-break:break-word}
"""


def to_html(run: RunResult, **kw: Any) -> str:
    p = report_payload(run, **kw)
    e = html.escape
    metric_keys = [d["key"] for d in p["metric_definitions"]]
    out = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>",
        f"<title>Evaluation report {e(p['run']['run_id'])}</title><style>{_CSS}</style></head><body>",
        f"<h1>Evaluation report: {e(p['run']['name'] or p['run']['run_id'])}</h1>",
    ]
    if p["synthetic_notice"]:
        out.append(f"<p class='notice'><strong>Synthetic data.</strong> {e(p['synthetic_notice'])}</p>")
    out += [
        f"<p><strong>Objective:</strong> {e(p['objective'])}</p><ul>",
        f"<li>Run <code>{e(p['run']['run_id'])}</code> — status <strong>{e(p['run']['status'])}</strong> {e(p['run']['status_reason'] or '')}</li>",
        f"<li>Dataset <code>{e(p['dataset']['name'])}</code> v{p['dataset']['version']} — {p['dataset']['sample_count']} samples — sha256 <code>{e(p['dataset']['sha256'])}</code></li>",
        f"<li>Seed {p['run']['seed']} — config sha256 <code>{e(p['run']['config_sha256'])}</code></li>",
        f"<li>Started {e(str(p['run']['started_at']))} — finished {e(str(p['run']['finished_at']))}</li></ul>",
        "<h2>Models</h2><table><tr><th>Name</th><th>Provider</th><th>Model id</th><th>Revision</th><th>Temperature</th><th>Max tokens</th></tr>",
    ]
    for m in p["models"]:
        out.append(
            f"<tr><td>{e(m['name'])}</td><td>{e(m['provider'])}</td><td>{e(m['model_id'])}</td><td>{e(str(m.get('revision') or '—'))}</td>"
            f"<td>{e(str(m.get('temperature')))}</td><td>{m['max_output_tokens']}</td></tr>"
        )
    out.append("</table><h2>Metric definitions</h2><table><tr><th>Metric</th><th>Kind</th><th>Higher is better</th><th>Weight</th><th>Description</th></tr>")
    for d in p["metric_definitions"]:
        out.append(f"<tr><td>{e(d['key'])}</td><td>{e(d['kind'])}</td><td>{'yes' if d['higher_is_better'] else 'no'}</td><td>{d['weight']}</td><td>{e(d['description'])}</td></tr>")
    out.append("</table><h2>Aggregate results</h2><table><tr><th>Model</th><th>Completed</th><th>Failed</th><th>Pass rate</th><th>Composite</th>")
    out += [f"<th>{e(k)}</th>" for k in metric_keys]
    out.append("<th>p50 latency (ms)</th><th>p95 latency (ms)</th><th>Tokens in/out</th><th>Cost (USD)</th></tr>")
    for name, s in run.summaries.items():
        out.append(f"<tr><td>{e(name)}</td><td>{s.n_completed}/{s.n_samples}</td><td class='{'bad' if s.n_failed else ''}'>{s.n_failed}</td><td>{_fmt(s.pass_rate)}</td><td>{_fmt(s.composite_score)}</td>")
        for key in metric_keys:
            agg = s.metrics.get(key)
            if agg is None or agg.mean is None:
                out.append("<td class='muted'>n/a</td>")
            else:
                tag = "<span title='model-based estimate'>~</span>" if agg.kind == MetricKind.MODEL_BASED else ""
                out.append(f"<td>{tag}{agg.mean:.3f}<br><span class='muted'>[{_fmt(agg.ci_low)}, {_fmt(agg.ci_high)}] n={agg.n_ok}, failed={agg.n_failed}</span></td>")
        est = " (est.)" if s.tokens_estimated else ""
        out.append(f"<td>{_fmt(s.latency_ms_p50, 1)}</td><td>{_fmt(s.latency_ms_p95, 1)}</td><td>{s.input_tokens}/{s.output_tokens}{est}</td><td>{_fmt(s.cost_usd, 6)}</td></tr>")
    out.append("</table><p class='muted'>Values are mean, 95% bootstrap CI and number of valid results. <code>~</code> marks model-based estimates.</p>")
    out.append("<h2>Failure classification</h2>")
    if any(p["failure_classification"].values()):
        out.append("<ul>" + "".join(f"<li>{e(name)}: {n} × <code>{e(cat)}</code></li>" for name, cats in p["failure_classification"].items() for cat, n in sorted(cats.items())) + "</ul>")
    else:
        out.append("<p>No failed cells.</p>")
    out.append("<h2>Sample-level results</h2><table><tr><th>Sample</th><th>Model</th><th>Status</th><th>Passed</th><th>Output / error</th>" + "".join(f"<th>{e(k)}</th>" for k in metric_keys) + "</tr>")
    for r in run.results:
        text = r.response.output_text if r.response and r.response.output_text else (r.error or "")
        cls = "ok" if r.passed else "bad" if r.passed is False else "muted"
        out.append(f"<tr><td>{e(r.sample_id)}</td><td>{e(r.model_name)}</td><td>{e(r.status.value)}</td><td class='{cls}'>{r.passed}</td><td class='out'>{e(text[:600])}</td>")
        for key in metric_keys:
            m = r.metric(key)
            out.append("<td class='muted'>—</td>" if m is None else f"<td>{_fmt(m.value) if m.value is not None else e(m.status.value)}</td>")
        out.append("</tr>")
    out.append("</table><h2>Limitations</h2><ul>" + "".join(f"<li>{e(x)}</li>" for x in p["limitations"]) + "</ul>")
    out.append("<h2>Reproduction</h2><ol>" + "".join(f"<li><code>{e(x)}</code></li>" for x in p["reproduction"]) + "</ol>")
    out.append(f"<h2>Manifest</h2><pre>{e(json.dumps(p['manifest'], indent=2, default=str))}</pre></body></html>")
    return "".join(out)


def to_pdf(run: RunResult, **kw: Any) -> bytes:
    try:
        from weasyprint import HTML  # type: ignore[import-not-found]
    except Exception as exc:
        raise ReportUnavailable("PDF export needs the optional `pdf` extra (uv sync --extra pdf) and its system libraries") from exc
    return HTML(string=to_html(run, **kw)).write_pdf()  # type: ignore[no-any-return]


def render_report(run: RunResult, fmt: str, **kw: Any) -> str | bytes:
    fmt = {"markdown": "md"}.get(fmt.lower(), fmt.lower())
    if fmt == "json":
        return to_json(run, **kw)
    if fmt == "jsonl":
        return to_jsonl(run)
    if fmt == "csv":
        return to_csv(run)
    if fmt == "md":
        return to_markdown(run, **kw)
    if fmt == "html":
        return to_html(run, **kw)
    if fmt == "pdf":
        return to_pdf(run, **kw)
    raise ValueError(f"unknown report format '{fmt}'. Supported: {', '.join(FORMATS)}")
