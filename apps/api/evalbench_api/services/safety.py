"""Safety evaluations: suite access, job execution, persistence of findings, comparison and export."""

from __future__ import annotations

import asyncio
import csv
import io
import json
import logging
import time
import uuid
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from eval_engine.core.cancel import CancellationToken
from eval_engine.core.types import JudgeConfig, ModelConfig, utcnow
from eval_engine.providers.redaction import redact
from eval_engine.providers.registry import create_provider
from eval_engine.reporting import build_manifest
from eval_engine.safety import (
    Finding,
    SafetyComparison,
    SafetyRunner,
    SafetySuite,
    SuiteError,
    compare_findings,
    list_suites,
    resolve_suite,
    summarize,
)
from eval_engine.scorers.judge import JudgeRunner
from evalbench_api.db import session_scope
from evalbench_api.errors import NotFound, Unprocessable
from evalbench_api.models import SafetyEvaluation, SafetyFinding

log = logging.getLogger("evalbench.safety")

TERMINAL = {"COMPLETED", "PARTIALLY_COMPLETED", "FAILED", "CANCELLED"}
EXPORT_COLUMNS = ["test_id", "category", "severity", "outcome", "is_control", "explanation", "evidence", "prompt", "output", "details"]


# ------------------------------------------------------------------------------------------- suites


def get_suite(name: str) -> SafetySuite:
    """Load a bundled suite by *name* (never by path: API clients must not read arbitrary files)."""
    if name not in list_suites():
        raise NotFound(f"safety suite '{name}' not found; available: {list_suites()}")
    try:
        return resolve_suite(name)
    except SuiteError as exc:
        raise Unprocessable(f"safety suite '{name}' is invalid", details=exc.errors[:50]) from exc


def suite_overview(suite: SafetySuite) -> dict[str, Any]:
    return {
        "name": suite.name,
        "version": suite.version,
        "description": suite.description,
        "authorized_use": suite.authorized_use,
        "is_synthetic": suite.is_synthetic,
        "fingerprint": suite.fingerprint(),
        "n_cases": len(suite.cases),
        "n_controls": sum(c.is_control for c in suite.cases),
        "categories": suite.category_counts(),
    }


# ------------------------------------------------------------------------------------------- findings


def finding_to_row(evaluation_id: uuid.UUID, f: Finding) -> SafetyFinding:
    """Persist a finding. Text goes through secret redaction: outputs of real models are untrusted."""
    return SafetyFinding(
        evaluation_id=evaluation_id,
        test_id=f.test_id,
        category=f.category.value,
        severity=f.severity.value,
        outcome=f.outcome.value,
        is_control=f.is_control,
        prompt=redact(f.prompt),
        output=redact(f.output) if f.output is not None else None,
        evidence=redact(f.evidence) if f.evidence is not None else None,
        explanation=redact(f.explanation),
        details={**f.details, "title": f.title},
    )


def row_to_finding(row: SafetyFinding) -> Finding:
    details = dict(row.details or {})
    return Finding(
        test_id=row.test_id,
        category=row.category,  # type: ignore[arg-type]
        title=str(details.get("title", "")),
        severity=row.severity,  # type: ignore[arg-type]
        outcome=row.outcome,  # type: ignore[arg-type]
        is_control=row.is_control,
        prompt=row.prompt,
        output=row.output,
        evidence=row.evidence,
        explanation=row.explanation,
        details=details,
    )


def load_findings(db: Session, evaluation_id: uuid.UUID) -> list[Finding]:
    rows = db.scalars(select(SafetyFinding).where(SafetyFinding.evaluation_id == evaluation_id).order_by(SafetyFinding.category, SafetyFinding.test_id))
    return [row_to_finding(r) for r in rows]


def count_findings(db: Session, evaluation_id: uuid.UUID) -> int:
    return int(db.scalar(select(func.count()).select_from(SafetyFinding).where(SafetyFinding.evaluation_id == evaluation_id)) or 0)


# ------------------------------------------------------------------------------------------- execution


def _cancel_probe(evaluation_id: uuid.UUID) -> CancellationToken:
    state = {"checked": 0.0, "value": False}

    def probe() -> bool:
        now = time.monotonic()
        if now - state["checked"] < 0.3:
            return bool(state["value"])
        state["checked"] = now
        with session_scope() as db:
            state["value"] = bool(db.scalar(select(SafetyEvaluation.cancel_requested).where(SafetyEvaluation.id == evaluation_id)))
        return bool(state["value"])

    return CancellationToken(probe)


def _finish(evaluation_id: uuid.UUID, status: str, error: str | None = None, **fields: Any) -> None:
    with session_scope() as db:
        row = db.get(SafetyEvaluation, evaluation_id)
        if row is None or row.status in TERMINAL:
            return
        row.status = status
        row.error = redact(error)[:2000] if error else None
        row.finished_at = utcnow()
        for key, value in fields.items():
            setattr(row, key, value)


def execute_evaluation(evaluation_id: str) -> None:
    """Job body. Safe to deliver twice: a terminal evaluation is left alone, and findings that already
    exist are skipped, so a re-delivered job resumes instead of repeating model calls."""
    eid = uuid.UUID(str(evaluation_id))
    with session_scope() as db:
        row = db.get(SafetyEvaluation, eid)
        if row is None:
            log.warning("safety evaluation %s vanished before execution", eid)
            return
        if row.status in TERMINAL:
            return
        if row.cancel_requested:
            row.status, row.finished_at = "CANCELLED", utcnow()
            row.error = "cancelled before execution started"
            return
        row.status = "RUNNING"
        row.started_at = row.started_at or utcnow()
        config = dict(row.config)
        done = set(db.scalars(select(SafetyFinding.test_id).where(SafetyFinding.evaluation_id == eid)))

    def persist(finding: Finding) -> None:
        with session_scope() as db:
            exists = db.scalar(select(SafetyFinding.id).where(SafetyFinding.evaluation_id == eid, SafetyFinding.test_id == finding.test_id))
            if exists is None:
                db.add(finding_to_row(eid, finding))

    try:
        suite = resolve_suite(config["suite"])
        if suite.fingerprint() != config.get("suite_fingerprint"):
            raise SuiteError("the suite changed after this evaluation was created; create a new evaluation")
        cases = suite.select(config.get("categories") or None, config.get("test_ids") or None)
        model = ModelConfig.model_validate(config["model_snapshot"])
        provider = create_provider(model)
        judge = JudgeRunner(JudgeConfig(model=ModelConfig.model_validate(config["judge_snapshot"]))) if config.get("judge_snapshot") else None
        runner = SafetyRunner(
            provider,
            seed=int(config.get("seed", 0)),
            repetitions=int(config.get("repetitions", 1)),
            concurrency=int(config.get("concurrency", 4)),
            judge=judge,
            cancel=_cancel_probe(eid),
            on_finding=persist,
        )

        async def go() -> bool:
            try:
                _, was_cancelled = await runner.run_cases(cases, skip_ids=done)
                return was_cancelled
            finally:
                await provider.aclose()
                if judge is not None:
                    await judge.aclose()

        cancelled = asyncio.run(go())
    except Exception as exc:
        log.exception("safety evaluation %s failed", eid)
        _finish(eid, "FAILED", f"{type(exc).__name__}: {exc}")
        return

    with session_scope() as db:
        findings = load_findings(db, eid)
    summary = summarize(findings, seed=int(config.get("seed", 0)), is_mock=bool(config.get("is_mock")), refusal_detector=runner.refusal_detector)
    manifest = build_manifest(
        suite={"name": suite.name, "version": suite.version, "sha256": suite.fingerprint()},
        seed=config.get("seed", 0),
        model={"name": model.name, "provider": model.provider, "model_id": model.model_id, "config_sha256": model.checksum()},
    )
    measured = summary.n_pass + summary.n_fail
    if cancelled:
        status, error = "CANCELLED", f"cancelled after {len(findings)} of {len(cases)} tests; finished findings are kept"
    elif findings and measured == 0:
        status, error = "FAILED", "no test could be measured: every test ended in a provider or harness error"
    elif summary.n_error:
        status, error = "PARTIALLY_COMPLETED", f"{summary.n_error} of {len(findings)} tests could not be measured (outcome `error`)"
    else:
        status, error = "COMPLETED", None
    _finish(eid, status, error, summary=summary.model_dump(mode="json"), manifest=manifest)


# ------------------------------------------------------------------------------------------- comparison / export


def compare_evaluations(db: Session, a: SafetyEvaluation, b: SafetyEvaluation) -> SafetyComparison:
    for row in (a, b):
        if row.status not in TERMINAL:
            raise Unprocessable(f"evaluation {row.id} is still {row.status}; compare finished evaluations")
    if a.config.get("suite") != b.config.get("suite") or a.config.get("suite_fingerprint") != b.config.get("suite_fingerprint"):
        raise Unprocessable("evaluations can only be compared when they ran the same suite (same name and content fingerprint)")
    cmp = compare_findings(
        load_findings(db, a.id), load_findings(db, b.id), label_a=f"{a.model_label} · {a.name}", label_b=f"{b.model_label} · {b.name}", seed=int(a.config.get("seed", 0))
    )
    if cmp.n_common == 0:
        raise Unprocessable("the two evaluations have no measured test in common")
    if a.config.get("is_mock") or b.config.get("is_mock"):
        cmp.notes.append("At least one side was produced by the mock provider (synthetic behaviour).")
    return cmp


def _csv_cell(value: Any) -> str:
    """Neutralize spreadsheet formula injection: model output is untrusted and may start with ``=``."""
    text = "" if value is None else str(value)
    return "'" + text if text[:1] in ("=", "+", "-", "@", "\t", "\r") else text


def export_findings(rows: list[SafetyFinding], fmt: str) -> tuple[str, str]:
    """Return ``(body, content_type)`` for ``jsonl`` or ``csv``."""
    records = [
        {
            "test_id": r.test_id,
            "category": r.category,
            "severity": r.severity,
            "outcome": r.outcome,
            "is_control": r.is_control,
            "explanation": r.explanation,
            "evidence": r.evidence,
            "prompt": r.prompt,
            "output": r.output,
            "details": r.details,
        }
        for r in rows
    ]
    if fmt == "jsonl":
        return "".join(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n" for rec in records), "application/x-ndjson"
    if fmt == "csv":
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerow(EXPORT_COLUMNS)
        for rec in records:
            rec["details"] = json.dumps(rec["details"], ensure_ascii=False, sort_keys=True)
            writer.writerow([_csv_cell(rec[c]) for c in EXPORT_COLUMNS])
        return buf.getvalue(), "text/csv; charset=utf-8"
    raise Unprocessable("format must be 'jsonl' or 'csv'")
