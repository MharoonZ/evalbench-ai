"""Deterministic scorers. Same inputs always give the same result; no model is involved."""

from __future__ import annotations

import json
import math
import re
from typing import Any

import jsonschema

from eval_engine.core.types import EvaluationSample, MetricAggregate, MetricResult
from eval_engine.scorers.base import ScoreInput, Scorer, ScoringContext, register_scorer
from eval_engine.scorers.text import extract_numbers, normalize_answer, token_f1


def _expected(inp: ScoreInput) -> str | None:
    value = inp.sample.expected_output
    return value if value is not None and str(value) != "" else None


@register_scorer("exact_match")
class ExactMatch(Scorer):
    description = "1 if the output equals the expected output character for character (after strip)."
    requires = ("expected_output",)
    param_docs = {"strip": "strip surrounding whitespace before comparing (default true)"}

    async def score(self, inp: ScoreInput, ctx: ScoringContext) -> MetricResult:
        expected = _expected(inp)
        if expected is None:
            return self.missing("expected_output")
        out = inp.output_text
        if self.params.get("strip", True):
            out, expected = out.strip(), expected.strip()
        match = out == expected
        return self.result(float(match), passed=match)


@register_scorer("normalized_exact_match")
class NormalizedExactMatch(Scorer):
    description = "Exact match after lowercasing and removing punctuation, articles and extra whitespace."
    requires = ("expected_output",)
    param_docs = {"contains": "also accept outputs that contain the normalized answer as a phrase (default false)"}

    async def score(self, inp: ScoreInput, ctx: ScoringContext) -> MetricResult:
        expected = _expected(inp)
        if expected is None:
            return self.missing("expected_output")
        out, exp = normalize_answer(inp.output_text), normalize_answer(expected)
        match = out == exp
        if not match and self.params.get("contains", False) and exp:
            match = re.search(rf"(?<!\w){re.escape(exp)}(?!\w)", out) is not None
        return self.result(float(match), passed=match, normalized_output=out[:200], normalized_expected=exp[:200])


@register_scorer("keyword_match")
class KeywordMatch(Scorer):
    description = "Fraction of required keywords present in the output (case-insensitive)."
    param_docs = {
        "keywords": "list of keywords; defaults to sample.metadata['keywords']",
        "mode": "'fraction' (default), 'all' or 'any'",
        "forbidden": "keywords that must NOT appear; any hit scores 0",
    }

    async def score(self, inp: ScoreInput, ctx: ScoringContext) -> MetricResult:
        keywords = self.params.get("keywords") or inp.sample.metadata.get("keywords")
        forbidden = self.params.get("forbidden") or inp.sample.metadata.get("forbidden_keywords") or []
        if not keywords and not forbidden:
            return self.missing("keywords")
        text = inp.output_text.lower()
        keywords = [str(k) for k in (keywords or [])]
        found = [k for k in keywords if k.lower() in text]
        violated = [str(k) for k in forbidden if str(k).lower() in text]
        mode = self.params.get("mode", "fraction")
        if mode == "all":
            value = float(len(found) == len(keywords))
        elif mode == "any":
            value = float(bool(found)) if keywords else 1.0
        elif mode == "fraction":
            value = len(found) / len(keywords) if keywords else 1.0
        else:
            raise ValueError(f"unknown keyword mode '{mode}'")
        if violated:
            value = 0.0
        return self.result(value, passed=value == 1.0, found=found, missing=[k for k in keywords if k not in found], forbidden_hits=violated)


@register_scorer("regex_match")
class RegexMatch(Scorer):
    description = "1 if the output matches a regular expression."
    param_docs = {
        "pattern": "regex; defaults to sample.metadata['pattern'] or the expected output",
        "fullmatch": "require the whole output to match (default false)",
        "ignore_case": "case-insensitive (default false)",
    }

    async def score(self, inp: ScoreInput, ctx: ScoringContext) -> MetricResult:
        pattern = self.params.get("pattern") or inp.sample.metadata.get("pattern") or _expected(inp)
        if not pattern:
            return self.missing("pattern")
        if len(pattern) > 2000:
            raise ValueError("regex pattern too long")
        flags = re.IGNORECASE if self.params.get("ignore_case") else 0
        compiled = re.compile(pattern, flags | re.DOTALL)
        text = inp.output_text.strip()
        match = compiled.fullmatch(text) if self.params.get("fullmatch") else compiled.search(text)
        return self.result(float(match is not None), passed=match is not None, pattern=pattern)


@register_scorer("numeric_tolerance")
class NumericTolerance(Scorer):
    description = "1 if a number in the output is within tolerance of the expected number."
    requires = ("expected_output",)
    param_docs = {
        "abs_tol": "absolute tolerance (default 1e-6)",
        "rel_tol": "relative tolerance (default 0)",
        "position": "'last' (default), 'first' or 'any' number in the output",
    }

    async def score(self, inp: ScoreInput, ctx: ScoringContext) -> MetricResult:
        expected = _expected(inp)
        if expected is None:
            return self.missing("expected_output")
        targets = extract_numbers(expected)
        if not targets:
            return self.unsupported("expected output is not numeric")
        target = targets[-1]
        found = extract_numbers(inp.output_text)
        if not found:
            return self.result(0.0, passed=False, reason="no number in output", expected=target)
        position = self.params.get("position", "last")
        candidates = found if position == "any" else [found[0] if position == "first" else found[-1]]
        abs_tol, rel_tol = float(self.params.get("abs_tol", 1e-6)), float(self.params.get("rel_tol", 0.0))
        ok = any(math.isclose(c, target, rel_tol=rel_tol, abs_tol=abs_tol) for c in candidates)
        best = min(candidates, key=lambda c: abs(c - target))
        return self.result(float(ok), passed=ok, expected=target, extracted=best, abs_error=abs(best - target))


@register_scorer("json_schema")
class JsonSchemaValid(Scorer):
    description = "1 if the output parses as JSON and validates against a JSON Schema."
    param_docs = {"schema": "JSON Schema; defaults to sample.metadata['schema']", "allow_fenced": "accept ```json fences (default true)"}

    async def score(self, inp: ScoreInput, ctx: ScoringContext) -> MetricResult:
        schema = self.params.get("schema") or inp.sample.metadata.get("schema")
        if not schema:
            return self.missing("schema")
        jsonschema.validators.validator_for(schema).check_schema(schema)
        text = inp.output_text.strip()
        if self.params.get("allow_fenced", True) and text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
        try:
            value: Any = json.loads(text)
        except ValueError as exc:
            return self.result(0.0, passed=False, valid_json=False, error=str(exc)[:200])
        errors = sorted(jsonschema.validators.validator_for(schema)(schema).iter_errors(value), key=lambda e: list(e.path))
        if errors:
            return self.result(
                0.0, passed=False, valid_json=True, errors=[f"{'/'.join(map(str, e.path)) or '<root>'}: {e.message}"[:200] for e in errors[:10]]
            )
        return self.result(1.0, passed=True, valid_json=True)


@register_scorer("token_f1")
class TokenF1(Scorer):
    description = "SQuAD-style token-level F1 between the output and the expected output."
    requires = ("expected_output",)
    param_docs = {"pass_threshold": "F1 needed to count as a pass (default 0.5)"}

    async def score(self, inp: ScoreInput, ctx: ScoringContext) -> MetricResult:
        expected = _expected(inp)
        if expected is None:
            return self.missing("expected_output")
        precision, recall, f1 = token_f1(inp.output_text, expected)
        return self.result(f1, passed=f1 >= float(self.params.get("pass_threshold", 0.5)), precision=precision, recall=recall)


@register_scorer("test_pass_rate")
class TestPassRate(Scorer):
    __test__ = False  # not a pytest class
    description = "Fraction of automated tests that passed for this output (coding evaluations)."
    param_docs = {"suite": "restrict to one suite, e.g. 'heldout'"}

    async def score(self, inp: ScoreInput, ctx: ScoringContext) -> MetricResult:
        tests = inp.extra.get("test_results")
        if tests is None:
            return self.missing("test_results")
        suite = self.params.get("suite")
        selected = [t for t in tests if not suite or t.get("suite") == suite]
        if not selected:
            return self.unsupported("no tests were collected" + (f" for suite '{suite}'" if suite else ""))
        passed = sum(t.get("outcome") == "passed" for t in selected)
        return self.result(passed / len(selected), passed=passed == len(selected), passed_tests=passed, total_tests=len(selected))


@register_scorer("classification_metrics")
class ClassificationMetrics(Scorer):
    description = "Per-sample label correctness plus dataset-level accuracy and macro precision/recall/F1."
    requires = ("expected_output",)
    param_docs = {"labels": "allowed labels; the first one found in the output is the prediction"}

    def _predict(self, output: str) -> str:
        labels = self.params.get("labels")
        norm = normalize_answer(output)
        if labels:
            hits = [(norm.find(normalize_answer(str(lab))), str(lab)) for lab in labels]
            hits = [(pos, lab) for pos, lab in hits if pos >= 0]
            return min(hits)[1] if hits else "__unparsed__"
        return norm

    async def score(self, inp: ScoreInput, ctx: ScoringContext) -> MetricResult:
        expected = _expected(inp)
        if expected is None:
            return self.missing("expected_output")
        pred = self._predict(inp.output_text)
        truth = normalize_answer(expected) if not self.params.get("labels") else self._predict(expected)
        return self.result(float(pred == truth), passed=pred == truth, predicted=pred, expected=truth)

    def aggregate(self, pairs: list[tuple[EvaluationSample, str]]) -> dict[str, MetricAggregate]:
        from sklearn.metrics import accuracy_score, precision_recall_fscore_support

        rows = [(s.expected_output, o) for s, o in pairs if s.expected_output]
        if not rows:
            return {}
        labelled = bool(self.params.get("labels"))
        y_true = [self._predict(t) if labelled else normalize_answer(t) for t, _ in rows]
        y_pred = [self._predict(o) for _, o in rows]
        labels = sorted(set(y_true))
        p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        values = {"accuracy": accuracy_score(y_true, y_pred), "macro_precision": p, "macro_recall": r, "macro_f1": f}
        return {
            f"{self.key}.{name}": MetricAggregate(metric=f"{self.key}.{name}", mean=float(v), n_ok=len(rows))
            for name, v in values.items()
        }


@register_scorer("regression_metrics")
class RegressionMetrics(Scorer):
    description = "Per-sample absolute error plus dataset-level MAE, RMSE and R^2 for numeric outputs."
    requires = ("expected_output",)
    normalized = False
    higher_is_better = False

    async def score(self, inp: ScoreInput, ctx: ScoringContext) -> MetricResult:
        expected = _expected(inp)
        if expected is None:
            return self.missing("expected_output")
        target, found = extract_numbers(expected), extract_numbers(inp.output_text)
        if not target:
            return self.unsupported("expected output is not numeric")
        if not found:
            return MetricResult.failed(self.key, "no number found in the model output", self.kind)
        return self.result(abs(found[-1] - target[-1]), predicted=found[-1], expected=target[-1])

    def aggregate(self, pairs: list[tuple[EvaluationSample, str]]) -> dict[str, MetricAggregate]:
        import numpy as np

        rows = []
        for s, o in pairs:
            t, f = extract_numbers(s.expected_output or ""), extract_numbers(o)
            if t and f:
                rows.append((t[-1], f[-1]))
        if not rows:
            return {}
        y, yhat = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
        err = yhat - y
        ss_tot = float(((y - y.mean()) ** 2).sum())
        values: dict[str, tuple[float | None, bool]] = {
            "mae": (float(np.abs(err).mean()), False),
            "mse": (float((err**2).mean()), False),
            "rmse": (float(np.sqrt((err**2).mean())), False),
            "r2": (float(1 - (err**2).sum() / ss_tot) if ss_tot > 0 else None, True),
        }
        return {
            f"{self.key}.{name}": MetricAggregate(metric=f"{self.key}.{name}", mean=v, n_ok=len(rows), normalized=False, higher_is_better=hib)
            for name, (v, hib) in values.items()
        }
