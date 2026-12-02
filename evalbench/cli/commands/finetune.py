"""``evalbench finetune``: run a fine-tuning experiment locally and check training data."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any

import typer
from pydantic import ValidationError
from rich.table import Table

from eval_engine.fine_tuning import (
    DataConfig,
    DataContaminationError,
    DataValidationError,
    FineTuneResult,
    FineTuningError,
    FineTuningUnavailable,
    StepRecord,
    detect_capabilities,
    load_chat_file,
    load_config,
    load_preference_file,
    prepare_splits,
    run_finetune,
    tokenize_examples,
    validate_chat_template,
)
from evalbench.cli.common import console, emit_json, fail
from evalbench.exit_codes import ExitCode

NAME = "finetune"
HELP = "Fine-tuning laboratory (SFT, LoRA, QLoRA, DPO) and training-data checks."
app = typer.Typer(help=HELP, no_args_is_help=True)

JsonOpt = Annotated[bool, typer.Option("--json", help="Machine-readable JSON output")]


def _fmt(value: Any, digits: int = 4) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _print_result(result: FineTuneResult) -> None:
    if result.disclaimer:
        console.print(f"[yellow]{result.disclaimer}[/yellow]")
    p, m = result.parameters, result.metrics
    console.print(
        f"[bold]{result.method}[/bold] on {result.base_model} - executed on [bold]{result.executed_on}[/bold], "
        f"{m['steps']}/{m['planned_steps']} steps in {m['train_duration_s']:.1f}s, "
        f"trainable parameters {p['trainable']:,} of {p['total']:,} ({p['trainable_percent']:.2f}%)"
    )
    report = result.data_report
    console.print(
        f"data: {report.splits} | contaminated prompts: {report.contamination.total} | "
        f"exact duplicates removed: {sum(d.exact_rows_removed for d in report.duplicates.values())}"
    )
    for warning in report.warnings:
        console.print(f"  [yellow]warning:[/yellow] {warning}")
    if result.comparison is not None:
        table = Table(title=f"Base vs fine-tuned on the same held-out set (n = {result.comparison.n_pairs}, delta = tuned - base)")
        for col in ("metric", "base", "tuned", "delta", "95% CI", "p", "verdict"):
            table.add_column(col)
        for c in result.comparison.metrics:
            verdict = {True: "improved", False: "worse", None: "inconclusive"}[c.improved]
            table.add_row(c.metric, _fmt(c.base), _fmt(c.tuned), "n/a" if c.delta is None else f"{c.delta:+.4f}", f"[{_fmt(c.ci_low)}, {_fmt(c.ci_high)}]", _fmt(c.p_value), verdict)
        console.print(table)
        for note in result.comparison.notes:
            console.print(f"[yellow]note:[/yellow] {note}")
    mp = m["mixed_precision"]
    console.print(f"mixed precision: requested={mp.get('requested')} applied={mp.get('applied')}" + (f" ({mp['reason']})" if mp.get("reason") else ""))
    mem = m["memory"]
    console.print(f"peak RSS: {mem['peak_rss_mb']} MB | GPU memory: {mem['gpu_peak_memory_mb'] if mem['gpu_peak_memory_mb'] is not None else 'n/a - ' + str(mem['gpu_memory_reason'])}")
    for ckpt in result.checkpoints:
        console.print(f"checkpoint step {ckpt.step}{' (best)' if ckpt.is_best else ''}: {ckpt.path}  sha256 {ckpt.sha256[:12]}  {ckpt.size_bytes:,} bytes")
    console.print(f"artifacts: {result.artifacts.get('output_dir')}")


@app.command("run")
def run(
    config: Annotated[Path, typer.Option("--config", "-c", help="YAML fine-tuning configuration")],
    method: Annotated[str | None, typer.Option(help="Override the method in the config (sft, lora, qlora, dpo)")] = None,
    output_dir: Annotated[Path | None, typer.Option("--output-dir", "-o", help="Override the output directory")] = None,
    seed: Annotated[int | None, typer.Option(help="Override the seed")] = None,
    epochs: Annotated[float | None, typer.Option(help="Override training.num_epochs")] = None,
    learning_rate: Annotated[float | None, typer.Option("--learning-rate", "--lr", help="Override training.learning_rate")] = None,
    resume: Annotated[str | None, typer.Option(help="Checkpoint directory or 'latest'")] = None,
    as_json: JsonOpt = False,
) -> None:
    """Fine-tune a model from a YAML config, evaluate base vs tuned on the held-out set and store everything locally."""
    try:
        cfg = load_config(config)
        updates: dict[str, Any] = {}
        if method is not None:
            updates["method"] = method
        if seed is not None:
            updates["seed"] = seed
        if output_dir is not None:
            updates["output_dir"] = str(output_dir)
        training = {k: v for k, v in (("num_epochs", epochs), ("learning_rate", learning_rate)) if v is not None}
        if training:
            updates["training"] = {**cfg.training.model_dump(), **training}
        if updates:
            cfg = type(cfg).model_validate({**cfg.model_dump(), **updates})
        if resume is not None:
            cfg.training.resume_from_checkpoint = resume
    except OSError as exc:
        fail(f"cannot read {config}: {exc.strerror or exc}", ExitCode.INVALID_CONFIG, as_json=as_json)
    except ValidationError as exc:
        fail("invalid fine-tuning configuration", ExitCode.INVALID_CONFIG, [f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()], as_json)
    except ValueError as exc:
        fail(f"invalid fine-tuning configuration: {exc}", ExitCode.INVALID_CONFIG, as_json=as_json)

    def on_log(record: StepRecord) -> None:
        if not as_json and record.eval_loss is not None:
            console.print(f"  step {record.step:>5}  train loss {_fmt(record.train_loss)}  validation loss {_fmt(record.eval_loss)}  lr {record.learning_rate or 0:.2e}")

    try:
        result = run_finetune(cfg, on_log=on_log)
    except FineTuningUnavailable as exc:
        fail(str(exc), ExitCode.UNAVAILABLE, [f"requires: {r}" for r in exc.requirements], as_json)
    except DataContaminationError as exc:
        pairs = [f"{c['count']} shared prompt(s) between {c['train_side']} and {c['eval_side']}" for c in exc.report.get("contamination", {}).get("checks", [])]
        fail(str(exc), ExitCode.EVALUATION_FAILED, pairs, as_json)
    except DataValidationError as exc:
        fail(str(exc), ExitCode.INVALID_CONFIG, exc.errors[:50], as_json)
    except FineTuningError as exc:
        fail(str(exc), ExitCode.EVALUATION_FAILED, as_json=as_json)

    payload = result.model_dump(mode="json")
    out_file = Path(cfg.output_dir) / "result.json"
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if as_json:
        emit_json({"ok": True, "exit_code": int(ExitCode.OK), "result_file": str(out_file), **payload})
    else:
        _print_result(result)
        console.print(f"full result: {out_file}")


@app.command("check-data")
def check_data(
    path: Annotated[Path, typer.Argument(help="JSONL with 'messages' or 'prompt'/'completion' (or prompt/chosen/rejected with --kind preference)")],
    test: Annotated[Path | None, typer.Option(help="Held-out file to check for train/test contamination")] = None,
    kind: Annotated[str, typer.Option(help="instruction | preference")] = "instruction",
    tokenizer: Annotated[str | None, typer.Option(help="Local tokenizer / model directory or Hub id. Default: the tiny demo tokenizer")] = None,
    max_length: Annotated[int, typer.Option(help="Token budget used for truncation statistics")] = 64,
    fail_on_contamination: Annotated[bool, typer.Option("--fail-on-contamination", help="Exit non-zero when train/eval prompts overlap")] = False,
    seed: int = 0,
    as_json: JsonOpt = False,
) -> None:
    """Validate fine-tuning data: roles, duplicates, train/test contamination, chat template and truncation."""
    if kind not in ("instruction", "preference"):
        fail("--kind must be 'instruction' or 'preference'", ExitCode.INVALID_CONFIG, as_json=as_json)
    loader = load_preference_file if kind == "preference" else load_chat_file
    try:
        train = loader(path)
        held_out = loader(test) if test else None
        splits, report = prepare_splits(train, None, held_out, DataConfig(on_contamination="report", max_length=max_length), seed=seed, kind=kind)  # type: ignore[arg-type]
    except DataValidationError as exc:
        fail(str(exc), ExitCode.INVALID_CONFIG, exc.errors[:50], as_json)
    report.sources = {"train": str(path), "test": str(test) if test else None}

    tokenizer_note = None
    if kind == "instruction":
        try:
            tok, tokenizer_note = _load_tokenizer(tokenizer)
        except FineTuningUnavailable as exc:
            fail(str(exc), ExitCode.UNAVAILABLE, [f"requires: {r}" for r in exc.requirements], as_json)
        report.template = validate_chat_template(tok, splits["train"])
        report.warnings.extend(report.template.warnings)
        for name, examples in splits.items():
            _, report.tokenization[name] = tokenize_examples(tok, examples, max_length=max_length)

    template_ok = report.template is None or report.template.ok
    contaminated = report.contamination.total > 0
    ok = template_ok and not (fail_on_contamination and contaminated)
    code = ExitCode.OK if ok else (ExitCode.EVALUATION_FAILED if template_ok else ExitCode.INVALID_CONFIG)
    if as_json:
        emit_json({"ok": ok, "exit_code": int(code), "tokenizer": tokenizer_note, "report": report.model_dump(mode="json")})
    else:
        console.print(f"[bold]{path}[/bold]: {report.n_records} records -> splits {report.splits} ({report.split_source})")
        for name, dup in report.duplicates.items():
            if dup.exact_rows_found or dup.duplicate_prompt_groups:
                console.print(f"  [yellow]{name}[/yellow]: {dup.exact_rows_found} exact duplicate row(s), {dup.duplicate_prompt_groups} group(s) sharing a prompt")
        if contaminated:
            for check in report.contamination.checks:
                console.print(f"  [red]contamination[/red]: {check.count} prompt(s) appear in both {check.train_side} and {check.eval_side}, e.g. {check.pairs[:3]}")
        else:
            console.print("  no train/evaluation contamination found")
        if report.template is not None:
            t = report.template
            console.print(f"  chat template ({t.template_source}; {tokenizer_note}): renders={t.renders} generation_prompt_is_prefix={t.generation_prompt_is_prefix} eos_after_completion={t.completion_ends_with_eos}")
            for error in t.errors:
                console.print(f"  [red]error:[/red] {error}")
            for name, stats in report.tokenization.items():
                if stats.token_length is not None:
                    unk = "n/a" if stats.unk_token_rate is None else f"{stats.unk_token_rate:.1%}"
                    console.print(f"  {name}: tokens p50={stats.token_length.p50:.0f} p95={stats.token_length.p95:.0f} max={stats.token_length.max}; truncated={stats.n_truncated} dropped={stats.n_dropped} at max_length={max_length}; unknown tokens {unk}")
        for warning in report.warnings:
            console.print(f"  [yellow]warning:[/yellow] {warning}")
        console.print("[green]ok[/green]" if ok else "[red]problems found[/red]")
    if not ok:
        raise typer.Exit(int(code))


def _load_tokenizer(name: str | None) -> tuple[Any, str]:
    """A tokenizer for template / truncation checks: a real one when given, else the tiny demo tokenizer."""
    caps = detect_capabilities()
    if not (caps.transformers and caps.tokenizers):
        raise FineTuningUnavailable("chat-template checks need the training extra", requirements=["transformers and tokenizers (`uv sync --extra training`)"])
    if name is None:
        from eval_engine.fine_tuning.config import TinyModelConfig
        from eval_engine.fine_tuning.tiny import build_tiny_tokenizer, read_corpus

        lines, dialogues = read_corpus(TinyModelConfig())
        return build_tiny_tokenizer([*lines, *(m["content"] for d in dialogues for m in d)]), "tiny synthetic demo tokenizer"
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(name, trust_remote_code=False), name
    except (OSError, ValueError) as exc:
        raise FineTuningUnavailable(
            f"cannot load tokenizer '{name}': {type(exc).__name__}: {str(exc)[:200]}",
            requirements=["a local tokenizer directory, or network access to the Hugging Face Hub"],
        ) from exc


@app.command("capabilities")
def capabilities(as_json: JsonOpt = False) -> None:
    """Show which fine-tuning methods can run on this machine, and why the others cannot."""
    caps = detect_capabilities()
    if as_json:
        emit_json(caps.model_dump(mode="json"))
        return
    console.print(f"device: [bold]{caps.device}[/bold]  torch {caps.torch_version}  cuda={caps.cuda}  peft={caps.peft}  trl={caps.trl}  bitsandbytes={caps.bitsandbytes}")
    for info in caps.methods.values():
        status = "[green]runnable[/green]" if info.runnable else f"[red]unavailable[/red] - {info.reason}"
        console.print(f"  {info.method:<6} {status}")
    for note in caps.notes:
        console.print(f"[yellow]note:[/yellow] {note}")
