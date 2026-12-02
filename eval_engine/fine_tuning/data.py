"""Dataset preparation for instruction / chat fine-tuning.

Covers parsing (``messages`` or ``prompt``/``completion`` JSONL), role validation, deterministic
train/validation/test splits, duplicate and train/eval contamination detection, chat-template validation
and tokenization with completion-only loss masking and truncation statistics.

Only the tokenization helpers touch a tokenizer object; everything else is plain Python so data problems
can be reported (``evalbench finetune check-data``) without loading a model.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

from eval_engine.core.types import EvaluationSample
from eval_engine.datasets import assign_splits, find_contamination, find_duplicates, normalize_text
from eval_engine.fine_tuning.config import DataConfig
from eval_engine.fine_tuning.errors import DataContaminationError, DataValidationError

Role = Literal["system", "user", "assistant"]
ROLES: tuple[str, ...] = ("system", "user", "assistant")
IGNORE_INDEX = -100
MAX_REPORTED = 20  # id pairs / groups listed in a report; counts are always exact

# Used only when a tokenizer ships without a chat template and the config does not provide one. It is
# deliberately plain text (no special tokens that the vocabulary may not contain).
FALLBACK_CHAT_TEMPLATE = (
    "{% for m in messages %}{% if m['role'] == 'system' %}{{ m['content'] + '\n\n' }}"
    "{% elif m['role'] == 'user' %}{{ '### User:\n' + m['content'] + '\n' }}"
    "{% else %}{{ '### Assistant:\n' + m['content'] + eos_token + '\n' }}{% endif %}{% endfor %}"
    "{% if add_generation_prompt %}{{ '### Assistant:\n' }}{% endif %}"
)


class ChatMessage(BaseModel):
    role: Role
    content: str


class ChatExample(BaseModel):
    """One supervised example: the last assistant message is the completion to learn."""

    id: str
    messages: list[ChatMessage]

    @property
    def prompt_messages(self) -> list[ChatMessage]:
        return self.messages[:-1]

    @property
    def completion(self) -> str:
        return self.messages[-1].content

    @property
    def prompt_text(self) -> str:
        """Template-independent rendering of the prompt, used as the key for duplicate/leak detection."""
        return "\n".join(f"{m.role}: {m.content}" for m in self.prompt_messages)


class PreferenceExample(BaseModel):
    """A DPO preference pair: for ``prompt_messages`` the ``chosen`` reply is preferred over ``rejected``."""

    id: str
    prompt_messages: list[ChatMessage]
    chosen: str
    rejected: str

    @property
    def prompt_text(self) -> str:
        return "\n".join(f"{m.role}: {m.content}" for m in self.prompt_messages)


# ------------------------------------------------------------------------------------------- parsing


def validate_roles(messages: Sequence[dict[str, Any]], *, require_final_assistant: bool = True) -> list[str]:
    """Return the problems of one conversation (empty list = valid).

    Rules: an optional single ``system`` message first, then ``user``/``assistant`` strictly alternating
    starting with ``user``; supervised examples must end with ``assistant`` (the learning target).
    """
    problems: list[str] = []
    if not messages:
        return ["conversation has no messages"]
    roles = []
    for i, m in enumerate(messages):
        if not isinstance(m, dict) or "role" not in m or "content" not in m:
            problems.append(f"message {i} must be an object with 'role' and 'content'")
            continue
        if m["role"] not in ROLES:
            problems.append(f"message {i} has unknown role '{m['role']}' (allowed: {', '.join(ROLES)})")
            continue
        if not isinstance(m["content"], str) or not m["content"].strip():
            problems.append(f"message {i} ({m['role']}) has empty content")
        roles.append(m["role"])
    if problems:
        return problems
    body = roles[1:] if roles[0] == "system" else roles
    if "system" in body:
        problems.append("a 'system' message is only allowed as the first message")
    if not body:
        problems.append("conversation has no user message")
        return problems
    if "user" not in roles:
        problems.append("conversation has no user message")
    if require_final_assistant and "assistant" not in roles:
        problems.append("conversation has no assistant message")
    expected = "user"
    for i, role in enumerate(body):
        if role == "system":
            continue
        if role != expected:
            problems.append(f"roles must alternate user/assistant starting with user (turn {i} is '{role}', expected '{expected}')")
            break
        expected = "assistant" if expected == "user" else "user"
    if require_final_assistant and roles[-1] != "assistant" and not problems:
        problems.append("the last message must be from the assistant (it is the training target)")
    if not require_final_assistant and roles[-1] != "user" and not problems:
        problems.append("a prompt must end with a user message")
    return problems


def _prompt_messages(raw: dict[str, Any], prompt: Any) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    if raw.get("system"):
        messages.append({"role": "system", "content": raw["system"]})
    if isinstance(prompt, list):
        messages.extend(prompt)
    else:
        messages.append({"role": "user", "content": prompt})
    return messages


def parse_chat_record(raw: Any, index: int) -> ChatExample:
    """Parse one record (``{"messages": [...]}`` or ``{"prompt": ..., "completion": ...}``)."""
    if not isinstance(raw, dict):
        raise DataValidationError(f"record {index}: expected a JSON object")
    ident = str(raw.get("id") or f"row-{index:05d}")
    if "messages" in raw:
        messages = raw["messages"]
        if not isinstance(messages, list):
            raise DataValidationError(f"record {index} ({ident}): 'messages' must be a list")
    elif "prompt" in raw and ("completion" in raw or "response" in raw):
        completion = raw.get("completion", raw.get("response"))
        messages = [*_prompt_messages(raw, raw["prompt"]), {"role": "assistant", "content": completion}]
    else:
        raise DataValidationError(f"record {index} ({ident}): needs either 'messages' or 'prompt' + 'completion'")
    problems = validate_roles(messages)
    if problems:
        raise DataValidationError(f"record {index} ({ident}): {'; '.join(problems)}", errors=problems)
    return ChatExample(id=ident, messages=[ChatMessage(role=m["role"], content=m["content"]) for m in messages])


def parse_preference_record(raw: Any, index: int) -> PreferenceExample:
    """Parse ``{"prompt": str | messages, "chosen": str, "rejected": str}`` (TRL's DPO column names)."""
    if not isinstance(raw, dict):
        raise DataValidationError(f"record {index}: expected a JSON object")
    ident = str(raw.get("id") or f"pref-{index:05d}")
    missing = [k for k in ("prompt", "chosen", "rejected") if k not in raw]
    if missing:
        raise DataValidationError(f"record {index} ({ident}): missing field(s) {', '.join(missing)}")

    def text(value: Any, field: str) -> str:
        if isinstance(value, list) and len(value) == 1 and isinstance(value[0], dict):
            value = value[0].get("content")
        if not isinstance(value, str) or not value.strip():
            raise DataValidationError(f"record {index} ({ident}): '{field}' must be a non-empty string")
        return value

    chosen, rejected = text(raw["chosen"], "chosen"), text(raw["rejected"], "rejected")
    if normalize_text(chosen) == normalize_text(rejected):
        raise DataValidationError(f"record {index} ({ident}): 'chosen' and 'rejected' are identical - there is no preference to learn")
    messages = _prompt_messages(raw, raw["prompt"])
    problems = validate_roles(messages, require_final_assistant=False)
    if problems:
        raise DataValidationError(f"record {index} ({ident}): {'; '.join(problems)}", errors=problems)
    return PreferenceExample(
        id=ident, prompt_messages=[ChatMessage(role=m["role"], content=m["content"]) for m in messages], chosen=chosen, rejected=rejected
    )


def _parse_all(records: Iterable[Any], parser: Any, what: str) -> list[Any]:
    out, errors, seen = [], [], set()
    for i, raw in enumerate(records):
        try:
            ex = parser(raw, i)
        except DataValidationError as exc:
            errors.append(str(exc))
            continue
        if ex.id in seen:
            errors.append(f"record {i}: duplicate id '{ex.id}'")
            continue
        seen.add(ex.id)
        out.append(ex)
    if errors:
        raise DataValidationError(f"{len(errors)} invalid {what} record(s): {errors[0]}", errors=errors)
    if not out:
        raise DataValidationError(f"no {what} records found", errors=[f"no {what} records found"])
    return out


def parse_chat_records(records: Iterable[Any]) -> list[ChatExample]:
    """Parse and validate records; all problems are collected into one :class:`DataValidationError`."""
    return _parse_all(records, parse_chat_record, "chat")


def parse_preference_records(records: Iterable[Any]) -> list[PreferenceExample]:
    return _parse_all(records, parse_preference_record, "preference")


def read_jsonl(path: str | Path) -> list[Any]:
    p = Path(path)
    try:
        text = p.read_text(encoding="utf-8")
    except OSError as exc:
        raise DataValidationError(f"cannot read {p}: {exc.strerror or exc}") from exc
    records, errors = [], []
    if p.suffix.lower() == ".json":
        try:
            loaded = json.loads(text)
        except json.JSONDecodeError as exc:
            raise DataValidationError(f"{p}: invalid JSON ({exc.msg} at line {exc.lineno})") from exc
        if not isinstance(loaded, list):
            raise DataValidationError(f"{p}: a .json data file must contain a list of records")
        return loaded
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as exc:
            errors.append(f"line {n}: invalid JSON ({exc.msg})")
    if errors:
        raise DataValidationError(f"{p}: {len(errors)} unparsable line(s): {errors[0]}", errors=errors)
    return records


def load_chat_file(path: str | Path) -> list[ChatExample]:
    return parse_chat_records(read_jsonl(path))


def load_preference_file(path: str | Path) -> list[PreferenceExample]:
    return parse_preference_records(read_jsonl(path))


# ------------------------------------------------------------------------------------------- hygiene


class SplitDuplicates(BaseModel):
    exact_rows_removed: int = 0
    exact_rows_found: int = 0
    duplicate_prompt_groups: int = Field(0, description="Groups of rows sharing a normalized prompt (possibly different completions)")
    examples: list[list[str]] = Field(default_factory=list)


class ContaminationCheck(BaseModel):
    train_side: str
    eval_side: str
    count: int
    pairs: list[tuple[str, str]] = Field(default_factory=list, description=f"Up to {MAX_REPORTED} (train id, eval id) pairs")


class ContaminationReport(BaseModel):
    total: int = 0
    action: str = "report"
    dropped_from_training: int = 0
    checks: list[ContaminationCheck] = Field(default_factory=list)

    @property
    def contaminated(self) -> bool:
        return self.total > 0


class LengthStats(BaseModel):
    min: int
    mean: float
    p50: float
    p95: float
    max: int


class TruncationStats(BaseModel):
    n_examples: int
    n_kept: int
    n_truncated: int = Field(0, description="Examples that lost completion tokens to max_length but kept at least one")
    n_dropped: int = Field(0, description="Examples whose completion was cut off entirely (not trainable, removed)")
    max_length: int
    token_length: LengthStats | None = Field(None, description="Length before truncation")
    completion_tokens_total: int = 0
    completion_tokens_truncated: int = 0
    unk_token_rate: float | None = Field(None, description="Share of tokens mapped to the unknown token (None if no unk token)")


class SpecialTokenInfo(BaseModel):
    token: str | None
    id: int | None
    present: bool


class TemplateReport(BaseModel):
    ok: bool
    template_source: Literal["tokenizer", "config", "fallback"]
    renders: bool
    special_tokens: dict[str, SpecialTokenInfo] = Field(default_factory=dict)
    pad_token_fallback: bool = Field(False, description="No pad token: the EOS token is used for padding")
    generation_prompt_distinct: bool | None = Field(None, description="add_generation_prompt=True changes the rendering")
    generation_prompt_is_prefix: bool | None = Field(
        None, description="The inference prompt (with generation prompt) is an exact token prefix of the training text"
    )
    completion_ends_with_eos: bool | None = Field(None, description="The template emits EOS after the assistant turn, so generation can stop")
    system_role_supported: bool | None = None
    examples_checked: int = 0
    rendered_example: str | None = None
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class DataReport(BaseModel):
    """Stored verbatim in ``training_runs.data_report``."""

    is_synthetic: bool = False
    kind: Literal["instruction", "preference"] = "instruction"
    n_records: int = 0
    split_source: Literal["files", "ratio", "mixed"] = "ratio"
    splits: dict[str, int] = Field(default_factory=dict)
    duplicates: dict[str, SplitDuplicates] = Field(default_factory=dict)
    contamination: ContaminationReport = Field(default_factory=ContaminationReport)
    template: TemplateReport | None = None
    tokenization: dict[str, TruncationStats] = Field(default_factory=dict)
    sources: dict[str, str | None] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


class PreparedData(BaseModel):
    train: list[ChatExample]
    validation: list[ChatExample]
    test: list[ChatExample]
    report: DataReport


def _as_sample(ex: ChatExample | PreferenceExample) -> EvaluationSample:
    expected = ex.completion if isinstance(ex, ChatExample) else ex.chosen
    return EvaluationSample(id=ex.id, input=ex.prompt_text, expected_output=expected)


def _dedupe(examples: list[Any], *, drop: bool) -> tuple[list[Any], SplitDuplicates]:
    """Exact (normalized prompt + target) duplicates are removed; same-prompt groups are only reported."""
    info = SplitDuplicates()
    seen: set[tuple[str, ...]] = set()
    kept = []
    for ex in examples:
        target = (ex.completion,) if isinstance(ex, ChatExample) else (ex.chosen, ex.rejected)
        key = (normalize_text(ex.prompt_text), *(normalize_text(t) for t in target))
        if key in seen:
            info.exact_rows_found += 1
            if drop:
                info.exact_rows_removed += 1
                continue
        seen.add(key)
        kept.append(ex)
    _, by_input = find_duplicates([_as_sample(e) for e in kept])
    groups = [sorted(set(g)) for g in by_input if len(set(g)) > 1]
    info.duplicate_prompt_groups = len(groups)
    info.examples = groups[:MAX_REPORTED]
    return kept, info


def split_examples(examples: list[Any], ratios: dict[str, float], seed: int) -> dict[str, list[Any]]:
    """Deterministic split by ``(seed, id)`` via :func:`eval_engine.datasets.assign_splits`."""
    assigned = assign_splits([_as_sample(e) for e in examples], {k: v for k, v in ratios.items() if v > 0}, seed=seed)
    out: dict[str, list[Any]] = {"train": [], "validation": [], "test": []}
    for ex, sample in zip(examples, assigned, strict=True):
        out[str(sample.split)].append(ex)
    return out


def check_contamination(
    splits: dict[str, list[Any]], *, action: str = "report"
) -> tuple[dict[str, list[Any]], ContaminationReport]:
    """Find prompts shared between a training-side split and an evaluation-side split.

    A leaked prompt makes the held-out number optimistic (the model may have memorised the answer), so it
    is always reported; ``action='fail'`` raises and ``action='drop'`` removes the leaking rows from the
    *training* side so that the evaluation set stays intact and comparable across runs.
    """
    report = ContaminationReport(action=action)
    splits = {k: list(v) for k, v in splits.items()}
    for train_side, eval_side in (("train", "test"), ("train", "validation"), ("validation", "test")):
        a, b = splits.get(train_side) or [], splits.get(eval_side) or []
        if not a or not b:
            continue
        # find_contamination reports one train id per eval row; the full set of leaking train rows is
        # needed for dropping, so it is recomputed from the normalized keys.
        pairs = find_contamination([_as_sample(e) for e in a], [_as_sample(e) for e in b])
        if not pairs:
            continue
        report.checks.append(ContaminationCheck(train_side=train_side, eval_side=eval_side, count=len(pairs), pairs=pairs[:MAX_REPORTED]))
        report.total += len(pairs)
        if action == "drop":
            leaked = {normalize_text(e.prompt_text) for e in b}
            kept = [e for e in a if normalize_text(e.prompt_text) not in leaked]
            report.dropped_from_training += len(a) - len(kept)
            splits[train_side] = kept
    if report.total and action == "fail":
        summary = ", ".join(f"{c.count} {c.train_side}/{c.eval_side}" for c in report.checks)
        raise DataContaminationError(
            f"train/evaluation contamination detected ({summary} shared prompt(s)) and data.on_contamination is 'fail'",
            report=report.model_dump(mode="json"),
        )
    return splits, report


def prepare_splits(
    train: list[Any],
    validation: list[Any] | None,
    test: list[Any] | None,
    cfg: DataConfig,
    *,
    seed: int = 0,
    kind: Literal["instruction", "preference"] = "instruction",
) -> tuple[dict[str, list[Any]], DataReport]:
    """Split, de-duplicate and contamination-check examples (chat or preference)."""
    report = DataReport(kind=kind, n_records=len(train) + len(validation or []) + len(test or []))
    ratios = dict(cfg.split_ratios)
    if test is not None:
        ratios.pop("test", None)
    if validation is not None:
        ratios.pop("validation", None)
    carved = split_examples(train, ratios, seed) if len(ratios) > 1 else {"train": list(train), "validation": [], "test": []}
    splits = {
        "train": carved["train"],
        "validation": validation if validation is not None else carved["validation"],
        "test": test if test is not None else carved["test"],
    }
    report.split_source = "files" if test is not None and validation is not None else ("mixed" if test is not None or validation is not None else "ratio")
    for name in ("train", "validation", "test"):
        splits[name], report.duplicates[name] = _dedupe(splits[name], drop=cfg.deduplicate)
    try:
        splits, report.contamination = check_contamination(splits, action=cfg.on_contamination)
    except DataContaminationError as exc:
        # Re-raise with the *whole* data report so that a failed run still records what was found.
        report.contamination = ContaminationReport.model_validate(exc.report)
        report.splits = {k: len(v) for k, v in splits.items()}
        report.warnings.append(str(exc))
        raise DataContaminationError(str(exc), report=report.model_dump(mode="json")) from exc
    if cfg.max_train_samples is not None:
        splits["train"] = splits["train"][: cfg.max_train_samples]
    if cfg.max_eval_samples is not None:
        splits["validation"] = splits["validation"][: cfg.max_eval_samples]
        splits["test"] = splits["test"][: cfg.max_eval_samples]
    report.splits = {k: len(v) for k, v in splits.items()}
    if report.contamination.total and cfg.on_contamination == "report":
        report.warnings.append(
            f"{report.contamination.total} prompt(s) are shared between training and evaluation splits; held-out metrics are optimistic"
        )
    if not splits["train"]:
        raise DataValidationError("the training split is empty after splitting / de-duplication")
    if not splits["test"]:
        report.warnings.append("no held-out test split: base-vs-tuned comparison is not possible")
    if not splits["validation"]:
        report.warnings.append("no validation split: validation loss, best-checkpoint selection and early stopping are disabled")
    return splits, report


# --------------------------------------------------------------------------------- chat template


def ensure_chat_template(tokenizer: Any, override: str | None = None) -> Literal["tokenizer", "config", "fallback"]:
    """Make sure ``tokenizer.chat_template`` is set and say where it came from."""
    if override:
        tokenizer.chat_template = override
        return "config"
    if getattr(tokenizer, "chat_template", None):
        return "tokenizer"
    tokenizer.chat_template = FALLBACK_CHAT_TEMPLATE
    return "fallback"


def ensure_pad_token(tokenizer: Any) -> bool:
    """Causal LMs often have no pad token; padding with EOS is safe because padded positions are masked."""
    if tokenizer.pad_token_id is not None:
        return False
    if tokenizer.eos_token is None:
        raise DataValidationError("the tokenizer has neither a pad token nor an EOS token; cannot batch examples")
    tokenizer.pad_token = tokenizer.eos_token
    return True


def render_chat(tokenizer: Any, messages: Sequence[ChatMessage], *, add_generation_prompt: bool) -> str:
    return str(
        tokenizer.apply_chat_template(
            [{"role": m.role, "content": m.content} for m in messages], tokenize=False, add_generation_prompt=add_generation_prompt
        )
    )


def _ids(tokenizer: Any, text: str) -> list[int]:
    # The template already contains every special token, so none may be added a second time.
    return list(tokenizer(text, add_special_tokens=False)["input_ids"])


class EncodedExample(BaseModel):
    id: str
    input_ids: list[int]
    labels: list[int]
    prompt_length: int
    full_length: int = Field(..., description="Token count before truncation")
    completion_tokens: int = Field(..., description="Supervised tokens before truncation")
    truncated_tokens: int = 0
    prefix_ok: bool = True


def encode_prompt(tokenizer: Any, messages: Sequence[ChatMessage]) -> list[int]:
    """Token ids of the inference prompt (conversation + generation prompt)."""
    return _ids(tokenizer, render_chat(tokenizer, messages, add_generation_prompt=True))


def encode_completion(tokenizer: Any, prompt_messages: Sequence[ChatMessage], completion: str) -> tuple[list[int], list[int], bool]:
    """Return ``(prompt_ids, completion_ids, prefix_ok)`` for one prompt/completion pair.

    The completion ids are whatever the chat template appends after the generation prompt (including its
    end-of-turn token). When a template does not render the prompt as an exact prefix of the full
    conversation, the completion is tokenized on its own and EOS is appended; ``prefix_ok`` is False so the
    mismatch is reported rather than silently training on a different format than inference uses.
    """
    prompt_ids = encode_prompt(tokenizer, prompt_messages)
    full = [*prompt_messages, ChatMessage(role="assistant", content=completion)]
    full_ids = _ids(tokenizer, render_chat(tokenizer, full, add_generation_prompt=False))
    if len(full_ids) > len(prompt_ids) and full_ids[: len(prompt_ids)] == prompt_ids:
        return prompt_ids, full_ids[len(prompt_ids) :], True
    completion_ids = _ids(tokenizer, completion)
    if tokenizer.eos_token_id is not None:
        completion_ids.append(int(tokenizer.eos_token_id))
    return prompt_ids, completion_ids, False


def encode_example(tokenizer: Any, example: ChatExample, *, max_length: int, train_on_prompt: bool = False) -> EncodedExample:
    prompt_ids, completion_ids, prefix_ok = encode_completion(tokenizer, example.prompt_messages, example.completion)
    input_ids = prompt_ids + completion_ids
    labels = (list(prompt_ids) if train_on_prompt else [IGNORE_INDEX] * len(prompt_ids)) + list(completion_ids)
    full_length = len(input_ids)
    return EncodedExample(
        id=example.id,
        input_ids=input_ids[:max_length],
        labels=labels[:max_length],
        prompt_length=min(len(prompt_ids), max_length),
        full_length=full_length,
        completion_tokens=len(completion_ids),
        truncated_tokens=max(0, full_length - max_length),
        prefix_ok=prefix_ok,
    )


def _length_stats(lengths: list[int]) -> LengthStats | None:
    if not lengths:
        return None
    arr = np.asarray(lengths, dtype=float)
    return LengthStats(min=int(arr.min()), mean=float(arr.mean()), p50=float(np.percentile(arr, 50)), p95=float(np.percentile(arr, 95)), max=int(arr.max()))


def tokenize_examples(
    tokenizer: Any, examples: Sequence[ChatExample], *, max_length: int, train_on_prompt: bool = False
) -> tuple[list[EncodedExample], TruncationStats]:
    """Tokenize a split. Examples whose completion is truncated away entirely are dropped and counted."""
    kept, lengths = [], []
    stats = TruncationStats(n_examples=len(examples), n_kept=0, max_length=max_length)
    unk_id = getattr(tokenizer, "unk_token_id", None)
    n_tokens = n_unk = 0
    for ex in examples:
        enc = encode_example(tokenizer, ex, max_length=max_length, train_on_prompt=train_on_prompt)
        lengths.append(enc.full_length)
        n_tokens += len(enc.input_ids)
        if unk_id is not None:
            n_unk += sum(t == unk_id for t in enc.input_ids)
        stats.completion_tokens_total += enc.completion_tokens
        lost = min(enc.truncated_tokens, enc.completion_tokens)
        stats.completion_tokens_truncated += lost
        if lost >= enc.completion_tokens:
            stats.n_dropped += 1
            continue
        if lost:
            stats.n_truncated += 1
        kept.append(enc)
    stats.n_kept = len(kept)
    stats.token_length = _length_stats(lengths)
    stats.unk_token_rate = (n_unk / n_tokens) if unk_id is not None and n_tokens else None
    return kept, stats


def validate_chat_template(
    tokenizer: Any, examples: Sequence[ChatExample], *, override: str | None = None, max_examples: int = 50
) -> TemplateReport:
    """Check that the chat template can be trusted for training *and* inference.

    The decisive check is ``generation_prompt_is_prefix``: the prompt the model sees at inference time
    (with ``add_generation_prompt=True``) must tokenize to an exact prefix of the text it was trained on.
    If it does not, the fine-tuned model is evaluated on a format it never saw.
    """
    source = ensure_chat_template(tokenizer, override)
    report = TemplateReport(ok=False, template_source=source, renders=False)
    if source == "fallback":
        report.warnings.append("the tokenizer has no chat template; a plain-text '### User / ### Assistant' fallback template is used")
    try:
        report.pad_token_fallback = ensure_pad_token(tokenizer)
    except DataValidationError as exc:
        report.errors.append(str(exc))
    for name in ("bos_token", "eos_token", "pad_token", "unk_token"):
        token = getattr(tokenizer, name, None)
        token_id = getattr(tokenizer, f"{name}_id", None)
        report.special_tokens[name] = SpecialTokenInfo(token=token, id=token_id, present=token is not None and token_id is not None)
    if not report.special_tokens["eos_token"].present:
        report.errors.append("the tokenizer has no EOS token: generation cannot terminate and completions cannot be delimited")
    if report.pad_token_fallback:
        report.warnings.append("no pad token: EOS is used for padding (padded positions are masked out of the loss)")

    sample = list(examples[:max_examples])
    report.examples_checked = len(sample)
    prefix_flags, eos_flags, distinct_flags = [], [], []
    for ex in sample:
        try:
            with_prompt = render_chat(tokenizer, ex.prompt_messages, add_generation_prompt=True)
            without_prompt = render_chat(tokenizer, ex.prompt_messages, add_generation_prompt=False)
            full = render_chat(tokenizer, ex.messages, add_generation_prompt=False)
            _, completion_ids, prefix_ok = encode_completion(tokenizer, ex.prompt_messages, ex.completion)
        except Exception as exc:  # jinja errors, role alternation errors raised by strict templates ...
            report.errors.append(f"chat template failed to render example '{ex.id}': {type(exc).__name__}: {exc}"[:500])
            break
        if report.rendered_example is None:
            report.rendered_example = full[:2000]
        if not full.strip():
            report.errors.append(f"chat template rendered example '{ex.id}' to an empty string")
            break
        distinct_flags.append(with_prompt != without_prompt)
        prefix_flags.append(prefix_ok)
        eos_flags.append(tokenizer.eos_token_id is not None and int(tokenizer.eos_token_id) in completion_ids)
    else:
        report.renders = bool(sample)
    if report.renders:
        report.generation_prompt_distinct = all(distinct_flags)
        report.generation_prompt_is_prefix = all(prefix_flags)
        report.completion_ends_with_eos = all(eos_flags)
        if not report.generation_prompt_distinct:
            report.warnings.append("add_generation_prompt has no effect on this template: the model is not told when the assistant turn starts")
        if not report.generation_prompt_is_prefix:
            report.warnings.append(
                "the inference prompt is not a token prefix of the training text; completions are tokenized separately and EOS is appended"
            )
        if not report.completion_ends_with_eos:
            report.warnings.append("the template does not emit the EOS token after the assistant turn; generation may not stop")
        try:
            probe = [ChatMessage(role="system", content="probe-system"), ChatMessage(role="user", content="probe-user")]
            report.system_role_supported = "probe-system" in render_chat(tokenizer, probe, add_generation_prompt=True)
        except Exception:
            report.system_role_supported = False
        if any(m.role == "system" for ex in sample for m in ex.messages) and not report.system_role_supported:
            report.errors.append("the data contains system messages but the chat template does not render the system role")
    elif not sample:
        report.errors.append("no examples to validate the chat template with")
    report.ok = report.renders and not report.errors
    return report


def collate(encoded: Sequence[EncodedExample], pad_token_id: int) -> dict[str, Any]:
    """Right-pad a batch; padded positions get ``attention_mask=0`` and ``labels=-100``."""
    import torch

    width = max(len(e.input_ids) for e in encoded)
    input_ids = torch.full((len(encoded), width), pad_token_id, dtype=torch.long)
    labels = torch.full((len(encoded), width), IGNORE_INDEX, dtype=torch.long)
    mask = torch.zeros((len(encoded), width), dtype=torch.long)
    for i, e in enumerate(encoded):
        n = len(e.input_ids)
        input_ids[i, :n] = torch.tensor(e.input_ids, dtype=torch.long)
        labels[i, :n] = torch.tensor(e.labels, dtype=torch.long)
        mask[i, :n] = 1
    return {"input_ids": input_ids, "attention_mask": mask, "labels": labels}
