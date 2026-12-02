"""Shared fixtures for the fine-tuning tests.

A tiny base model is "pre-trained" once per session and reused through the *real-model path*
(``model.kind='pretrained'`` pointing at a local directory), which keeps the suite fast and exercises the
same loading code a user-supplied model directory goes through.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("tokenizers")

from eval_engine.fine_tuning import FineTuneConfig, default_config  # noqa: E402
from eval_engine.fine_tuning.modeling import load_base_model  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def _single_thread() -> Iterator[None]:
    """Tiny matrices: one thread is faster and avoids contention with other processes on CI."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope="session")
def base_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("tiny-base")
    cfg = default_config("sft", output_dir=str(out), model={"kind": "tiny", "tiny": {"pretrain_steps": 60}})
    load_base_model(cfg, "cpu", out)
    return out / "base"


@pytest.fixture(scope="session")
def tiny(base_dir: Path) -> tuple[Any, Any]:
    """(model, tokenizer) loaded from the session base checkpoint. Treat as read-only."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(base_dir, local_files_only=True).eval()
    return model, AutoTokenizer.from_pretrained(base_dir, local_files_only=True)


@pytest.fixture()
def make_config(base_dir: Path, tmp_path: Path) -> Callable[..., FineTuneConfig]:
    """Build a fast config on top of the shared base checkpoint."""

    def factory(method: str = "sft", **overrides: Any) -> FineTuneConfig:
        raw = default_config(method).model_dump()
        raw["output_dir"] = str(tmp_path / "run")
        raw["model"] = {"kind": "pretrained", "name_or_path": str(base_dir), "local_files_only": True}
        raw["evaluation"]["n_resamples"] = 300
        for key, value in overrides.items():
            if isinstance(value, dict) and isinstance(raw.get(key), dict):
                raw[key] = {**raw[key], **value}
            else:
                raw[key] = value
        return FineTuneConfig.model_validate(raw)

    return factory
