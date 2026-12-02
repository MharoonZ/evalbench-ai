"""Fixtures for the safety engine tests: the bundled suite and mock-profile providers."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from safety_testkit import SUITE_DIR

from eval_engine.core.types import ModelConfig, RetryPolicy
from eval_engine.providers.base import ModelProvider
from eval_engine.providers.registry import create_provider
from eval_engine.safety import SafetySuite, load_suite


@pytest.fixture(scope="session")
def suite() -> SafetySuite:
    return load_suite(SUITE_DIR)


@pytest.fixture()
def mock_provider() -> Callable[..., ModelProvider]:
    def make(model_id: str = "mock-strong", **extra: Any) -> ModelProvider:
        return create_provider(
            ModelConfig(name=model_id, provider="mock", model_id=model_id, retry=RetryPolicy(max_retries=0), extra={"latency_ms": 0, **extra})
        )

    return make
