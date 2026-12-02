"""Provider registry."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from eval_engine.core.types import ModelConfig
    from eval_engine.providers.base import ModelProvider, ProviderCapabilities

_PROVIDERS: dict[str, type[ModelProvider]] = {}


class UnknownProviderError(KeyError):
    pass


def register_provider(name: str) -> Callable[[type[ModelProvider]], type[ModelProvider]]:
    def deco(cls: type[ModelProvider]) -> type[ModelProvider]:
        cls.name = name
        _PROVIDERS[name] = cls
        return cls

    return deco


def _ensure_loaded() -> None:
    import eval_engine.providers  # noqa: F401  (imports the built-in adapters)


def get_provider_class(name: str) -> type[ModelProvider]:
    _ensure_loaded()
    try:
        return _PROVIDERS[name]
    except KeyError:
        raise UnknownProviderError(f"unknown provider '{name}'. Known: {', '.join(sorted(_PROVIDERS))}") from None


def create_provider(config: ModelConfig, **kwargs: Any) -> ModelProvider:
    return get_provider_class(config.provider)(config, **kwargs)


def list_providers() -> dict[str, ProviderCapabilities]:
    _ensure_loaded()
    return {name: cls.capabilities_for("") for name, cls in sorted(_PROVIDERS.items())}
