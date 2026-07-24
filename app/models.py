"""Model routing over LiteLLM — active model, runtime switching, graceful degrade."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from .config import Config


class ModelError(Exception):
    """Raised when a requested model is unknown or unavailable."""


@dataclass
class ResolvedModel:
    name: str
    litellm_model: str
    call_kwargs: dict = field(default_factory=dict)


class Router:
    def __init__(self, config: Config):
        self.config = config
        self.active = config.default_model

    def availability(self) -> dict[str, bool]:
        return self.config.availability()

    def switch(self, name: str) -> str:
        if name not in self.config.models:
            raise ModelError(f"unknown model '{name}'. known: {list(self.config.models)}")
        if not self.config.is_available(name):
            env = self.config.models[name].api_key_env
            raise ModelError(f"model '{name}' unavailable: set {env}")
        self.active = name
        return f"switched to '{name}'"

    def resolve(self, name: str | None = None) -> ResolvedModel:
        name = name or self.active
        if not self.config.is_available(name):
            raise ModelError(f"active model '{name}' is unavailable")
        cfg = self.config.models[name]
        call_kwargs: dict = {}
        if cfg.api_base:
            call_kwargs["api_base"] = cfg.api_base
        if cfg.api_key_env:
            call_kwargs["api_key"] = os.environ.get(cfg.api_key_env)
        return ResolvedModel(name=name, litellm_model=cfg.litellm_model, call_kwargs=call_kwargs)
