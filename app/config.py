"""Load and validate config/klabauter.yaml — models + runtime settings.

A model is "available" if it needs no API key (e.g. local ollama) or its
api_key_env is set. Missing keys degrade gracefully: the model is reported
unavailable, never a crash.
"""

from __future__ import annotations

import os
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, model_validator


class ModelConfig(BaseModel):
    litellm_model: str
    api_key_env: str | None = None
    api_base: str | None = None
    vision: bool = False


class Settings(BaseModel):
    max_tool_iterations: int = 25
    task_wall_clock_s: int = 300
    no_progress_repeats: int = 3
    stt_model: str = "distil-large-v3"


class Config(BaseModel):
    models: dict[str, ModelConfig]
    default_model: str
    settings: Settings = Field(default_factory=Settings)

    @model_validator(mode="after")
    def _default_must_exist(self) -> "Config":
        if self.default_model not in self.models:
            raise ValueError(
                f"default_model '{self.default_model}' not in models {list(self.models)}"
            )
        return self

    def key_present(self, name: str) -> bool:
        cfg = self.models[name]
        if cfg.api_key_env is None:
            return True
        return bool(os.environ.get(cfg.api_key_env))

    def is_available(self, name: str) -> bool:
        return name in self.models and self.key_present(name)

    def availability(self) -> dict[str, bool]:
        return {name: self.is_available(name) for name in self.models}


def load_config(path: str | Path = "config/klabauter.yaml") -> Config:
    data = yaml.safe_load(Path(path).read_text())
    return Config.model_validate(data)
