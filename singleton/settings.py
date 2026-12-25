"""Settings as a value, not a singleton: a frozen dataclass, built from whatever mapping you pass.

Production passes os.environ, once, at start-up. A test passes a dict. Nothing is read behind
anyone's back, and nothing can change after it's made.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class Settings:
    model: str = "small-v1"
    max_tokens: int = 256
    environment: str = "dev"

    def __post_init__(self) -> None:
        if self.max_tokens <= 0:
            raise ValueError(f"max_tokens must be positive, got {self.max_tokens}")

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> Settings:
        return cls(
            model=env.get("ASSISTANT_MODEL", cls.model),
            max_tokens=int(env.get("ASSISTANT_MAX_TOKENS", cls.max_tokens)),
            environment=env.get("ASSISTANT_ENV", cls.environment),
        )
