"""Configuration, read once, in one place.

`Settings.from_env` is a factory method of the most common Python kind: a classmethod that builds
an instance some other way than the constructor does (see also `dict.fromkeys`,
`datetime.fromtimestamp`, `Path.home`).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class Settings:
    env: str = "dev"
    api_key: str | None = None
    chat_model: str = "hosted-large"
    embed_model: str = "embed-v1"
    index: str = "docs"

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> "Settings":
        """One variable names the environment, with one default, read here and nowhere else."""
        e = os.environ if environ is None else environ
        return cls(
            env=e.get("APP_ENV", "dev").strip().lower(),
            api_key=e.get("LLM_API_KEY") or None,
            chat_model=e.get("CHAT_MODEL", cls.chat_model),
            embed_model=e.get("EMBED_MODEL", cls.embed_model),
            index=e.get("INDEX_NAME", cls.index),
        )

    def __repr__(self) -> str:  # never print the key
        key = "set" if self.api_key else "missing"
        return (f"Settings(env={self.env!r}, api_key={key}, chat_model={self.chat_model!r}, "
                f"embed_model={self.embed_model!r}, index={self.index!r})")
