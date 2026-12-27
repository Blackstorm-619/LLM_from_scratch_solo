"""Server configuration, read from ``LLM_*`` environment variables (or a ``.env`` file)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

DEFAULT_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]


class Settings(BaseSettings):
    """API settings.

    Environment variables (all optional):

    - ``LLM_MODEL_DIR``: root folder for weights and checkpoints (default ``checkpoints``).
    - ``LLM_BASE_WEIGHTS`` / ``LLM_INSTRUCT_CHECKPOINT`` / ``LLM_CLASSIFIER_CHECKPOINT``:
      override individual file paths.
    - ``LLM_DEVICE``: ``auto`` (default), ``cpu``, ``cuda`` or ``mps``.
    - ``LLM_ALLOWED_ORIGINS``: comma-separated CORS origins (default: the Vite dev server).
    - ``LLM_LOCK_TIMEOUT_S``: how long a request waits for a busy model before a 503.
    """

    model_config = SettingsConfigDict(
        env_prefix="LLM_", env_file=".env", extra="ignore", protected_namespaces=()
    )

    model_dir: Path = Path("checkpoints")
    base_weights: Path | None = None
    instruct_checkpoint: Path | None = None
    classifier_checkpoint: Path | None = None
    device: str = "auto"
    allowed_origins: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: list(DEFAULT_ORIGINS)
    )
    lock_timeout_s: float = Field(default=30.0, gt=0)
    max_body_bytes: int = Field(default=64 * 1024, gt=0)

    @field_validator("allowed_origins", mode="before")
    @classmethod
    def _split_origins(cls, value: object) -> object:
        if isinstance(value, str):
            return [origin.strip() for origin in value.split(",") if origin.strip()]
        return value

    @property
    def base_weights_path(self) -> Path:
        return self.base_weights or self.model_dir / "gpt2" / "124M" / "model.safetensors"

    @property
    def instruct_checkpoint_path(self) -> Path:
        return self.instruct_checkpoint or self.model_dir / "llm_checkpoints" / "gpt2-355M-sft.pt"

    @property
    def classifier_checkpoint_path(self) -> Path:
        return (
            self.classifier_checkpoint or self.model_dir / "llm_checkpoints" / "spam_classifier.pt"
        )
