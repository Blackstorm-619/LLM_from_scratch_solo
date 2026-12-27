"""Loading the models once at startup, and handing them out with a lock each."""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import torch

from api.settings import Settings
from llm.checkpoint import CheckpointKind, load_checkpoint
from llm.device import resolve_device
from llm.model import GPTModel
from llm.weights import load_gpt2

logger = logging.getLogger(__name__)

ModelRole = Literal["base", "instruct", "classifier"]
ROLES: tuple[ModelRole, ...] = ("base", "instruct", "classifier")

DISPLAY_NAMES: dict[ModelRole, str] = {
    "base": "GPT-2 124M (pretrained, OpenAI weights)",
    "instruct": "GPT-2 355M (instruction fine-tuned, ch. 7)",
    "classifier": "GPT-2 124M spam classifier (ch. 6)",
}


class ModelUnavailableError(Exception):
    """The requested model failed to load or was not configured."""

    def __init__(self, role: str) -> None:
        super().__init__(f"Model '{role}' is not loaded")
        self.role = role


class ModelBusyError(Exception):
    """The model stayed busy for longer than the configured lock timeout."""


@dataclass
class LoadedModel:
    """A model ready for inference.

    The lock serialises use of the model: the KV cache lives on the module, so two
    concurrent generations on one model would corrupt each other.
    """

    role: ModelRole
    model: GPTModel
    max_length: int | None = None
    labels: tuple[str, ...] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)


@dataclass
class ModelRegistry:
    device: torch.device
    models: dict[ModelRole, LoadedModel] = field(default_factory=dict)
    errors: dict[ModelRole, str] = field(default_factory=dict)

    def get(self, role: ModelRole) -> LoadedModel:
        try:
            return self.models[role]
        except KeyError:
            raise ModelUnavailableError(role) from None


def _require_file(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _load_base(settings: Settings, device: torch.device) -> LoadedModel:
    # Never download at server start: the file must already exist.
    path = _require_file(settings.base_weights_path)
    model = load_gpt2("124M", weights_path=path, device=device)
    return LoadedModel(role="base", model=model, metadata={"source": "openai-community/gpt2"})


def eval_sidecar_path(checkpoint: Path) -> Path:
    """``foo.pt`` -> ``foo.eval.json``: evaluation results kept beside a checkpoint."""
    return checkpoint.with_name(checkpoint.stem + ".eval.json")


def _read_eval_sidecar(checkpoint: Path) -> dict[str, Any]:
    """Load optional evaluation metadata (e.g. the Ollama score) without touching the checkpoint."""
    path = eval_sidecar_path(checkpoint)
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):  # ValueError covers bad JSON and non-UTF-8 bytes
        logger.warning("Ignoring unreadable eval sidecar %s", path)
        return {}
    if not isinstance(data, dict):
        logger.warning("Ignoring eval sidecar %s: expected a JSON object", path)
        return {}
    return data


def _load_finetuned(
    role: ModelRole, path: Path, kind: CheckpointKind, device: torch.device
) -> LoadedModel:
    ckpt = load_checkpoint(_require_file(path), device=device)
    if ckpt.kind != kind:
        raise ValueError(f"expected a '{kind}' checkpoint, got '{ckpt.kind}'")
    ckpt.model.eval()
    return LoadedModel(
        role=role,
        model=ckpt.model,
        max_length=ckpt.max_length,
        labels=ckpt.labels,
        metadata=_with_eval(ckpt.metadata, _read_eval_sidecar(path)),
    )


def _with_eval(metadata: dict[str, Any], evaluation: dict[str, Any]) -> dict[str, Any]:
    return {**metadata, "eval": evaluation} if evaluation else dict(metadata)


def load_registry(settings: Settings) -> ModelRegistry:
    """Load every configured model, recording (not raising) failures."""
    device = resolve_device(settings.device)
    registry = ModelRegistry(device=device)
    loaders: dict[ModelRole, Callable[[], LoadedModel]] = {
        "base": lambda: _load_base(settings, device),
        "instruct": lambda: _load_finetuned(
            "instruct", settings.instruct_checkpoint_path, "instruct", device
        ),
        "classifier": lambda: _load_finetuned(
            "classifier", settings.classifier_checkpoint_path, "classifier", device
        ),
    }
    for role, loader in loaders.items():
        try:
            registry.models[role] = loader()
            logger.info("Loaded model '%s' on %s", role, device)
        except FileNotFoundError as exc:
            registry.errors[role] = "weights or checkpoint file not found"
            logger.warning("Model '%s' not loaded: file not found: %s", role, exc)
        except Exception:
            registry.errors[role] = "failed to load (see server log)"
            logger.exception("Model '%s' failed to load", role)
    return registry
