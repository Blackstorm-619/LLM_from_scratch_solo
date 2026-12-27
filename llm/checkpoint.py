"""Self-describing checkpoints for fine-tuned models.

The book saves a bare ``state_dict``; to rebuild the model you must also know its
config, and the classifier only works if inference pads to the *training*
``max_length``. A checkpoint here is a dict::

    {
        "format_version": 1,
        "kind": "classifier" | "instruct" | "base",
        "config": GPTConfig.to_dict(),
        "state_dict": {...},           # causal-mask buffers stripped
        "max_length": int | None,      # classifier padding length
        "labels": [str, ...] | None,   # classifier class names
        "metadata": {...},             # e.g. base model, metrics, hyperparameters
    }

Loading uses ``torch.load(weights_only=True)``, which refuses to unpickle arbitrary
objects, so a checkpoint from an untrusted source cannot execute code.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast, get_args

import torch
from torch import nn

from llm.config import GPTConfig
from llm.model import GPTModel

CheckpointKind = Literal["classifier", "instruct", "base"]
FORMAT_VERSION = 1
_MASK_SUFFIX = ".att.mask"


class CheckpointError(ValueError):
    """The file is not a valid checkpoint for this package."""


@dataclass(frozen=True)
class Checkpoint:
    """A loaded checkpoint and the model rebuilt from it."""

    kind: CheckpointKind
    config: GPTConfig
    model: GPTModel
    max_length: int | None = None
    labels: tuple[str, ...] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def save_checkpoint(
    path: str | Path,
    model: GPTModel,
    *,
    kind: CheckpointKind,
    max_length: int | None = None,
    labels: Sequence[str] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Atomically write a checkpoint.

    The causal-mask buffers (``context_length²`` floats per layer — ~100 MB for GPT-2
    medium at 1024 tokens) are deterministic, so they are not stored.

    Raises:
        CheckpointError: If a classifier checkpoint lacks ``max_length``/``labels``
            or the labels do not match the output head.
    """
    if kind not in get_args(CheckpointKind):
        raise CheckpointError(f"Unknown checkpoint kind {kind!r}")
    if kind == "classifier":
        if max_length is None or not labels:
            raise CheckpointError("Classifier checkpoints need max_length and labels")
        if len(labels) != model.out_head.out_features:
            raise CheckpointError(
                f"{len(labels)} labels for a {model.out_head.out_features}-way output head"
            )

    state_dict = {
        k: v.detach().cpu() for k, v in model.state_dict().items() if not k.endswith(_MASK_SUFFIX)
    }
    payload: dict[str, Any] = {
        "format_version": FORMAT_VERSION,
        "kind": kind,
        "config": model.cfg.to_dict(),
        "state_dict": state_dict,
        "max_length": max_length,
        "labels": list(labels) if labels else None,
        "metadata": dict(metadata or {}),
    }

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    os.close(fd)
    try:
        torch.save(payload, tmp)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return path


def load_checkpoint(path: str | Path, device: torch.device | str = "cpu") -> Checkpoint:
    """Load a checkpoint written by :func:`save_checkpoint` and rebuild its model.

    Returns:
        The checkpoint with its model in eval mode on ``device``.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        CheckpointError: If the file is not a valid checkpoint (for example a bare
            ``state_dict`` saved by the book's notebooks).
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No checkpoint at {path}")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:  # unpickling errors have no common base class
        raise CheckpointError(f"{path} could not be read as a checkpoint: {exc}") from exc

    if not isinstance(payload, dict) or "state_dict" not in payload or "config" not in payload:
        raise CheckpointError(
            f"{path} is not a llm-from-scratch checkpoint (a bare state_dict from the "
            "notebooks?). Re-create it with scripts/train_classifier.py or train_instruct.py."
        )
    version = payload.get("format_version")
    if version != FORMAT_VERSION:
        raise CheckpointError(f"Unsupported checkpoint format_version {version!r}")
    kind = payload.get("kind")
    if kind not in get_args(CheckpointKind):
        raise CheckpointError(f"Unknown checkpoint kind {kind!r}")

    config = GPTConfig.from_dict(payload["config"])
    state_dict: dict[str, torch.Tensor] = payload["state_dict"]
    model = GPTModel(config)
    head_weight = state_dict.get("out_head.weight")
    if head_weight is not None and head_weight.shape[0] != config.vocab_size:
        # Classifier: rebuild the smaller head before loading (book section 6.5).
        model.out_head = nn.Linear(config.emb_dim, head_weight.shape[0])

    result = model.load_state_dict(state_dict, strict=False)
    missing = [k for k in result.missing_keys if not k.endswith(_MASK_SUFFIX)]
    if missing or result.unexpected_keys:
        raise CheckpointError(
            f"State dict does not match the config: missing={missing}, "
            f"unexpected={list(result.unexpected_keys)}"
        )

    labels = payload.get("labels")
    return Checkpoint(
        kind=cast(CheckpointKind, kind),
        config=config,
        model=model.to(device).eval(),
        max_length=payload.get("max_length"),
        labels=tuple(labels) if labels else None,
        metadata=dict(payload.get("metadata") or {}),
    )
