"""Device selection helper."""

from __future__ import annotations

import torch


def resolve_device(name: str = "auto") -> torch.device:
    """Return a torch device.

    Args:
        name: ``"auto"`` picks CUDA, then Apple MPS, then CPU. Anything else is
            passed to :class:`torch.device` (e.g. ``"cpu"``, ``"cuda:1"``).

    Raises:
        ValueError: If a CUDA/MPS device is requested but not available.
    """
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS was requested but is not available")
    return device
