"""Model configuration (book chapters 4-5).

The book passes configs around as plain dicts (``GPT_CONFIG_124M``); here a frozen,
validated dataclass is used instead so that typos and impossible shapes fail at
construction time rather than deep inside a forward pass.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields, replace
from typing import Any, Literal, get_args

GPT2Size = Literal["124M", "355M", "774M", "1558M"]
GPT2_SIZES: tuple[GPT2Size, ...] = get_args(GPT2Size)

#: Architecture of OpenAI's released GPT-2 checkpoints (book section 5.5).
_GPT2_ARCHITECTURES: dict[GPT2Size, dict[str, int]] = {
    "124M": {"emb_dim": 768, "n_layers": 12, "n_heads": 12},
    "355M": {"emb_dim": 1024, "n_layers": 24, "n_heads": 16},
    "774M": {"emb_dim": 1280, "n_layers": 36, "n_heads": 20},
    "1558M": {"emb_dim": 1600, "n_layers": 48, "n_heads": 25},
}


@dataclass(frozen=True, slots=True)
class GPTConfig:
    """Hyperparameters of a GPT-2 style model.

    Attributes:
        vocab_size: Number of token ids (50,257 for the GPT-2 BPE tokenizer).
        context_length: Maximum number of tokens the model attends over.
        emb_dim: Embedding / hidden size.
        n_heads: Number of attention heads; must divide ``emb_dim``.
        n_layers: Number of transformer blocks.
        drop_rate: Dropout probability used throughout the model.
        qkv_bias: Whether the query/key/value projections have a bias term.
            OpenAI's GPT-2 weights use biases, so this must be ``True`` when
            loading them.
    """

    vocab_size: int = 50257
    context_length: int = 1024
    emb_dim: int = 768
    n_heads: int = 12
    n_layers: int = 12
    drop_rate: float = 0.1
    qkv_bias: bool = False

    def __post_init__(self) -> None:
        for name in ("vocab_size", "context_length", "emb_dim", "n_heads", "n_layers"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"GPTConfig.{name} must be a positive int, got {value!r}")
        if self.emb_dim % self.n_heads != 0:
            raise ValueError(
                f"emb_dim ({self.emb_dim}) must be divisible by n_heads ({self.n_heads})"
            )
        if not 0.0 <= float(self.drop_rate) < 1.0:
            raise ValueError(f"drop_rate must be in [0, 1), got {self.drop_rate!r}")
        if not isinstance(self.qkv_bias, bool):
            raise ValueError(f"qkv_bias must be a bool, got {self.qkv_bias!r}")

    @property
    def head_dim(self) -> int:
        """Size of each attention head."""
        return self.emb_dim // self.n_heads

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable dict (stored alongside checkpoints)."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> GPTConfig:
        """Build a config from a dict such as the book's ``GPT_CONFIG_124M``.

        Raises:
            ValueError: If ``data`` contains keys that are not config fields.
        """
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Unknown GPTConfig keys: {sorted(unknown)}")
        return cls(**dict(data))

    def with_overrides(self, **overrides: Any) -> GPTConfig:
        """Return a copy with some fields replaced (validated again)."""
        return replace(self, **overrides)


#: The book's chapter 4 configuration (``GPT_CONFIG_124M``). Chapter 5 pretraining
#: uses ``GPT_CONFIG_124M.with_overrides(context_length=256)`` to train on a laptop.
GPT_CONFIG_124M = GPTConfig()


def gpt2_config(
    size: GPT2Size = "124M",
    *,
    context_length: int = 1024,
    drop_rate: float = 0.0,
) -> GPTConfig:
    """Return the config matching an OpenAI GPT-2 checkpoint (book section 5.5).

    Args:
        size: One of ``"124M"``, ``"355M"``, ``"774M"``, ``"1558M"``.
        context_length: Context window; the released weights support up to 1024.
        drop_rate: Dropout; the book uses 0.0 when fine-tuning pretrained weights.

    Raises:
        ValueError: For an unknown size or a context length above 1024.
    """
    if size not in _GPT2_ARCHITECTURES:
        raise ValueError(f"Unknown GPT-2 size {size!r}; expected one of {GPT2_SIZES}")
    if context_length > 1024:
        raise ValueError("GPT-2 positional embeddings only cover 1024 positions")
    return GPTConfig(
        vocab_size=50257,
        context_length=context_length,
        drop_rate=drop_rate,
        qkv_bias=True,
        **_GPT2_ARCHITECTURES[size],
    )
