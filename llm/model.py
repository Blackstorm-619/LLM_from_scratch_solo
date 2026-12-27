"""GPT-2 architecture (book chapter 4), extended with KV-cache support.

Module and parameter names deliberately match the book (``tok_emb``, ``trf_blocks``,
``att.W_query``, ``norm1.scale`` …) so state dicts from the chapter notebooks and the
book's weight-loading code work unchanged.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from llm.attention import MultiHeadAttention
from llm.config import GPTConfig

_GELU_COEF = math.sqrt(2.0 / math.pi)


class GELU(nn.Module):
    """GELU activation, tanh approximation as used by GPT-2 (book section 4.3)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 0.5 * x * (1.0 + torch.tanh(_GELU_COEF * (x + 0.044715 * torch.pow(x, 3))))


class LayerNorm(nn.Module):
    """Layer normalisation with learnable ``scale``/``shift`` (book section 4.2)."""

    def __init__(self, emb_dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * norm_x + self.shift


class FeedForward(nn.Module):
    """Position-wise MLP with a 4x expansion (book section 4.3)."""

    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg.emb_dim, 4 * cfg.emb_dim),
            GELU(),
            nn.Linear(4 * cfg.emb_dim, cfg.emb_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.layers(x)
        return out


class TransformerBlock(nn.Module):
    """Pre-LayerNorm transformer block with residual connections (book section 4.5)."""

    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.att = MultiHeadAttention(
            d_in=cfg.emb_dim,
            d_out=cfg.emb_dim,
            context_length=cfg.context_length,
            num_heads=cfg.n_heads,
            dropout=cfg.drop_rate,
            qkv_bias=cfg.qkv_bias,
        )
        self.ff = FeedForward(cfg)
        self.norm1 = LayerNorm(cfg.emb_dim)
        self.norm2 = LayerNorm(cfg.emb_dim)
        self.drop_shortcut = nn.Dropout(cfg.drop_rate)

    def forward(self, x: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
        shortcut = x
        x = self.att(self.norm1(x), use_cache=use_cache)
        x = self.drop_shortcut(x) + shortcut

        shortcut = x
        x = self.ff(self.norm2(x))
        out: torch.Tensor = self.drop_shortcut(x) + shortcut
        return out


class GPTModel(nn.Module):
    """GPT-2 style decoder-only language model (book listing 4.7).

    ``forward`` returns logits of shape ``(batch, num_tokens, vocab_size)``; the
    classifier from chapter 6 swaps ``out_head`` for a smaller linear layer.
    """

    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.emb_dim)
        self.pos_emb = nn.Embedding(cfg.context_length, cfg.emb_dim)
        self.drop_emb = nn.Dropout(cfg.drop_rate)
        self.trf_blocks = nn.Sequential(*[TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = LayerNorm(cfg.emb_dim)
        self.out_head = nn.Linear(cfg.emb_dim, cfg.vocab_size, bias=False)
        # Absolute position of the next token when generating with the KV cache.
        self.current_pos = 0

    def forward(self, in_idx: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
        """Run the model on token ids of shape ``(batch, num_tokens)``.

        Args:
            in_idx: Token ids.
            use_cache: Append to / read from the per-layer KV cache. Positions continue
                from the previous cached call; call :meth:`reset_kv_cache` first.

        Raises:
            ValueError: If the sequence is longer than the context length.
            RuntimeError: If cached generation would exceed the context length.
        """
        _, seq_len = in_idx.shape
        context_length = self.cfg.context_length
        if use_cache:
            start, end = self.current_pos, self.current_pos + seq_len
            if end > context_length:
                raise RuntimeError(
                    f"KV cache full: {end} tokens exceed context_length {context_length}"
                )
            self.current_pos = end
        else:
            if seq_len > context_length:
                raise ValueError(
                    f"Sequence length {seq_len} exceeds context_length {context_length}"
                )
            start, end = 0, seq_len

        pos_ids = torch.arange(start, end, device=in_idx.device)
        x = self.drop_emb(self.tok_emb(in_idx) + self.pos_emb(pos_ids))
        for block in self.trf_blocks:
            x = block(x, use_cache=use_cache)
        logits: torch.Tensor = self.out_head(self.final_norm(x))
        return logits

    def get_block(self, index: int) -> TransformerBlock:
        """Return transformer block ``index`` (typed accessor for ``trf_blocks[index]``)."""
        block = self.trf_blocks[index]
        assert isinstance(block, TransformerBlock)
        return block

    def reset_kv_cache(self) -> None:
        """Clear the KV cache of every attention layer."""
        self.current_pos = 0
        for i in range(len(self.trf_blocks)):
            self.get_block(i).att.reset_cache()


def count_parameters(model: nn.Module, *, exclude_output_head: bool = False) -> int:
    """Count parameters (book section 4.6).

    GPT-2 ties ``out_head`` to ``tok_emb``; with ``exclude_output_head=True`` the head
    is excluded, which reproduces the "124M" figure (the untied total is ~163M).
    """
    total = sum(p.numel() for p in model.parameters())
    if exclude_output_head and isinstance(model, GPTModel):
        total -= sum(p.numel() for p in model.out_head.parameters())
    return total
