"""Causal multi-head self-attention with an optional KV cache.

The attention math follows book listing 3.5. The KV cache follows the book's bonus
material (``ch04/03_kv-cache``): during generation, keys and values of already
processed tokens are kept so each new token only needs one projection instead of
re-running the whole prefix.
"""

from __future__ import annotations

import torch
from torch import nn


class MultiHeadAttention(nn.Module):
    """Causal multi-head self-attention.

    Args:
        d_in: Input feature size.
        d_out: Output feature size; must be divisible by ``num_heads``.
        context_length: Maximum sequence length (size of the causal mask).
        dropout: Dropout probability applied to the attention weights.
        num_heads: Number of attention heads.
        qkv_bias: Whether the query/key/value projections use a bias.
    """

    mask: torch.Tensor

    def __init__(
        self,
        d_in: int,
        d_out: int,
        context_length: int,
        dropout: float,
        num_heads: int,
        qkv_bias: bool = False,
    ) -> None:
        super().__init__()
        if d_out % num_heads != 0:
            raise ValueError(f"d_out ({d_out}) must be divisible by num_heads ({num_heads})")
        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads
        self.context_length = context_length
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)
        # Kept as a persistent buffer, exactly like the book, so state dicts saved from
        # the chapter notebooks load into this module without key mismatches.
        self.register_buffer(
            "mask", torch.triu(torch.ones(context_length, context_length), diagonal=1)
        )
        # KV cache, shape (batch, num_heads, cached_tokens, head_dim) once populated.
        self.cache_k: torch.Tensor | None = None
        self.cache_v: torch.Tensor | None = None
        self.ptr_current_pos = 0

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        b, num_tokens, _ = x.shape
        return x.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(self, x: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
        """Attend over ``x`` of shape ``(batch, num_tokens, d_in)``.

        With ``use_cache=True`` the keys/values of ``x`` are appended to the cache and
        the queries attend over everything cached so far. Call :meth:`reset_cache`
        before starting a new sequence.

        Raises:
            ValueError: If ``x`` is longer than ``context_length``.
            RuntimeError: If the cache would grow beyond ``context_length``.
        """
        b, num_tokens, _ = x.shape
        if num_tokens > self.context_length:
            raise ValueError(
                f"Sequence length {num_tokens} exceeds context_length {self.context_length}"
            )

        queries = self._split_heads(self.W_query(x))
        keys_new = self._split_heads(self.W_key(x))
        values_new = self._split_heads(self.W_value(x))

        if use_cache:
            start = self.ptr_current_pos
            end = start + num_tokens
            if end > self.context_length:
                raise RuntimeError(
                    f"KV cache full: {end} tokens exceed context_length {self.context_length}"
                )
            if self.cache_k is None or self.cache_v is None:
                keys, values = keys_new, values_new
            else:
                keys = torch.cat([self.cache_k, keys_new], dim=2)
                values = torch.cat([self.cache_v, values_new], dim=2)
            self.cache_k, self.cache_v = keys, values
            self.ptr_current_pos = end
            # Rows: absolute positions of the new queries; columns: all cached keys.
            mask_bool = self.mask.bool()[start:end, :end]
        else:
            keys, values = keys_new, values_new
            mask_bool = self.mask.bool()[:num_tokens, :num_tokens]

        attn_scores = queries @ keys.transpose(2, 3)
        attn_scores.masked_fill_(mask_bool, -torch.inf)
        attn_weights = torch.softmax(attn_scores / keys.shape[-1] ** 0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)

        context_vec = (attn_weights @ values).transpose(1, 2)
        context_vec = context_vec.contiguous().view(b, num_tokens, self.d_out)
        out: torch.Tensor = self.out_proj(context_vec)
        return out

    def attention_weights(self, x: torch.Tensor) -> torch.Tensor:
        """Return the causal attention weights for ``x`` without using the KV cache.

        The same math as :meth:`forward` (scaled dot product, causal mask, softmax)
        but without dropout, stopping before the values are mixed. Used to visualise
        what each head attends to.

        Returns:
            Weights of shape ``(batch, num_heads, num_tokens, num_tokens)``; each row
            sums to 1 and is zero above the diagonal.
        """
        num_tokens = x.shape[1]
        if num_tokens > self.context_length:
            raise ValueError(
                f"Sequence length {num_tokens} exceeds context_length {self.context_length}"
            )
        queries = self._split_heads(self.W_query(x))
        keys = self._split_heads(self.W_key(x))
        attn_scores = queries @ keys.transpose(2, 3)
        attn_scores.masked_fill_(self.mask.bool()[:num_tokens, :num_tokens], -torch.inf)
        return torch.softmax(attn_scores / keys.shape[-1] ** 0.5, dim=-1)

    def reset_cache(self) -> None:
        """Drop all cached keys/values."""
        self.cache_k, self.cache_v = None, None
        self.ptr_current_pos = 0
