"""Looking inside a trained GPT: attention maps, logit lens, embedding neighbours.

These helpers back the demo's "glass box" views. They never touch the KV cache,
run in inference mode, and leave the model's train/eval mode as they found it.

Layers are numbered from 1, as in "the output of transformer block 1". Heads are
numbered from 1 too, so the API and UI can show them as is.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from llm.model import GPTModel


@dataclass(frozen=True, slots=True)
class LensLayer:
    """Top predictions read off one layer's hidden states.

    ``token_ids`` and ``probs`` have shape ``(num_tokens, top_n)``: for every input
    position, the most likely next tokens, most likely first.
    """

    layer: int
    token_ids: torch.Tensor
    probs: torch.Tensor


@contextmanager
def _inspecting(model: GPTModel) -> Iterator[None]:
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            yield
    finally:
        model.train(was_training)


def _check_ids(model: GPTModel, idx: torch.Tensor) -> None:
    if idx.dim() != 2 or idx.shape[0] != 1 or idx.shape[1] < 1:
        raise ValueError(f"idx must have shape (1, num_tokens>=1), got {tuple(idx.shape)}")
    if idx.shape[1] > model.cfg.context_length:
        raise ValueError(
            f"Sequence length {idx.shape[1]} exceeds context_length {model.cfg.context_length}"
        )
    if int(idx.min()) < 0 or int(idx.max()) >= model.cfg.vocab_size:
        raise ValueError(f"token ids must be in [0, {model.cfg.vocab_size})")


def _check_layer(model: GPTModel, layer: int) -> None:
    if not 1 <= layer <= model.cfg.n_layers:
        raise ValueError(f"layer must be in [1, {model.cfg.n_layers}], got {layer}")


def _embed(model: GPTModel, idx: torch.Tensor) -> torch.Tensor:
    pos_ids = torch.arange(idx.shape[1], device=idx.device)
    x: torch.Tensor = model.drop_emb(model.tok_emb(idx) + model.pos_emb(pos_ids))
    return x


def default_lens_layers(n_layers: int) -> list[int]:
    """First, one-third, two-thirds and last layer: ``[1, 4, 8, 12]`` for GPT-2 124M."""
    return sorted({1, max(1, n_layers // 3), max(1, 2 * n_layers // 3), n_layers})


def attention_map(
    model: GPTModel, idx: torch.Tensor, *, layer: int, head: int | None = None
) -> torch.Tensor:
    """Causal self-attention weights of one layer for a single prompt.

    Args:
        model: The language model.
        idx: Token ids of shape ``(1, num_tokens)``.
        layer: Transformer block, 1-based.
        head: Attention head, 1-based; ``None`` averages over all heads.

    Returns:
        A ``(num_tokens, num_tokens)`` matrix; row ``i`` is how much token ``i``
        attends to each token ``j <= i``.

    Raises:
        ValueError: For invalid ids, layer or head.
    """
    _check_ids(model, idx)
    _check_layer(model, layer)
    if head is not None and not 1 <= head <= model.cfg.n_heads:
        raise ValueError(f"head must be in [1, {model.cfg.n_heads}], got {head}")
    with _inspecting(model):
        x = _embed(model, idx)
        for i in range(layer - 1):
            x = model.get_block(i)(x)
        block = model.get_block(layer - 1)
        weights = block.att.attention_weights(block.norm1(x))[0]  # (heads, T, T)
        return weights.mean(dim=0) if head is None else weights[head - 1]


def logit_lens(
    model: GPTModel, idx: torch.Tensor, *, layers: Sequence[int], top_n: int = 5
) -> list[LensLayer]:
    """Decode intermediate hidden states with the model's own ``final_norm`` + ``out_head``.

    Shows what the model "would predict" if it stopped after each listed block. The
    last layer's result equals the model's real output distribution.

    Raises:
        ValueError: For invalid ids, layers or ``top_n``.
    """
    _check_ids(model, idx)
    if not layers:
        raise ValueError("layers must not be empty")
    for layer in layers:
        _check_layer(model, layer)
    if not 1 <= top_n <= model.cfg.vocab_size:
        raise ValueError(f"top_n must be in [1, {model.cfg.vocab_size}], got {top_n}")
    wanted = set(layers)
    found: dict[int, LensLayer] = {}
    with _inspecting(model):
        x = _embed(model, idx)
        for i in range(max(wanted)):
            x = model.get_block(i)(x)
            if i + 1 in wanted:
                logits = model.out_head(model.final_norm(x))[0]  # (T, vocab)
                probs, ids = torch.topk(torch.softmax(logits, dim=-1), top_n, dim=-1)
                found[i + 1] = LensLayer(layer=i + 1, token_ids=ids, probs=probs)
    return [found[layer] for layer in layers]


def nearest_neighbors(model: GPTModel, token_id: int, *, k: int = 10) -> list[tuple[int, float]]:
    """Tokens whose input embeddings (``tok_emb``) are closest by cosine similarity.

    The query token itself is left out.

    Returns:
        Up to ``k`` ``(token_id, similarity)`` pairs, most similar first.

    Raises:
        ValueError: For an out-of-range ``token_id`` or ``k``.
    """
    vocab_size = model.cfg.vocab_size
    if not 0 <= token_id < vocab_size:
        raise ValueError(f"token_id must be in [0, {vocab_size}), got {token_id}")
    if not 1 <= k < vocab_size:
        raise ValueError(f"k must be in [1, {vocab_size - 1}], got {k}")
    with _inspecting(model):
        table = model.tok_emb.weight
        sims = F.cosine_similarity(table, table[token_id].unsqueeze(0), dim=-1)
        sims[token_id] = -torch.inf
        values, ids = torch.topk(sims, k)
        return [(int(i), float(v)) for i, v in zip(ids.tolist(), values.tolist(), strict=True)]
