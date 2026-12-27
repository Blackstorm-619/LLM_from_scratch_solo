"""Text generation: greedy, temperature and top-k sampling (book sections 4.7 and 5.3).

One decoding loop backs every public function:

* :func:`generate` — the book's ``generate`` (same positional signature), validated,
  batched, optionally seeded, and KV-cached by default.
* :func:`generate_text_simple` — the book's chapter 4 greedy loop.
* :func:`stream_generate` — yields one token at a time together with the most likely
  alternatives, for the streaming API.

KV cache: the prompt is processed once, then each step feeds only the newest token.
Because GPT-2 uses absolute position embeddings, the cache cannot slide; once it is
full, decoding falls back to the uncached sliding window. Outputs are therefore
identical with and without the cache.
"""

from __future__ import annotations

import math
from collections.abc import Generator, Iterator
from dataclasses import dataclass

import torch

from llm.model import GPTModel


@dataclass(frozen=True, slots=True)
class TokenProb:
    """A candidate token and its probability."""

    token_id: int
    prob: float


@dataclass(frozen=True, slots=True)
class GeneratedToken:
    """One streamed decoding step.

    Attributes:
        token_id: The token that was selected.
        prob: Probability of the selected token under the sampling distribution
            (after temperature scaling and top-k filtering).
        top: The ``top_n`` most likely tokens under that same distribution,
            most likely first.
    """

    token_id: int
    prob: float
    top: tuple[TokenProb, ...]


def _validate(
    model: GPTModel,
    idx: torch.Tensor,
    max_new_tokens: int,
    context_size: int | None,
    temperature: float,
    top_k: int | None,
    eos_id: int | None,
) -> int:
    """Validate decoding arguments and return the effective context size."""
    vocab_size = model.cfg.vocab_size
    if idx.dim() != 2 or idx.shape[0] < 1 or idx.shape[1] < 1:
        raise ValueError(f"idx must have shape (batch, num_tokens>=1), got {tuple(idx.shape)}")
    if idx.dtype != torch.long:
        raise ValueError(f"idx must be a LongTensor of token ids, got {idx.dtype}")
    if int(idx.min()) < 0 or int(idx.max()) >= vocab_size:
        raise ValueError(f"token ids must be in [0, {vocab_size})")
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int):
        raise TypeError(f"max_new_tokens must be an int, got {max_new_tokens!r}")
    if max_new_tokens < 0:
        raise ValueError(f"max_new_tokens must be >= 0, got {max_new_tokens}")
    if context_size is None:
        context_size = model.cfg.context_length
    if not 1 <= context_size <= model.cfg.context_length:
        raise ValueError(
            f"context_size must be in [1, {model.cfg.context_length}], got {context_size}"
        )
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError(f"temperature must be a finite number >= 0, got {temperature}")
    if top_k is not None and not 1 <= top_k <= vocab_size:
        raise ValueError(f"top_k must be in [1, {vocab_size}] or None, got {top_k}")
    if eos_id is not None:
        if not 0 <= eos_id < vocab_size:
            raise ValueError(f"eos_id must be in [0, {vocab_size}), got {eos_id}")
        if idx.shape[0] != 1:
            # Sequences in a batch would stop at different steps; the book only
            # uses eos_id with a single prompt, so that is all that is supported.
            raise ValueError("eos_id is only supported for a batch size of 1")
    return context_size


def _sample_next(
    logits: torch.Tensor,
    temperature: float,
    top_k: int | None,
    generator: torch.Generator | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pick the next token from last-position logits of shape ``(batch, vocab)``.

    Returns:
        ``(idx_next, probs)`` with shapes ``(batch, 1)`` and ``(batch, vocab)``.
    """
    if top_k is not None:
        top_logits, _ = torch.topk(logits, top_k, dim=-1)
        # (batch, 1) threshold. The book uses ``top_logits[:, -1]`` (shape (batch,)),
        # which broadcasts across the vocabulary axis and is only correct for batch 1.
        min_val = top_logits[:, -1:]
        logits = logits.masked_fill(logits < min_val, float("-inf"))
    if temperature > 0.0:
        probs = torch.softmax(logits / temperature, dim=-1)
        idx_next = torch.multinomial(probs, num_samples=1, generator=generator)
    else:
        probs = torch.softmax(logits, dim=-1)
        idx_next = torch.argmax(logits, dim=-1, keepdim=True)
    return idx_next, probs


def _decode_steps(
    model: GPTModel,
    idx: torch.Tensor,
    max_new_tokens: int,
    context_size: int,
    temperature: float,
    top_k: int | None,
    use_cache: bool,
    generator: torch.Generator | None,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Yield ``(idx_next, probs)`` for each new token.

    The model is put in eval mode for the duration and restored afterwards; the KV
    cache is always cleared on exit, including when the caller stops early.
    """
    was_training = model.training
    model.eval()
    cached = use_cache
    try:
        seq = idx
        with torch.no_grad():
            if cached:
                model.reset_kv_cache()
                logits = model(seq[:, -context_size:], use_cache=True)[:, -1, :]
                n_cached = min(seq.shape[1], context_size)
            else:
                logits = model(seq[:, -context_size:])[:, -1, :]

        for step in range(max_new_tokens):
            idx_next, probs = _sample_next(logits, temperature, top_k, generator)
            yield idx_next, probs
            if step == max_new_tokens - 1:
                break  # no forward pass needed for a token that will never be sampled
            seq = torch.cat((seq, idx_next), dim=1)
            with torch.no_grad():
                if cached and n_cached < context_size:
                    logits = model(idx_next, use_cache=True)[:, -1, :]
                    n_cached += 1
                else:
                    if cached:  # cache is full: continue with the sliding window
                        model.reset_kv_cache()
                        cached = False
                    logits = model(seq[:, -context_size:])[:, -1, :]
    finally:
        if use_cache:
            model.reset_kv_cache()
        model.train(was_training)


def generate(
    model: GPTModel,
    idx: torch.Tensor,
    max_new_tokens: int,
    context_size: int | None = None,
    temperature: float = 0.0,
    top_k: int | None = None,
    eos_id: int | None = None,
    *,
    use_cache: bool = True,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Generate tokens autoregressively (book listing 5.4).

    Args:
        model: The language model.
        idx: Prompt token ids, shape ``(batch, num_tokens)``.
        max_new_tokens: Number of tokens to append.
        context_size: Tokens of history fed to the model; defaults to the model's
            context length.
        temperature: ``0`` for greedy decoding; ``> 0`` samples from the softmax of
            ``logits / temperature``.
        top_k: If set, sample only among the ``top_k`` most likely tokens.
        eos_id: Stop (without appending it) when this token is produced. Batch size 1.
        use_cache: Use the KV cache (faster; identical output).
        generator: Random generator for reproducible sampling. Must live on the same
            device as the model.

    Returns:
        ``idx`` with the generated tokens appended.

    Raises:
        ValueError, TypeError: For invalid arguments.
    """
    context_size = _validate(model, idx, max_new_tokens, context_size, temperature, top_k, eos_id)
    new_tokens: list[torch.Tensor] = []
    for idx_next, _ in _decode_steps(
        model, idx, max_new_tokens, context_size, temperature, top_k, use_cache, generator
    ):
        if eos_id is not None and int(idx_next.item()) == eos_id:
            break
        new_tokens.append(idx_next)
    return torch.cat([idx, *new_tokens], dim=1)


def generate_text_simple(
    model: GPTModel, idx: torch.Tensor, max_new_tokens: int, context_size: int
) -> torch.Tensor:
    """Greedy decoding without a KV cache (book listing 4.8)."""
    return generate(model, idx, max_new_tokens, context_size, use_cache=False)


def stream_generate(
    model: GPTModel,
    idx: torch.Tensor,
    max_new_tokens: int,
    context_size: int | None = None,
    temperature: float = 0.0,
    top_k: int | None = None,
    eos_id: int | None = None,
    *,
    top_n: int = 5,
    use_cache: bool = True,
    generator: torch.Generator | None = None,
) -> Generator[GeneratedToken, None, None]:
    """Like :func:`generate`, but yield each token as it is produced.

    ``idx`` must hold a single prompt (batch size 1). Generation stops early, without
    yielding it, when ``eos_id`` is produced. Each item also reports the ``top_n``
    most likely tokens, which the demo UI shows as "what else the model considered".

    Raises:
        ValueError, TypeError: For invalid arguments.
    """
    if idx.dim() == 2 and idx.shape[0] != 1:
        raise ValueError("stream_generate supports a batch size of 1")
    context_size = _validate(model, idx, max_new_tokens, context_size, temperature, top_k, eos_id)
    if not 0 <= top_n <= model.cfg.vocab_size:
        raise ValueError(f"top_n must be in [0, {model.cfg.vocab_size}], got {top_n}")

    for idx_next, probs in _decode_steps(
        model, idx, max_new_tokens, context_size, temperature, top_k, use_cache, generator
    ):
        token_id = int(idx_next.item())
        if eos_id is not None and token_id == eos_id:
            return
        row = probs[0]
        top_probs, top_ids = torch.topk(row, top_n)
        yield GeneratedToken(
            token_id=token_id,
            prob=float(row[token_id]),
            top=tuple(
                TokenProb(int(i), float(p))
                for i, p in zip(top_ids.tolist(), top_probs.tolist(), strict=True)
            ),
        )
