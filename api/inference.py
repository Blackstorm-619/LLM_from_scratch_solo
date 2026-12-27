"""Blocking inference helpers used by the routes (run them in worker threads)."""

from __future__ import annotations

import codecs
from collections.abc import Iterator
from dataclasses import dataclass

import tiktoken
import torch

from llm.classification import ClassificationResult, classify_text
from llm.generation import stream_generate
from llm.instruction import RESPONSE_HEADER, format_input
from llm.introspection import attention_map, logit_lens, nearest_neighbors
from llm.model import GPTModel
from llm.tokenizer import GPT2_EOS_ID, get_gpt2_tokenizer

TOP_N = 5


class PlainTextEncoder:
    """GPT-2 BPE that treats user text literally.

    tiktoken raises on special-token text such as ``<|endoftext|>`` by default,
    and ``llm.tokenizer.encode_text`` maps it to the real EOS id. Neither is right
    for untrusted input: a user must not be able to inject an EOS token. Here,
    special-token text is encoded as ordinary characters.
    """

    def __init__(self, encoding: tiktoken.Encoding | None = None) -> None:
        self._enc = encoding or get_gpt2_tokenizer()

    def encode(self, text: str, /) -> list[int]:
        return self._enc.encode(text, disallowed_special=())

    def decode(self, tokens: list[int], /) -> str:
        return self._enc.decode(tokens)

    def token_bytes(self, token_id: int) -> bytes:
        return self._enc.decode_single_token_bytes(token_id)


@dataclass(frozen=True)
class Candidate:
    id: int
    piece: str
    p: float


@dataclass(frozen=True)
class TokenEvent:
    """One streamed token.

    ``text`` is the decoded text this token adds. It can be empty when a
    multi-byte character is split across tokens.
    """

    id: int
    text: str
    p: float
    top: tuple[Candidate, ...]


def tokenize(encoder: PlainTextEncoder, text: str) -> list[tuple[int, str]]:
    return [(tid, encoder.decode([tid])) for tid in encoder.encode(text)]


def token_events(
    model: GPTModel,
    encoder: PlainTextEncoder,
    prompt_ids: list[int],
    *,
    max_new_tokens: int,
    temperature: float,
    top_k: int | None,
    seed: int | None,
    device: torch.device,
    use_kv_cache: bool = True,
) -> Iterator[TokenEvent]:
    """Stream tokens for ``prompt_ids``, stopping at end of text.

    Pieces are decoded incrementally as UTF-8, so characters split across tokens
    (emoji, accented letters) arrive whole rather than as replacement characters.
    """
    generator = None
    if seed is not None:
        generator = torch.Generator(device=device).manual_seed(seed)
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    steps = stream_generate(
        model,
        idx,
        max_new_tokens=max_new_tokens,
        context_size=model.cfg.context_length,
        temperature=temperature,
        top_k=top_k,
        eos_id=GPT2_EOS_ID,
        top_n=TOP_N,
        use_cache=use_kv_cache,
        generator=generator,
    )
    try:
        for step in steps:
            yield TokenEvent(
                id=step.token_id,
                text=decoder.decode(encoder.token_bytes(step.token_id)),
                p=step.prob,
                top=tuple(
                    Candidate(id=c.token_id, piece=encoder.decode([c.token_id]), p=c.prob)
                    for c in step.top
                ),
            )
    finally:
        steps.close()  # resets the KV cache even when the consumer stops early


@dataclass(frozen=True)
class LensResult:
    layers: tuple[int, ...]
    # positions[t][k] -> the top candidates after layers[k] for position t
    positions: tuple[tuple[tuple[Candidate, ...], ...], ...]


def attention(
    model: GPTModel,
    token_ids: list[int],
    *,
    layer: int,
    head: int | None,
    device: torch.device,
) -> list[list[float]]:
    """Attention weights as nested lists, rounded to keep the JSON small."""
    idx = torch.tensor([token_ids], dtype=torch.long, device=device)
    weights = attention_map(model, idx, layer=layer, head=head)
    rows: list[list[float]] = weights.double().cpu().tolist()
    # Round in Python: float32 values rounded by torch still print with ~16 digits.
    return [[round(w, 4) for w in row] for row in rows]


def lens(
    model: GPTModel,
    encoder: PlainTextEncoder,
    token_ids: list[int],
    *,
    layers: list[int],
    top_n: int,
    device: torch.device,
) -> LensResult:
    idx = torch.tensor([token_ids], dtype=torch.long, device=device)
    results = logit_lens(model, idx, layers=layers, top_n=top_n)
    per_layer = [(r.token_ids.cpu().tolist(), r.probs.float().cpu().tolist()) for r in results]
    positions = tuple(
        tuple(
            tuple(
                Candidate(id=i, piece=encoder.decode([i]), p=p)
                for i, p in zip(ids[t], probs[t], strict=True)
            )
            for ids, probs in per_layer
        )
        for t in range(len(token_ids))
    )
    return LensResult(layers=tuple(layers), positions=positions)


def neighbors(
    model: GPTModel, encoder: PlainTextEncoder, token_id: int, *, k: int
) -> list[Candidate]:
    """Nearest tokens in embedding space; ``Candidate.p`` holds the cosine similarity."""
    return [
        Candidate(id=i, piece=encoder.decode([i]), p=sim)
        for i, sim in nearest_neighbors(model, token_id, k=k)
    ]


def instruct_prompt(instruction: str, input_text: str) -> str:
    """Return the book's Alpaca prompt, ending with the response header the model was trained on."""
    return format_input({"instruction": instruction, "input": input_text}) + RESPONSE_HEADER


def classify(
    model: GPTModel,
    encoder: PlainTextEncoder,
    text: str,
    *,
    max_length: int | None,
    labels: tuple[str, ...],
    device: torch.device,
) -> ClassificationResult:
    return classify_text(text, model, encoder, device, max_length=max_length, labels=labels)
