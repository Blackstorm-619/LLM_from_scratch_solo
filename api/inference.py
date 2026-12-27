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
