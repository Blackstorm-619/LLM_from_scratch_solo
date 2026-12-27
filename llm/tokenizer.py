"""Tokenization (book chapter 2).

Contains the book's educational word-level tokenizers (``SimpleTokenizerV1`` /
``SimpleTokenizerV2``) and helpers around the GPT-2 byte-pair-encoding tokenizer from
``tiktoken`` that the rest of the project uses.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from functools import lru_cache
from typing import Protocol

import tiktoken
import torch

ENDOFTEXT = "<|endoftext|>"
UNK = "<|unk|>"
#: Id of ``<|endoftext|>`` in GPT-2's vocabulary; the book also uses it as padding.
GPT2_EOS_ID = 50256

# Book listing 2.3/2.4: split on punctuation, double dashes and whitespace.
_SPLIT_RE = re.compile(r'([,.:;?_!"()\']|--|\s)')
# Remove the space that ``" ".join`` inserts before punctuation when decoding.
_DECODE_RE = re.compile(r'\s+([,.:;?!"()\'])')


class TokenEncoder(Protocol):
    """Anything with ``encode``/``decode`` (``tiktoken.Encoding`` or a simple tokenizer)."""

    def encode(self, text: str, /) -> list[int]: ...

    def decode(self, tokens: list[int], /) -> str: ...


def split_text(text: str) -> list[str]:
    """Split text into word and punctuation tokens, dropping whitespace."""
    return [item.strip() for item in _SPLIT_RE.split(text) if item.strip()]


def build_vocab(text: str, *, special_tokens: Sequence[str] = (ENDOFTEXT, UNK)) -> dict[str, int]:
    """Build a word-level vocabulary from ``text`` (book section 2.3/2.4).

    Tokens are sorted alphabetically, then ``special_tokens`` are appended.
    """
    tokens = sorted(set(split_text(text)))
    tokens.extend(t for t in special_tokens if t not in tokens)
    return {token: idx for idx, token in enumerate(tokens)}


class SimpleTokenizerV1:
    """Word-level tokenizer with a fixed vocabulary (book listing 2.3).

    Unknown words raise ``KeyError`` — the limitation that motivates
    :class:`SimpleTokenizerV2` and, ultimately, byte-pair encoding.
    """

    def __init__(self, vocab: Mapping[str, int]) -> None:
        self.str_to_int: dict[str, int] = dict(vocab)
        self.int_to_str: dict[int, str] = {i: s for s, i in self.str_to_int.items()}

    def encode(self, text: str, /) -> list[int]:
        """Convert text to token ids.

        Raises:
            KeyError: If ``text`` contains words that are not in the vocabulary.
        """
        tokens = split_text(text)
        unknown = sorted({t for t in tokens if t not in self.str_to_int})
        if unknown:
            raise KeyError(f"Tokens not in vocabulary: {unknown}")
        return [self.str_to_int[t] for t in tokens]

    def decode(self, tokens: list[int], /) -> str:
        """Convert token ids back to text.

        Raises:
            KeyError: If an id is not in the vocabulary.
        """
        text = " ".join(self.int_to_str[i] for i in tokens)
        return _DECODE_RE.sub(r"\1", text)


class SimpleTokenizerV2(SimpleTokenizerV1):
    """Word-level tokenizer that maps unknown words to ``<|unk|>`` (book listing 2.4)."""

    def __init__(self, vocab: Mapping[str, int]) -> None:
        if UNK not in vocab:
            raise ValueError(f"SimpleTokenizerV2 requires {UNK!r} in the vocabulary")
        super().__init__(vocab)

    def encode(self, text: str, /) -> list[int]:
        """Convert text to token ids, replacing unknown words with ``<|unk|>``."""
        unk_id = self.str_to_int[UNK]
        return [self.str_to_int.get(t, unk_id) for t in split_text(text)]


@lru_cache(maxsize=1)
def get_gpt2_tokenizer() -> tiktoken.Encoding:
    """Return the (cached) GPT-2 BPE tokenizer used throughout the book from chapter 2.4."""
    return tiktoken.get_encoding("gpt2")


def encode_text(tokenizer: TokenEncoder, text: str) -> list[int]:
    """Encode ``text``, allowing the ``<|endoftext|>`` special token for tiktoken encoders."""
    if isinstance(tokenizer, tiktoken.Encoding):
        return tokenizer.encode(text, allowed_special={ENDOFTEXT})
    return tokenizer.encode(text)


def text_to_token_ids(text: str, tokenizer: TokenEncoder) -> torch.Tensor:
    """Encode text into a ``(1, num_tokens)`` tensor of token ids (book section 5.1)."""
    return torch.tensor(encode_text(tokenizer, text), dtype=torch.long).unsqueeze(0)


def token_ids_to_text(token_ids: torch.Tensor, tokenizer: TokenEncoder) -> str:
    """Decode a ``(num_tokens,)`` or ``(1, num_tokens)`` tensor back to text (book 5.1).

    Raises:
        ValueError: If the tensor holds more than one sequence.
    """
    flat = token_ids.squeeze(0) if token_ids.dim() == 2 else token_ids
    if flat.dim() != 1:
        raise ValueError(
            f"Expected a single sequence of token ids, got shape {tuple(token_ids.shape)}"
        )
    return tokenizer.decode([int(t) for t in flat.tolist()])
