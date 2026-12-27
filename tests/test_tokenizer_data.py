"""Tokenizers and the sliding-window dataset (chapter 2)."""

from __future__ import annotations

import pytest
import torch

from llm.data import GPTDatasetV1, create_dataloader_v1
from llm.tokenizer import (
    ENDOFTEXT,
    GPT2_EOS_ID,
    UNK,
    SimpleTokenizerV1,
    SimpleTokenizerV2,
    build_vocab,
    get_gpt2_tokenizer,
    text_to_token_ids,
    token_ids_to_text,
)

TEXT = "It's the last he painted, you know,\" Mrs. Gisburn said with pardonable pride."


class TestSimpleTokenizers:
    def test_v1_round_trip_matches_book_output(self) -> None:
        """Book section 2.3 prints ``It' s`` — word-level splitting loses the apostrophe join."""
        tok = SimpleTokenizerV1(build_vocab(TEXT))
        assert tok.decode(tok.encode(TEXT)) == TEXT.replace("It's", "It' s")

    def test_v1_unknown_word_names_the_tokens(self) -> None:
        tok = SimpleTokenizerV1(build_vocab(TEXT))
        with pytest.raises(KeyError, match="Hello"):
            tok.encode("Hello, do you like tea?")

    def test_v2_maps_unknown_words_to_unk(self) -> None:
        vocab = build_vocab(TEXT)
        tok = SimpleTokenizerV2(vocab)
        ids = tok.encode(f"Hello pride {ENDOFTEXT}")
        assert ids == [vocab[UNK], vocab["pride"], vocab[ENDOFTEXT]]

    def test_v2_requires_unk_token(self) -> None:
        with pytest.raises(ValueError, match="unk"):
            SimpleTokenizerV2({"a": 0})


class TestGPT2Helpers:
    def test_known_ids(self) -> None:
        tok = get_gpt2_tokenizer()
        assert tok.encode("Hello world") == [15496, 995]

    def test_text_tensor_round_trip_with_endoftext(self) -> None:
        tok = get_gpt2_tokenizer()
        text = f"Every effort moves you{ENDOFTEXT}"
        ids = text_to_token_ids(text, tok)
        assert ids.shape[0] == 1
        assert ids[0, -1] == GPT2_EOS_ID
        assert token_ids_to_text(ids, tok) == text

    def test_decode_rejects_batches(self) -> None:
        with pytest.raises(ValueError, match="single sequence"):
            token_ids_to_text(torch.zeros(2, 3, dtype=torch.long), get_gpt2_tokenizer())


class TestGPTDatasetV1:
    TEXT = "In the heart of the city stood the old library, a relic from a bygone era. " * 4

    def test_targets_are_inputs_shifted_by_one(self) -> None:
        ds = GPTDatasetV1(self.TEXT, get_gpt2_tokenizer(), max_length=4, stride=1)
        x0, y0 = ds[0]
        x1, _ = ds[1]
        assert torch.equal(x0[1:], y0[:-1])
        assert torch.equal(x1[:3], x0[1:])

    def test_number_of_windows(self) -> None:
        n_tokens = len(get_gpt2_tokenizer().encode(self.TEXT))
        ds = GPTDatasetV1(self.TEXT, get_gpt2_tokenizer(), max_length=8, stride=8)
        assert len(ds) == len(range(0, n_tokens - 8, 8))

    def test_too_short_text_raises(self) -> None:
        with pytest.raises(ValueError, match="need more than"):
            GPTDatasetV1("Hi", get_gpt2_tokenizer(), max_length=4, stride=1)

    def test_dataloader_batches(self) -> None:
        loader = create_dataloader_v1(self.TEXT, batch_size=2, max_length=4, stride=4)
        inputs, targets = next(iter(loader))
        assert inputs.shape == targets.shape == (2, 4)
