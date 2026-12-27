"""Decoding: validation, determinism, KV-cache equivalence, top-k, streaming (chapter 5.3)."""

from __future__ import annotations

import pytest
import torch

from llm.generation import generate, generate_text_simple, stream_generate
from llm.model import GPTModel


def _prompt(n: int = 4, vocab: int = 50257) -> torch.Tensor:
    return torch.randint(0, vocab, (1, n), generator=torch.Generator().manual_seed(1))


class TestValidation:
    @pytest.mark.parametrize(
        ("kwargs", "exc"),
        [
            ({"max_new_tokens": -1}, ValueError),
            ({"max_new_tokens": 2.5}, TypeError),
            ({"max_new_tokens": True}, TypeError),
            ({"temperature": -0.1}, ValueError),
            ({"temperature": float("nan")}, ValueError),
            ({"top_k": 0}, ValueError),
            ({"top_k": 50258}, ValueError),
            ({"context_size": 0}, ValueError),
            ({"context_size": 17}, ValueError),
            ({"eos_id": 50257}, ValueError),
        ],
    )
    def test_rejects_bad_arguments(
        self, tiny_model: GPTModel, kwargs: dict[str, object], exc: type[Exception]
    ) -> None:
        args: dict[str, object] = {"max_new_tokens": 3, **kwargs}
        with pytest.raises(exc):
            generate(tiny_model, _prompt(), **args)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "idx",
        [
            torch.tensor([1, 2, 3]),  # 1-D
            torch.zeros(1, 0, dtype=torch.long),  # empty
            torch.tensor([[1.0, 2.0]]),  # float
            torch.tensor([[50257]]),  # out of vocabulary
            torch.tensor([[-1]]),
        ],
    )
    def test_rejects_bad_prompts(self, tiny_model: GPTModel, idx: torch.Tensor) -> None:
        with pytest.raises(ValueError):
            generate(tiny_model, idx, 2)

    def test_eos_requires_single_prompt(self, tiny_model: GPTModel) -> None:
        with pytest.raises(ValueError, match="batch size of 1"):
            generate(tiny_model, torch.zeros(2, 3, dtype=torch.long), 2, eos_id=0)


class TestGreedy:
    def test_appends_requested_tokens(self, tiny_model: GPTModel) -> None:
        out = generate(tiny_model, _prompt(4), 5)
        assert out.shape == (1, 9)
        assert torch.equal(out[:, :4], _prompt(4))

    def test_zero_new_tokens_returns_prompt(self, tiny_model: GPTModel) -> None:
        assert torch.equal(generate(tiny_model, _prompt(4), 0), _prompt(4))

    def test_matches_book_generate_text_simple(self, tiny_model: GPTModel) -> None:
        """Reference: the book's chapter 4 loop, re-implemented verbatim here."""
        idx = _prompt(4)
        expected = idx
        for _ in range(6):
            with torch.no_grad():
                logits = tiny_model(expected[:, -16:])[:, -1, :]
            expected = torch.cat([expected, logits.argmax(-1, keepdim=True)], dim=1)
        assert torch.equal(generate_text_simple(tiny_model, idx, 6, 16), expected)

    @pytest.mark.parametrize(
        ("prompt_len", "new_tokens"),
        [(4, 6), (4, 20), (16, 5), (20, 5)],  # within, past, at and beyond context (16)
    )
    def test_kv_cache_gives_identical_output(
        self, tiny_model: GPTModel, prompt_len: int, new_tokens: int
    ) -> None:
        idx = _prompt(prompt_len)
        cached = generate(tiny_model, idx, new_tokens, use_cache=True)
        uncached = generate(tiny_model, idx, new_tokens, use_cache=False)
        assert torch.equal(cached, uncached)

    def test_restores_training_mode_and_clears_cache(self, tiny_model: GPTModel) -> None:
        tiny_model.train()
        generate(tiny_model, _prompt(), 3)
        assert tiny_model.training
        assert tiny_model.current_pos == 0

    def test_stops_at_eos_without_appending_it(self, tiny_model: GPTModel) -> None:
        idx = _prompt(4)
        first = int(generate(tiny_model, idx, 1)[0, -1])
        out = generate(tiny_model, idx, 10, eos_id=first)
        assert torch.equal(out, idx)


class TestSampling:
    def test_seeded_generator_is_reproducible(self, tiny_model: GPTModel) -> None:
        a = generate(
            tiny_model, _prompt(), 8, temperature=1.0, generator=torch.Generator().manual_seed(7)
        )
        b = generate(
            tiny_model, _prompt(), 8, temperature=1.0, generator=torch.Generator().manual_seed(7)
        )
        assert torch.equal(a, b)

    def test_top_k_one_equals_greedy(self, tiny_model: GPTModel) -> None:
        sampled = generate(tiny_model, _prompt(), 6, temperature=2.0, top_k=1)
        assert torch.equal(sampled, generate(tiny_model, _prompt(), 6))

    def test_top_k_is_applied_per_row_in_a_batch(self, small_vocab_model: GPTModel) -> None:
        """Regression test for the book's ``top_logits[:, -1]`` broadcast (batch > 1)."""
        idx = torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
        with torch.no_grad():
            logits = small_vocab_model(idx)[:, -1, :]
        allowed = torch.topk(logits, 3, dim=-1).indices
        gen = torch.Generator().manual_seed(0)
        for _ in range(30):
            out = generate(
                small_vocab_model, idx, 1, temperature=5.0, top_k=3, generator=gen, use_cache=False
            )
            for row in range(3):
                assert out[row, -1] in allowed[row]


class TestStreaming:
    def test_stream_matches_generate(self, tiny_model: GPTModel) -> None:
        idx = _prompt()
        streamed = [t.token_id for t in stream_generate(tiny_model, idx, 7)]
        assert streamed == generate(tiny_model, idx, 7)[0, 4:].tolist()

    def test_reports_sorted_top_n_probabilities(self, tiny_model: GPTModel) -> None:
        for step in stream_generate(tiny_model, _prompt(), 3, top_n=5):
            probs = [t.prob for t in step.top]
            assert len(step.top) == 5
            assert probs == sorted(probs, reverse=True)
            assert 0.0 < sum(probs) <= 1.0 + 1e-6
            assert step.top[0].token_id == step.token_id  # greedy picks the top token
            assert step.prob == pytest.approx(probs[0])

    def test_early_stop_clears_cache(self, tiny_model: GPTModel) -> None:
        stream = stream_generate(tiny_model, _prompt(), 10)
        next(stream)
        stream.close()
        assert tiny_model.current_pos == 0

    def test_rejects_batches(self, tiny_model: GPTModel) -> None:
        with pytest.raises(ValueError, match="batch size of 1"):
            list(stream_generate(tiny_model, torch.zeros(2, 3, dtype=torch.long), 2))
