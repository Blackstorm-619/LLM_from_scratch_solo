"""Config validation, model shapes and parameter counts (chapters 3-4)."""

from __future__ import annotations

import pytest
import torch

from llm.attention import MultiHeadAttention
from llm.config import GPT_CONFIG_124M, GPTConfig, gpt2_config
from llm.model import GPTModel, count_parameters


class TestGPTConfig:
    def test_defaults_match_book_gpt_config_124m(self) -> None:
        assert GPT_CONFIG_124M.to_dict() == {
            "vocab_size": 50257,
            "context_length": 1024,
            "emb_dim": 768,
            "n_heads": 12,
            "n_layers": 12,
            "drop_rate": 0.1,
            "qkv_bias": False,
        }

    def test_from_dict_round_trip(self) -> None:
        cfg = GPTConfig.from_dict(GPT_CONFIG_124M.to_dict())
        assert cfg == GPT_CONFIG_124M

    def test_from_dict_rejects_unknown_keys(self) -> None:
        with pytest.raises(ValueError, match="Unknown GPTConfig keys"):
            GPTConfig.from_dict({"emb_dim": 768, "n_head": 12})

    @pytest.mark.parametrize(
        "overrides",
        [
            {"emb_dim": 770},  # not divisible by 12 heads
            {"n_layers": 0},
            {"drop_rate": 1.0},
            {"context_length": -1},
            {"vocab_size": True},
        ],
    )
    def test_invalid_values_raise(self, overrides: dict[str, object]) -> None:
        with pytest.raises(ValueError):
            GPT_CONFIG_124M.with_overrides(**overrides)

    def test_gpt2_config_uses_qkv_bias_and_book_sizes(self) -> None:
        cfg = gpt2_config("355M")
        assert (cfg.emb_dim, cfg.n_layers, cfg.n_heads) == (1024, 24, 16)
        assert cfg.qkv_bias is True
        assert cfg.drop_rate == 0.0

    def test_gpt2_config_rejects_bad_size_and_context(self) -> None:
        with pytest.raises(ValueError):
            gpt2_config("7B")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            gpt2_config(context_length=2048)


class TestMultiHeadAttention:
    def test_output_shape(self) -> None:
        mha = MultiHeadAttention(d_in=8, d_out=12, context_length=6, dropout=0.0, num_heads=3)
        out = mha(torch.randn(2, 6, 8))
        assert out.shape == (2, 6, 12)

    def test_is_causal(self) -> None:
        """Changing a future token must not change earlier outputs."""
        torch.manual_seed(0)
        mha = MultiHeadAttention(d_in=8, d_out=8, context_length=5, dropout=0.0, num_heads=2)
        x = torch.randn(1, 5, 8)
        x_changed = x.clone()
        x_changed[0, -1] += 10.0
        assert torch.allclose(mha(x)[0, :-1], mha(x_changed)[0, :-1])

    def test_rejects_indivisible_heads(self) -> None:
        with pytest.raises(ValueError, match="divisible"):
            MultiHeadAttention(d_in=8, d_out=10, context_length=4, dropout=0.0, num_heads=3)

    def test_rejects_too_long_input(self) -> None:
        mha = MultiHeadAttention(d_in=4, d_out=4, context_length=3, dropout=0.0, num_heads=1)
        with pytest.raises(ValueError, match="context_length"):
            mha(torch.randn(1, 4, 4))

    def test_cached_forward_matches_full_forward(self) -> None:
        torch.manual_seed(0)
        mha = MultiHeadAttention(d_in=8, d_out=8, context_length=6, dropout=0.0, num_heads=2)
        x = torch.randn(1, 6, 8)
        full = mha(x)
        mha.reset_cache()
        prefix = mha(x[:, :4], use_cache=True)
        step5 = mha(x[:, 4:5], use_cache=True)
        step6 = mha(x[:, 5:6], use_cache=True)
        cached = torch.cat([prefix, step5, step6], dim=1)
        assert torch.allclose(full, cached, atol=1e-6)

    def test_cache_overflow_raises(self) -> None:
        mha = MultiHeadAttention(d_in=4, d_out=4, context_length=2, dropout=0.0, num_heads=1)
        mha(torch.randn(1, 2, 4), use_cache=True)
        with pytest.raises(RuntimeError, match="KV cache full"):
            mha(torch.randn(1, 1, 4), use_cache=True)


class TestGPTModel:
    def test_logits_shape(self, tiny_model: GPTModel) -> None:
        idx = torch.randint(0, 50257, (2, 7))
        assert tiny_model(idx).shape == (2, 7, 50257)

    def test_parameter_counts_match_book(self) -> None:
        """Book section 4.6: 163,009,536 total; 124,412,160 without the output head."""
        with torch.device("meta"):
            model = GPTModel(GPT_CONFIG_124M)
        assert count_parameters(model) == 163_009_536
        assert count_parameters(model, exclude_output_head=True) == 124_412_160

    def test_state_dict_keys_match_book_layout(self, tiny_model: GPTModel) -> None:
        keys = set(tiny_model.state_dict())
        for expected in (
            "tok_emb.weight",
            "pos_emb.weight",
            "trf_blocks.0.att.W_query.weight",
            "trf_blocks.0.att.mask",
            "trf_blocks.0.ff.layers.0.weight",
            "trf_blocks.1.norm2.scale",
            "final_norm.shift",
            "out_head.weight",
        ):
            assert expected in keys

    def test_rejects_sequence_longer_than_context(self, tiny_model: GPTModel) -> None:
        with pytest.raises(ValueError, match="context_length"):
            tiny_model(torch.zeros(1, 17, dtype=torch.long))

    def test_cached_forward_matches_full_forward(self, tiny_model: GPTModel) -> None:
        idx = torch.randint(0, 50257, (1, 10))
        full = tiny_model(idx)
        tiny_model.reset_kv_cache()
        first = tiny_model(idx[:, :6], use_cache=True)
        rest = [tiny_model(idx[:, i : i + 1], use_cache=True) for i in range(6, 10)]
        assert torch.allclose(full, torch.cat([first, *rest], dim=1), atol=1e-5)
        assert tiny_model.current_pos == 10
        tiny_model.reset_kv_cache()
        assert tiny_model.current_pos == 0
