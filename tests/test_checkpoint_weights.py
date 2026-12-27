"""Hugging Face weight conversion, checkpoints, spam data prep, and real GPT-2 (slow)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from llm.checkpoint import CheckpointError, load_checkpoint, save_checkpoint
from llm.classification import SPAM_LABELS, prepare_classifier
from llm.config import GPTConfig
from llm.generation import generate
from llm.model import GPTModel
from llm.tokenizer import get_gpt2_tokenizer, text_to_token_ids, token_ids_to_text
from llm.weights import hf_to_gpt2_params, load_weights_into_gpt

GPT2_124M = Path("checkpoints/gpt2/124M/model.safetensors")


def _fake_hf_state(cfg: GPTConfig, prefix: str = "") -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    d = cfg.emb_dim

    def r(*shape: int) -> np.ndarray:
        return rng.standard_normal(shape).astype(np.float32)

    state = {
        "wte.weight": r(cfg.vocab_size, d),
        "wpe.weight": r(1024, d),
        "ln_f.weight": r(d),
        "ln_f.bias": r(d),
    }
    for b in range(cfg.n_layers):
        state |= {
            f"h.{b}.attn.bias": np.ones((1, 1, 4, 4), dtype=np.float32),  # mask buffer
            f"h.{b}.attn.c_attn.weight": r(d, 3 * d),
            f"h.{b}.attn.c_attn.bias": r(3 * d),
            f"h.{b}.attn.c_proj.weight": r(d, d),
            f"h.{b}.attn.c_proj.bias": r(d),
            f"h.{b}.mlp.c_fc.weight": r(d, 4 * d),
            f"h.{b}.mlp.c_fc.bias": r(4 * d),
            f"h.{b}.mlp.c_proj.weight": r(4 * d, d),
            f"h.{b}.mlp.c_proj.bias": r(d),
            f"h.{b}.ln_1.weight": r(d),
            f"h.{b}.ln_1.bias": r(d),
            f"h.{b}.ln_2.weight": r(d),
            f"h.{b}.ln_2.bias": r(d),
        }
    return {prefix + k: v for k, v in state.items()}


class TestHFConversion:
    @pytest.mark.parametrize("prefix", ["", "transformer."])
    def test_converts_and_loads(self, tiny_cfg: GPTConfig, prefix: str) -> None:
        state = _fake_hf_state(tiny_cfg, prefix)
        params = hf_to_gpt2_params(state)
        assert len(params["blocks"]) == tiny_cfg.n_layers
        model = GPTModel(tiny_cfg)
        load_weights_into_gpt(model, params)
        np.testing.assert_allclose(model.final_norm.scale.detach(), state[prefix + "ln_f.weight"])
        fc_out = model.get_block(1).ff.layers[2]
        assert isinstance(fc_out, torch.nn.Linear)
        np.testing.assert_allclose(fc_out.bias.detach(), state[prefix + "h.1.mlp.c_proj.bias"])

    def test_rejects_unknown_keys(self, tiny_cfg: GPTConfig) -> None:
        state = _fake_hf_state(tiny_cfg) | {"h.0.adapter.weight": np.zeros(1, dtype=np.float32)}
        with pytest.raises(ValueError, match="Unrecognised"):
            hf_to_gpt2_params(state)

    def test_rejects_incomplete_state(self, tiny_cfg: GPTConfig) -> None:
        state = _fake_hf_state(tiny_cfg)
        del state["wte.weight"]
        with pytest.raises(ValueError, match="wte"):
            hf_to_gpt2_params(state)


class TestCheckpoint:
    def test_classifier_round_trip(self, tiny_model: GPTModel, tmp_path: Path) -> None:
        model = prepare_classifier(tiny_model)
        path = save_checkpoint(
            tmp_path / "cls.pt",
            model,
            kind="classifier",
            max_length=12,
            labels=SPAM_LABELS,
            metadata={"metrics": {"test_accuracy": 0.9}},
        )
        ckpt = load_checkpoint(path)
        assert ckpt.kind == "classifier"
        assert ckpt.max_length == 12
        assert ckpt.labels == SPAM_LABELS
        assert ckpt.metadata["metrics"]["test_accuracy"] == 0.9
        assert ckpt.model.out_head.out_features == 2
        assert not ckpt.model.training
        idx = torch.randint(0, 50257, (1, 5))
        assert torch.allclose(model(idx), ckpt.model(idx))

    def test_mask_buffers_are_not_stored(self, tiny_model: GPTModel, tmp_path: Path) -> None:
        path = save_checkpoint(tmp_path / "lm.pt", tiny_model, kind="instruct")
        payload = torch.load(path, weights_only=True)
        assert not any(k.endswith(".att.mask") for k in payload["state_dict"])
        assert {"state_dict", "config", "max_length"} <= set(payload)
        # ...and the reloaded model rebuilds them correctly.
        ckpt = load_checkpoint(path)
        assert torch.equal(ckpt.model.get_block(0).att.mask, tiny_model.get_block(0).att.mask)

    def test_classifier_requires_metadata(self, tiny_model: GPTModel, tmp_path: Path) -> None:
        model = prepare_classifier(tiny_model)
        with pytest.raises(CheckpointError, match="max_length"):
            save_checkpoint(tmp_path / "c.pt", model, kind="classifier")
        with pytest.raises(CheckpointError, match="labels"):
            save_checkpoint(
                tmp_path / "c.pt", model, kind="classifier", max_length=4, labels=["a", "b", "c"]
            )

    def test_bare_state_dict_gives_helpful_error(
        self, tiny_model: GPTModel, tmp_path: Path
    ) -> None:
        path = tmp_path / "review_classifier.pth"
        torch.save(tiny_model.state_dict(), path)  # what the book's notebook saves
        with pytest.raises(CheckpointError, match="bare state_dict"):
            load_checkpoint(path)

    def test_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_checkpoint(tmp_path / "nope.pt")

    def test_mismatched_config_is_rejected(self, tiny_model: GPTModel, tmp_path: Path) -> None:
        path = save_checkpoint(tmp_path / "lm.pt", tiny_model, kind="base")
        payload = torch.load(path, weights_only=True)
        payload["config"]["n_layers"] = 3
        torch.save(payload, path)
        with pytest.raises(CheckpointError, match="missing"):
            load_checkpoint(path)


def test_spam_splits_match_book() -> None:
    """Book section 6.3: 747 spam -> 1,494 balanced -> 1,045 / 149 / 300."""
    from llm.spam_data import prepare_spam_splits

    train, val, test = prepare_spam_splits()
    assert (len(train), len(val), len(test)) == (1045, 149, 300)
    assert set(train["Label"]) == {0, 1}


@pytest.mark.slow
@pytest.mark.skipif(not GPT2_124M.exists(), reason="run scripts/download_weights.py first")
def test_pretrained_gpt2_reproduces_book_sample() -> None:
    """Book section 5.5 output for seed 123, top_k=50, temperature=1.5."""
    from llm.weights import load_gpt2

    model = load_gpt2("124M", weights_path=GPT2_124M)
    tokenizer = get_gpt2_tokenizer()
    torch.manual_seed(123)
    out = generate(
        model,
        text_to_token_ids("Every effort moves you", tokenizer),
        25,
        temperature=1.5,
        top_k=50,
        use_cache=False,
    )
    assert token_ids_to_text(out, tokenizer) == (
        "Every effort moves you toward finding an ideal new way to practice something!\n\n"
        "What makes us want to be on top of that?\n\n"  # 25th token: trailing newlines
    )
