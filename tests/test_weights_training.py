"""Weight loading (chapter 5.5), the LM training loop (5.2) and the classifier (6)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from llm.classification import (
    SpamDataset,
    calc_accuracy_loader,
    classify_text,
    prepare_classifier,
    train_classifier_simple,
)
from llm.config import GPTConfig
from llm.data import GPTDatasetV1
from llm.model import GPTModel, TransformerBlock
from llm.tokenizer import GPT2_EOS_ID, get_gpt2_tokenizer
from llm.training import calc_loss_loader, train_model_simple
from llm.weights import assign, load_weights_into_gpt


def _fake_gpt2_params(cfg: GPTConfig, rng: np.random.Generator) -> dict[str, Any]:
    """Random arrays in the layout (and orientation) of OpenAI's checkpoints."""
    d, v, c = cfg.emb_dim, cfg.vocab_size, 1024

    def r(*shape: int) -> np.ndarray:
        return rng.standard_normal(shape).astype(np.float32)

    return {
        "wte": r(v, d),
        "wpe": r(c, d),
        "g": r(d),
        "b": r(d),
        "blocks": [
            {
                "attn": {
                    "c_attn": {"w": r(d, 3 * d), "b": r(3 * d)},
                    "c_proj": {"w": r(d, d), "b": r(d)},
                },
                "mlp": {
                    "c_fc": {"w": r(d, 4 * d), "b": r(4 * d)},
                    "c_proj": {"w": r(4 * d, d), "b": r(d)},
                },
                "ln_1": {"g": r(d), "b": r(d)},
                "ln_2": {"g": r(d), "b": r(d)},
            }
            for _ in range(cfg.n_layers)
        ],
    }


class TestWeights:
    def test_assign_rejects_shape_mismatch(self) -> None:
        """The old helper silently reshaped (e.g. a transposed matrix); this must fail."""
        with pytest.raises(ValueError, match="Shape mismatch"):
            assign(torch.zeros(2, 3), np.zeros((3, 2), dtype=np.float32))

    def test_assign_copies_and_casts(self) -> None:
        src = np.ones((2, 3), dtype=np.float64)
        param = assign(torch.zeros(2, 3), src)
        src[0, 0] = 5.0
        assert param.dtype == torch.float32
        assert param[0, 0] == 1.0  # not sharing memory with the numpy array

    def test_load_weights_maps_every_tensor(self, tiny_cfg: GPTConfig) -> None:
        params = _fake_gpt2_params(tiny_cfg, np.random.default_rng(0))
        model = GPTModel(tiny_cfg)
        load_weights_into_gpt(model, params)

        d = tiny_cfg.emb_dim
        block = model.trf_blocks[1]
        assert isinstance(block, TransformerBlock)
        att = block.att
        np.testing.assert_allclose(model.tok_emb.weight.detach(), params["wte"])
        np.testing.assert_allclose(model.out_head.weight.detach(), params["wte"])
        np.testing.assert_allclose(
            model.pos_emb.weight.detach(), params["wpe"][: tiny_cfg.context_length]
        )
        c_attn = params["blocks"][1]["attn"]["c_attn"]
        np.testing.assert_allclose(att.W_key.weight.detach(), c_attn["w"][:, d : 2 * d].T)
        np.testing.assert_allclose(att.W_value.bias.detach(), c_attn["b"][2 * d :])
        np.testing.assert_allclose(model.final_norm.shift.detach(), params["b"])
        # The loaded model still runs end to end.
        assert model(torch.zeros(1, 3, dtype=torch.long)).isfinite().all()

    def test_load_weights_requires_qkv_bias(self, tiny_cfg: GPTConfig) -> None:
        params = _fake_gpt2_params(tiny_cfg, np.random.default_rng(0))
        with pytest.raises(ValueError, match="qkv_bias"):
            load_weights_into_gpt(GPTModel(tiny_cfg.with_overrides(qkv_bias=False)), params)

    def test_load_weights_checks_layer_count(self, tiny_cfg: GPTConfig) -> None:
        params = _fake_gpt2_params(tiny_cfg, np.random.default_rng(0))
        with pytest.raises(ValueError, match="layers"):
            load_weights_into_gpt(GPTModel(tiny_cfg.with_overrides(n_layers=3)), params)


class TestTrainModelSimple:
    TEXT = "Every effort moves you forward, one small step at a time. " * 20

    def test_loss_decreases_on_tiny_corpus(self, tiny_model: GPTModel) -> None:
        tok = get_gpt2_tokenizer()
        loader = DataLoader(GPTDatasetV1(self.TEXT, tok, 8, 8), batch_size=4, shuffle=False)
        before = calc_loss_loader(loader, tiny_model, "cpu")
        optimizer = torch.optim.AdamW(tiny_model.parameters(), lr=1e-2)
        history = train_model_simple(
            tiny_model,
            loader,
            loader,
            optimizer,
            "cpu",
            num_epochs=3,
            eval_freq=2,
            eval_iter=2,
            start_context="Every effort",
            tokenizer=tok,
        )
        assert calc_loss_loader(loader, tiny_model, "cpu") < before
        assert len(history.train_losses) == len(history.val_losses) == len(history.steps)
        assert history.tokens_seen == sorted(history.tokens_seen)

    def test_max_steps_stops_early(self, tiny_model: GPTModel) -> None:
        loader = DataLoader(
            GPTDatasetV1(self.TEXT, get_gpt2_tokenizer(), 8, 8), batch_size=1, shuffle=False
        )
        optimizer = torch.optim.SGD(tiny_model.parameters(), lr=0.0)
        history = train_model_simple(
            tiny_model,
            loader,
            loader,
            optimizer,
            "cpu",
            num_epochs=5,
            eval_freq=1,
            eval_iter=1,
            max_steps=3,
        )
        assert history.steps == [0, 1, 2]

    def test_empty_loader_loss_is_nan(self, tiny_model: GPTModel) -> None:
        empty = TensorDataset(
            torch.empty(0, 4, dtype=torch.long), torch.empty(0, 4, dtype=torch.long)
        )
        assert np.isnan(calc_loss_loader(DataLoader(empty), tiny_model, "cpu"))


class TestClassifier:
    TEXTS = ["WIN a FREE prize now!!! Call 0800", "see you at dinner tonight?"] * 8
    LABELS = [1, 0] * 8

    def test_dataset_pads_and_truncates(self) -> None:
        tok = get_gpt2_tokenizer()
        ds = SpamDataset(["hi", "a much longer message than the first"], [0, 1], tok)
        assert ds.max_length == len(tok.encode("a much longer message than the first"))
        x0, y0 = ds[0]
        assert x0.shape == (ds.max_length,)
        assert x0[-1] == GPT2_EOS_ID
        assert y0 == 0
        short = SpamDataset(["a much longer message"], [1], tok, max_length=2)
        assert short[0][0].shape == (2,)

    def test_dataset_rejects_mismatched_lengths(self) -> None:
        with pytest.raises(ValueError, match="labels"):
            SpamDataset(["a", "b"], [0], get_gpt2_tokenizer())

    def test_prepare_classifier_freezes_all_but_last_block(self, tiny_model: GPTModel) -> None:
        prepare_classifier(tiny_model)
        trainable = {n for n, p in tiny_model.named_parameters() if p.requires_grad}
        assert tiny_model.out_head.out_features == 2
        assert "out_head.weight" in trainable
        assert "final_norm.scale" in trainable
        assert any(n.startswith("trf_blocks.1.") for n in trainable)
        assert not any(n.startswith(("trf_blocks.0.", "tok_emb", "pos_emb")) for n in trainable)

    def test_training_learns_toy_task(self, tiny_model: GPTModel) -> None:
        tok = get_gpt2_tokenizer()
        model = prepare_classifier(tiny_model)
        ds = SpamDataset(self.TEXTS, self.LABELS, tok)
        loader = DataLoader(ds, batch_size=4, shuffle=True)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
        history = train_classifier_simple(
            model, loader, loader, optimizer, "cpu", num_epochs=8, eval_freq=4, eval_iter=4
        )
        assert history.examples_seen == 8 * len(ds)
        assert calc_accuracy_loader(loader, model, "cpu") == 1.0

        result = classify_text(self.TEXTS[0], model, tok, "cpu", max_length=ds.max_length)
        assert result.label == "spam"
        assert sum(result.probabilities) == pytest.approx(1.0)
        assert result.confidence == max(result.probabilities)

    def test_classify_rejects_empty_text(self, tiny_model: GPTModel) -> None:
        prepare_classifier(tiny_model)
        with pytest.raises(ValueError, match="empty"):
            classify_text("   ", tiny_model, get_gpt2_tokenizer(), "cpu")
