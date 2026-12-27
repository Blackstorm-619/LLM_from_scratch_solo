"""Shared fixtures: a tiny randomly initialised GPT that runs in milliseconds on CPU."""

from __future__ import annotations

import pytest
import torch

from llm.config import GPTConfig
from llm.model import GPTModel

TINY_CFG = GPTConfig(
    vocab_size=50257,  # real GPT-2 vocab so tiktoken ids are valid
    context_length=16,
    emb_dim=32,
    n_heads=4,
    n_layers=2,
    drop_rate=0.0,
    qkv_bias=True,
)


@pytest.fixture
def tiny_cfg() -> GPTConfig:
    return TINY_CFG


@pytest.fixture
def tiny_model() -> GPTModel:
    torch.manual_seed(0)
    model = GPTModel(TINY_CFG)
    model.eval()
    return model


@pytest.fixture
def small_vocab_model() -> GPTModel:
    """A model with a 20-token vocabulary, so sampling behaviour is easy to inspect."""
    torch.manual_seed(0)
    cfg = TINY_CFG.with_overrides(vocab_size=20)
    model = GPTModel(cfg)
    model.eval()
    return model
