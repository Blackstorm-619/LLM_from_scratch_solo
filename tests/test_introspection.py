"""Glass-box helpers: attention maps, logit lens, embedding neighbours."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from llm.introspection import attention_map, default_lens_layers, logit_lens, nearest_neighbors
from llm.model import GPTModel

IDS = torch.tensor([[15496, 995, 11, 314, 716]])  # "Hello world, I am"


def test_attention_weights_reproduce_forward(tiny_model: GPTModel) -> None:
    att = tiny_model.get_block(0).att
    x = torch.randn(1, 5, tiny_model.cfg.emb_dim)
    weights = att.attention_weights(x)
    values = att._split_heads(att.W_value(x))
    context = (weights @ values).transpose(1, 2).reshape(1, 5, att.d_out)
    torch.testing.assert_close(att.out_proj(context), att(x))


def test_attention_map_is_causal_and_normalised(tiny_model: GPTModel) -> None:
    n = IDS.shape[1]
    for head in (None, 1, tiny_model.cfg.n_heads):
        weights = attention_map(tiny_model, IDS, layer=tiny_model.cfg.n_layers, head=head)
        assert weights.shape == (n, n)
        torch.testing.assert_close(weights.sum(dim=-1), torch.ones(n))
        assert torch.all(torch.triu(weights, diagonal=1) == 0)


def test_attention_map_mean_is_average_of_heads(tiny_model: GPTModel) -> None:
    heads = [attention_map(tiny_model, IDS, layer=1, head=h) for h in range(1, 5)]
    torch.testing.assert_close(
        attention_map(tiny_model, IDS, layer=1), torch.stack(heads).mean(dim=0)
    )


def test_attention_map_restores_training_mode_and_leaves_cache_empty(
    tiny_model: GPTModel,
) -> None:
    tiny_model.train()
    attention_map(tiny_model, IDS, layer=1)
    assert tiny_model.training
    assert tiny_model.get_block(0).att.cache_k is None


@pytest.mark.parametrize(("layer", "head"), [(0, None), (3, None), (1, 0), (1, 5)])
def test_attention_map_rejects_bad_layer_or_head(
    tiny_model: GPTModel, layer: int, head: int | None
) -> None:
    with pytest.raises(ValueError):
        attention_map(tiny_model, IDS, layer=layer, head=head)


def test_logit_lens_last_layer_matches_model_output(tiny_model: GPTModel) -> None:
    (last,) = logit_lens(tiny_model, IDS, layers=[tiny_model.cfg.n_layers], top_n=3)
    with torch.no_grad():
        probs = torch.softmax(tiny_model(IDS)[0], dim=-1)
    expected_p, expected_ids = torch.topk(probs, 3, dim=-1)
    assert torch.equal(last.token_ids, expected_ids)
    torch.testing.assert_close(last.probs, expected_p)


def test_logit_lens_keeps_requested_order_and_shapes(tiny_model: GPTModel) -> None:
    results = logit_lens(tiny_model, IDS, layers=[2, 1], top_n=5)
    assert [r.layer for r in results] == [2, 1]
    for r in results:
        assert r.token_ids.shape == r.probs.shape == (IDS.shape[1], 5)
        assert torch.all(r.probs[:, :-1] >= r.probs[:, 1:])


@pytest.mark.parametrize("layers", [[], [0], [3]])
def test_logit_lens_rejects_bad_layers(tiny_model: GPTModel, layers: list[int]) -> None:
    with pytest.raises(ValueError):
        logit_lens(tiny_model, IDS, layers=layers)


@pytest.mark.parametrize(
    ("n_layers", "expected"),
    [(12, [1, 4, 8, 12]), (24, [1, 8, 16, 24]), (2, [1, 2]), (1, [1])],
)
def test_default_lens_layers(n_layers: int, expected: list[int]) -> None:
    assert default_lens_layers(n_layers) == expected


def test_nearest_neighbors_are_sorted_and_exclude_query(tiny_model: GPTModel) -> None:
    found = nearest_neighbors(tiny_model, 995, k=8)
    assert len(found) == 8
    assert 995 not in [i for i, _ in found]
    sims = [s for _, s in found]
    assert sims == sorted(sims, reverse=True)
    table = tiny_model.tok_emb.weight.detach()
    best_id, best_sim = found[0]
    expected = F.cosine_similarity(table[best_id], table[995], dim=0)
    assert best_sim == pytest.approx(float(expected), abs=1e-5)


def test_nearest_neighbors_finds_a_duplicate_embedding(tiny_model: GPTModel) -> None:
    with torch.no_grad():
        tiny_model.tok_emb.weight[7] = tiny_model.tok_emb.weight[995] * 3.0
    assert nearest_neighbors(tiny_model, 995, k=1)[0][0] == 7


@pytest.mark.parametrize(("token_id", "k"), [(-1, 5), (50257, 5), (1, 0)])
def test_nearest_neighbors_rejects_bad_args(tiny_model: GPTModel, token_id: int, k: int) -> None:
    with pytest.raises(ValueError):
        nearest_neighbors(tiny_model, token_id, k=k)
