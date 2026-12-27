"""Load OpenAI GPT-2 weights into :class:`~llm.model.GPTModel` (book section 5.5).

``params`` uses the nested layout produced by the book's ``load_gpt2_params_from_tf_ckpt``:
top-level ``wte``/``wpe``/``g``/``b`` plus ``blocks[i]["attn"|"mlp"|"ln_1"|"ln_2"]``.

Instead of the TensorFlow checkpoints (which need a ~500 MB ``tensorflow`` install just
to read them), weights are downloaded as ``model.safetensors`` from the
``openai-community`` Hugging Face repos — the approach of the book's bonus material
``ch05/02_alternative_weight_loading`` — and converted to the same nested layout.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.numpy import load_file
from torch import nn

from llm.config import GPT2Size, gpt2_config
from llm.download import download_file, remote_file_info
from llm.model import GPTModel, TransformerBlock

#: Hugging Face repo for each GPT-2 size.
GPT2_HF_REPOS: dict[GPT2Size, str] = {
    "124M": "openai-community/gpt2",
    "355M": "openai-community/gpt2-medium",
    "774M": "openai-community/gpt2-large",
    "1558M": "openai-community/gpt2-xl",
}
DEFAULT_MODELS_DIR = Path("checkpoints") / "gpt2"

_HF_BLOCK_KEY = re.compile(r"^h\.(\d+)\.(attn|mlp|ln_1|ln_2)\.(?:(\w+)\.)?(weight|bias)$")
_HF_SUFFIX = {"weight": "w", "bias": "b"}
_HF_LN_SUFFIX = {"weight": "g", "bias": "b"}


def assign(left: torch.Tensor, right: torch.Tensor | np.ndarray, name: str = "") -> nn.Parameter:
    """Return ``right`` as a parameter shaped, typed and placed like ``left``.

    Unlike a silent ``reshape``, a shape mismatch is an error: reshaping two arrays
    with the same number of elements (e.g. a transposed weight) "works" and produces
    a broken model with no warning. This matches the book's ``assign``.

    Raises:
        ValueError: If the shapes differ.
    """
    right_t = torch.as_tensor(right, dtype=left.dtype)
    if left.shape != right_t.shape:
        where = f" for {name}" if name else ""
        raise ValueError(
            f"Shape mismatch{where}: model expects {tuple(left.shape)}, "
            f"checkpoint has {tuple(right_t.shape)}"
        )
    return nn.Parameter(right_t.detach().clone().to(left.device))


def load_weights_into_gpt(gpt: GPTModel, params: Mapping[str, Any]) -> None:
    """Copy GPT-2 ``params`` into ``gpt`` in place (book listing 5.5).

    Raises:
        ValueError: If the model's config cannot hold the checkpoint (no QKV bias,
            wrong number of layers, or any tensor shape mismatch).
    """
    blocks = params["blocks"]
    if not gpt.cfg.qkv_bias:
        raise ValueError("GPT-2 checkpoints have QKV biases; build the model with qkv_bias=True")
    if len(blocks) != gpt.cfg.n_layers:
        raise ValueError(
            f"Checkpoint has {len(blocks)} layers but the model has {gpt.cfg.n_layers}"
        )
    # GPT-2 was trained with 1024 positions; a shorter context uses the first rows.
    wpe = np.asarray(params["wpe"])[: gpt.cfg.context_length]

    gpt.pos_emb.weight = assign(gpt.pos_emb.weight, wpe, "wpe")
    gpt.tok_emb.weight = assign(gpt.tok_emb.weight, params["wte"], "wte")

    for b, block_params in enumerate(blocks):
        block = gpt.trf_blocks[b]
        assert isinstance(block, TransformerBlock)
        att, ff = block.att, block.ff
        attn, mlp = block_params["attn"], block_params["mlp"]

        # GPT-2 fuses Q, K and V into one ``c_attn`` matrix; split it into three.
        q_w, k_w, v_w = np.split(attn["c_attn"]["w"], 3, axis=-1)
        att.W_query.weight = assign(att.W_query.weight, q_w.T, f"h{b}.attn.q.w")
        att.W_key.weight = assign(att.W_key.weight, k_w.T, f"h{b}.attn.k.w")
        att.W_value.weight = assign(att.W_value.weight, v_w.T, f"h{b}.attn.v.w")

        q_b, k_b, v_b = np.split(attn["c_attn"]["b"], 3, axis=-1)
        assert att.W_query.bias is not None
        assert att.W_key.bias is not None
        assert att.W_value.bias is not None
        att.W_query.bias = assign(att.W_query.bias, q_b, f"h{b}.attn.q.b")
        att.W_key.bias = assign(att.W_key.bias, k_b, f"h{b}.attn.k.b")
        att.W_value.bias = assign(att.W_value.bias, v_b, f"h{b}.attn.v.b")

        att.out_proj.weight = assign(
            att.out_proj.weight, attn["c_proj"]["w"].T, f"h{b}.attn.c_proj.w"
        )
        att.out_proj.bias = assign(att.out_proj.bias, attn["c_proj"]["b"], f"h{b}.attn.c_proj.b")

        fc_in, fc_out = ff.layers[0], ff.layers[2]
        assert isinstance(fc_in, nn.Linear)
        assert isinstance(fc_out, nn.Linear)
        fc_in.weight = assign(fc_in.weight, mlp["c_fc"]["w"].T, f"h{b}.mlp.c_fc.w")
        fc_in.bias = assign(fc_in.bias, mlp["c_fc"]["b"], f"h{b}.mlp.c_fc.b")
        fc_out.weight = assign(fc_out.weight, mlp["c_proj"]["w"].T, f"h{b}.mlp.c_proj.w")
        fc_out.bias = assign(fc_out.bias, mlp["c_proj"]["b"], f"h{b}.mlp.c_proj.b")

        block.norm1.scale = assign(block.norm1.scale, block_params["ln_1"]["g"], f"h{b}.ln_1.g")
        block.norm1.shift = assign(block.norm1.shift, block_params["ln_1"]["b"], f"h{b}.ln_1.b")
        block.norm2.scale = assign(block.norm2.scale, block_params["ln_2"]["g"], f"h{b}.ln_2.g")
        block.norm2.shift = assign(block.norm2.shift, block_params["ln_2"]["b"], f"h{b}.ln_2.b")

    gpt.final_norm.scale = assign(gpt.final_norm.scale, params["g"], "ln_f.g")
    gpt.final_norm.shift = assign(gpt.final_norm.shift, params["b"], "ln_f.b")
    # GPT-2 ties the output head to the token embedding.
    gpt.out_head.weight = assign(gpt.out_head.weight, params["wte"], "wte (out_head)")


def hf_to_gpt2_params(state: Mapping[str, np.ndarray]) -> dict[str, Any]:
    """Convert a Hugging Face GPT-2 state dict to the book's nested ``params`` layout.

    HF stores GPT-2's ``Conv1D`` weights as ``(in, out)``, the same orientation as the
    original TensorFlow checkpoints, so :func:`load_weights_into_gpt` applies unchanged.
    The non-learnable ``attn.bias``/``attn.masked_bias`` buffers are skipped. Keys may
    carry a ``transformer.`` prefix (``GPT2LMHeadModel`` exports).

    Raises:
        ValueError: If a required tensor is missing or a key is not recognised.
    """
    params: dict[str, Any] = {}
    blocks: dict[int, dict[str, Any]] = {}
    top_level = {"wte.weight": "wte", "wpe.weight": "wpe", "ln_f.weight": "g", "ln_f.bias": "b"}

    for raw_key, value in state.items():
        key = raw_key.removeprefix("transformer.")
        if key in top_level:
            params[top_level[key]] = value
            continue
        if key == "lm_head.weight" or key.endswith((".attn.bias", ".attn.masked_bias")):
            continue  # tied head / causal-mask buffers
        match = _HF_BLOCK_KEY.match(key)
        if match is None:
            raise ValueError(f"Unrecognised GPT-2 weight: {raw_key!r}")
        layer, module, sub, kind = match.groups()
        block = blocks.setdefault(int(layer), {})
        if module in ("ln_1", "ln_2"):
            block.setdefault(module, {})[_HF_LN_SUFFIX[kind]] = value
        else:
            block.setdefault(module, {}).setdefault(sub, {})[_HF_SUFFIX[kind]] = value

    missing = {"wte", "wpe", "g", "b"} - set(params)
    if missing or not blocks:
        raise ValueError(f"Incomplete GPT-2 state dict; missing {sorted(missing) or 'blocks'}")
    if sorted(blocks) != list(range(len(blocks))):
        raise ValueError(f"Non-contiguous layer indices: {sorted(blocks)}")
    params["blocks"] = [blocks[i] for i in range(len(blocks))]
    return params


def download_gpt2_safetensors(
    size: GPT2Size = "124M", models_dir: str | Path = DEFAULT_MODELS_DIR
) -> Path:
    """Download (or reuse) ``model.safetensors`` for a GPT-2 size, verified by SHA-256.

    The file is stored at ``<models_dir>/<size>/model.safetensors``.

    Raises:
        ValueError: For an unknown size.
        llm.download.DownloadError: If the download fails or does not verify.
    """
    if size not in GPT2_HF_REPOS:
        raise ValueError(f"Unknown GPT-2 size {size!r}; expected one of {tuple(GPT2_HF_REPOS)}")
    url = f"https://huggingface.co/{GPT2_HF_REPOS[size]}/resolve/main/model.safetensors"
    dest = Path(models_dir) / size / "model.safetensors"
    info = remote_file_info(url)
    return download_file(url, dest, expected_size=info.size, expected_sha256=info.sha256)


def load_gpt2(
    size: GPT2Size = "124M",
    *,
    models_dir: str | Path = DEFAULT_MODELS_DIR,
    context_length: int = 1024,
    drop_rate: float = 0.0,
    device: torch.device | str = "cpu",
    weights_path: str | Path | None = None,
) -> GPTModel:
    """Build a :class:`GPTModel` with OpenAI's pretrained GPT-2 weights.

    Args:
        size: GPT-2 size.
        models_dir: Where weights are cached (downloaded on first use).
        context_length: Context window (at most 1024).
        drop_rate: Dropout for fine-tuning; 0.0 for inference.
        device: Device to place the model on.
        weights_path: Use this ``.safetensors`` file instead of downloading.

    Returns:
        The model in eval mode.
    """
    path = Path(weights_path) if weights_path else download_gpt2_safetensors(size, models_dir)
    model = GPTModel(gpt2_config(size, context_length=context_length, drop_rate=drop_rate))
    load_weights_into_gpt(model, hf_to_gpt2_params(load_file(str(path))))
    return model.to(device).eval()
