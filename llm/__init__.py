"""GPT-2 style LLM built from scratch.

Follows Sebastian Raschka's *Build a Large Language Model (From Scratch)*.

The chapter notebooks in ``01_tokenization`` … ``07_finetuning_instructions`` are the
learning record; this package is the typed, tested implementation used by the
scripts and the API server.

Chapter map:
    2 tokenization / data  → :mod:`llm.tokenizer`, :mod:`llm.data`
    3 attention            → :mod:`llm.attention` (with KV cache)
    4 GPT architecture     → :mod:`llm.model`, :mod:`llm.config`
    5 pretraining / decode → :mod:`llm.training`, :mod:`llm.generation`, :mod:`llm.weights`
    6 classification       → :mod:`llm.classification`
    7 instruction tuning   → :mod:`llm.instruction`
"""

from importlib.metadata import PackageNotFoundError, version

from llm.config import GPT_CONFIG_124M, GPTConfig, gpt2_config
from llm.generation import GeneratedToken, generate, generate_text_simple, stream_generate
from llm.model import GPTModel, count_parameters
from llm.tokenizer import get_gpt2_tokenizer, text_to_token_ids, token_ids_to_text

try:
    __version__: str = version("llm-from-scratch")
except PackageNotFoundError:  # running from a source checkout without installing
    __version__ = "0.0.0+unknown"

__all__ = [
    "GPT_CONFIG_124M",
    "GPTConfig",
    "GPTModel",
    "GeneratedToken",
    "__version__",
    "count_parameters",
    "generate",
    "generate_text_simple",
    "get_gpt2_tokenizer",
    "gpt2_config",
    "stream_generate",
    "text_to_token_ids",
    "token_ids_to_text",
]
