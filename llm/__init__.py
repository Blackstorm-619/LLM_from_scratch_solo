"""GPT-2 style LLM built from scratch.

Follows Sebastian Raschka's *Build a Large Language Model (From Scratch)*.

The chapter notebooks in ``01_tokenization`` … ``07_finetuning_instructions`` are the
learning record; this package is the typed, tested implementation that the scripts,
the API server and (from M1 on) the notebooks import from.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__: str = version("llm-from-scratch")
except PackageNotFoundError:  # running from a source checkout without installing
    __version__ = "0.0.0+unknown"

__all__ = ["__version__"]
