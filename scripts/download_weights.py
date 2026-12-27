"""Download OpenAI GPT-2 weights (safetensors) from Hugging Face, verified by SHA-256.

Examples:
    python scripts/download_weights.py                 # 124M
    python scripts/download_weights.py --size 124M 355M
"""

from __future__ import annotations

import argparse
import logging
import sys

from llm.config import GPT2_SIZES
from llm.download import DownloadError
from llm.weights import DEFAULT_MODELS_DIR, download_gpt2_safetensors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--size", nargs="+", choices=GPT2_SIZES, default=["124M"])
    parser.add_argument("--models-dir", default=str(DEFAULT_MODELS_DIR))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    for size in args.size:
        try:
            path = download_gpt2_safetensors(size, args.models_dir)
        except DownloadError as exc:
            logging.error("%s", exc)
            return 1
        print(f"GPT-2 {size}: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
