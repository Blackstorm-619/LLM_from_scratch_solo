"""Generate text with pretrained GPT-2 (book section 5.5), optionally benchmarking the KV cache.

Examples:
    python scripts/generate.py "Every effort moves you" --top-k 50 --temperature 1.5 --seed 123
    python scripts/generate.py "Every effort moves you" --max-new-tokens 200 --benchmark
"""

from __future__ import annotations

import argparse
import logging
import sys
import time

import torch

from llm.config import GPT2_SIZES
from llm.device import resolve_device
from llm.generation import generate
from llm.tokenizer import get_gpt2_tokenizer, text_to_token_ids, token_ids_to_text
from llm.weights import DEFAULT_MODELS_DIR, load_gpt2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("prompt")
    parser.add_argument("--size", choices=GPT2_SIZES, default="124M")
    parser.add_argument("--models-dir", default=str(DEFAULT_MODELS_DIR))
    parser.add_argument("--max-new-tokens", type=int, default=25)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-cache", action="store_true", help="disable the KV cache")
    parser.add_argument(
        "--benchmark", action="store_true", help="time greedy decoding with and without the cache"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    device = resolve_device(args.device)
    tokenizer = get_gpt2_tokenizer()
    model = load_gpt2(args.size, models_dir=args.models_dir, device=device)
    idx = text_to_token_ids(args.prompt, tokenizer).to(device)

    # Global seed, like the book, so the book's sampled outputs are reproducible.
    torch.manual_seed(args.seed)
    out = generate(
        model,
        idx,
        args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        use_cache=not args.no_cache,
    )
    print(token_ids_to_text(out, tokenizer))

    if args.benchmark:
        for use_cache in (False, True):
            start = time.perf_counter()
            result = generate(model, idx, args.max_new_tokens, use_cache=use_cache)
            elapsed = time.perf_counter() - start
            n = result.shape[1] - idx.shape[1]
            print(f"cache={use_cache!s:5}  {n} tokens in {elapsed:.2f}s  ({n / elapsed:.1f} tok/s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
