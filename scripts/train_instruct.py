"""Instruction-fine-tune GPT-2 (book chapter 7) and save a checkpoint for the /instruct API.

Defaults reproduce the book: GPT-2 355M, 85/10/5 split, batch 8, AdamW (lr 5e-5,
weight decay 0.1), 2 epochs, responses generated for the test set and saved as JSON.
The full run needs a GPU (e.g. Colab); use --size 124M --max-steps N for a CPU smoke run.

Examples:
    python scripts/train_instruct.py                                   # full run (GPU)
    python scripts/train_instruct.py --size 124M --max-steps 5 --num-responses 3   # smoke
    python scripts/train_instruct.py --score-with-ollama                # + book 7.8 eval
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics
import sys
import time
from pathlib import Path

import torch

from llm.checkpoint import save_checkpoint
from llm.config import GPT2_SIZES
from llm.device import resolve_device
from llm.instruction import (
    INSTRUCTION_DATA_URL,
    create_instruction_dataloaders,
    download_and_load_file,
    format_input,
    generate_model_scores,
    generate_response,
    is_ollama_running,
    split_instruction_data,
)
from llm.tokenizer import get_gpt2_tokenizer
from llm.training import calc_loss_loader, train_model_simple
from llm.weights import DEFAULT_MODELS_DIR, load_gpt2

logger = logging.getLogger("train_instruct")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--size", choices=GPT2_SIZES, default="355M")
    parser.add_argument("--models-dir", default=str(DEFAULT_MODELS_DIR))
    parser.add_argument("--data", default="data/instruction-data.json")
    parser.add_argument("--data-url", default=INSTRUCTION_DATA_URL)
    parser.add_argument(
        "--output", default=None, help="default: checkpoints/llm_checkpoints/gpt2-<size>-sft.pt"
    )
    parser.add_argument("--responses-output", default="data/instruction-data-with-response.json")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--allowed-max-length", type=int, default=1024)
    parser.add_argument("--eval-freq", type=int, default=5)
    parser.add_argument("--eval-iter", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=None, help="stop early (smoke runs)")
    parser.add_argument(
        "--num-responses", type=int, default=None, help="test entries to answer (default: all)"
    )
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--score-with-ollama", action="store_true")
    parser.add_argument("--ollama-model", default="llama3")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    device = resolve_device(args.device)
    # Default: where the API looks for the 355M model (api/settings.py).
    output = Path(args.output or f"checkpoints/llm_checkpoints/gpt2-{args.size}-sft.pt")
    tokenizer = get_gpt2_tokenizer()

    data = download_and_load_file(args.data, args.data_url)
    train_data, val_data, test_data = split_instruction_data(data)
    logger.info(
        "Split sizes: train %d, val %d, test %d", len(train_data), len(val_data), len(test_data)
    )
    train_loader, val_loader, _ = create_instruction_dataloaders(
        train_data,
        val_data,
        test_data,
        tokenizer,
        batch_size=args.batch_size,
        allowed_max_length=args.allowed_max_length,
        seed=args.seed,
    )

    model = load_gpt2(args.size, models_dir=args.models_dir, device=device)
    torch.manual_seed(args.seed)
    with torch.no_grad():
        before = (
            calc_loss_loader(train_loader, model, device, num_batches=5),
            calc_loss_loader(val_loader, model, device, num_batches=5),
        )
    logger.info("Before training: train loss %.3f, val loss %.3f", *before)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    start = time.perf_counter()
    history = train_model_simple(
        model,
        train_loader,
        val_loader,
        optimizer,
        device,
        num_epochs=args.epochs,
        eval_freq=args.eval_freq,
        eval_iter=args.eval_iter,
        start_context=format_input(val_data[0]),
        tokenizer=tokenizer,
        max_steps=args.max_steps,
    )
    minutes = (time.perf_counter() - start) / 60
    logger.info("Training completed in %.2f minutes", minutes)

    entries = test_data[: args.num_responses] if args.num_responses else test_data
    with_responses = []
    for i, entry in enumerate(entries, 1):
        response = generate_response(
            model, tokenizer, entry, device, max_new_tokens=args.max_new_tokens
        )
        with_responses.append({**entry, "model_response": response})
        logger.info("[%d/%d] %s\n  -> %s", i, len(entries), entry["instruction"], response)
    responses_path = Path(args.responses_output)
    responses_path.parent.mkdir(parents=True, exist_ok=True)
    responses_path.write_text(json.dumps(with_responses, indent=4), encoding="utf-8")
    logger.info("Wrote %d responses to %s", len(with_responses), responses_path)

    metadata: dict[str, object] = {
        "base_model": f"gpt2-{args.size}",
        "task": "instruction-following (Alpaca prompt format)",
        "loss_before": {"train": before[0], "val": before[1]},
        "final_losses": {
            "train": history.train_losses[-1] if history.train_losses else None,
            "val": history.val_losses[-1] if history.val_losses else None,
        },
        "train_minutes": round(minutes, 2),
        "hyperparameters": {
            k: getattr(args, k)
            for k in (
                "epochs",
                "batch_size",
                "lr",
                "weight_decay",
                "allowed_max_length",
                "max_steps",
                "seed",
            )
        },
    }
    if args.score_with_ollama:
        if is_ollama_running():
            scores = generate_model_scores(with_responses, model=args.ollama_model)
            if scores:
                metadata["ollama_score"] = {
                    "model": args.ollama_model,
                    "mean": statistics.mean(scores),
                    "n": len(scores),
                }
                logger.info(
                    "Average Ollama score: %.2f (n=%d)", statistics.mean(scores), len(scores)
                )
        else:
            logger.warning("Ollama is not running at localhost:11434; skipping scoring")

    path = save_checkpoint(output, model, kind="instruct", metadata=metadata)
    logger.info("Saved checkpoint to %s", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
