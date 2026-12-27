"""Fine-tune GPT-2 as an SMS spam classifier (book chapter 6) and save a checkpoint.

Defaults reproduce the book: GPT-2 124M, balanced dataset, 70/10/20 split, batch 8,
AdamW (lr 5e-5, weight decay 0.1), 5 epochs, last block + final norm + new head trained.

Examples:
    python scripts/train_classifier.py
    python scripts/train_classifier.py --max-steps 5 --output checkpoints/smoke_cls.pt  # smoke
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from llm.checkpoint import save_checkpoint
from llm.classification import (
    SPAM_LABELS,
    SpamDataset,
    calc_accuracy_loader,
    classify_text,
    prepare_classifier,
    train_classifier_simple,
)
from llm.config import GPT2_SIZES
from llm.device import resolve_device
from llm.spam_data import DEFAULT_SPAM_TSV, prepare_spam_splits
from llm.tokenizer import get_gpt2_tokenizer
from llm.weights import DEFAULT_MODELS_DIR, load_gpt2

logger = logging.getLogger("train_classifier")

EXAMPLES = (
    "You are a winner you have been specially selected to receive $1000 cash or a $2000 award.",
    "Hey, just wanted to check if we're still on for dinner tonight? Let me know!",
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--size", choices=GPT2_SIZES, default="124M")
    parser.add_argument("--models-dir", default=str(DEFAULT_MODELS_DIR))
    parser.add_argument("--data", default=str(DEFAULT_SPAM_TSV), help="SMSSpamCollection TSV")
    # Where the API looks for it (api/settings.py).
    parser.add_argument("--output", default="checkpoints/llm_checkpoints/spam_classifier.pt")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--eval-freq", type=int, default=50)
    parser.add_argument("--eval-iter", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=None, help="stop early (smoke runs)")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    device = resolve_device(args.device)
    tokenizer = get_gpt2_tokenizer()
    train_df, val_df, test_df = prepare_spam_splits(args.data, seed=args.seed)
    logger.info("Split sizes: train %d, val %d, test %d", len(train_df), len(val_df), len(test_df))

    train_ds = SpamDataset(train_df["Text"].tolist(), train_df["Label"].tolist(), tokenizer)
    max_length = train_ds.max_length
    val_ds = SpamDataset(val_df["Text"].tolist(), val_df["Label"].tolist(), tokenizer, max_length)
    test_ds = SpamDataset(
        test_df["Text"].tolist(), test_df["Label"].tolist(), tokenizer, max_length
    )
    logger.info("Padding length (longest training message): %d tokens", max_length)

    torch.manual_seed(args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size)

    model = load_gpt2(args.size, models_dir=args.models_dir, device="cpu")
    model = prepare_classifier(model, num_classes=len(SPAM_LABELS), seed=args.seed).to(device)

    torch.manual_seed(args.seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    start = time.perf_counter()
    history = train_classifier_simple(
        model,
        train_loader,
        val_loader,
        optimizer,
        device,
        num_epochs=args.epochs,
        eval_freq=args.eval_freq,
        eval_iter=args.eval_iter,
        max_steps=args.max_steps,
    )
    minutes = (time.perf_counter() - start) / 60
    logger.info("Training completed in %.2f minutes", minutes)

    metrics = {
        "train_accuracy": calc_accuracy_loader(train_loader, model, device),
        "val_accuracy": calc_accuracy_loader(val_loader, model, device),
        "test_accuracy": calc_accuracy_loader(test_loader, model, device),
    }
    for name, value in metrics.items():
        logger.info("%s: %.2f%%", name, value * 100)

    for text in EXAMPLES:
        result = classify_text(text, model, tokenizer, device, max_length=max_length)
        logger.info("%-8s (%.3f)  %s", result.label, result.confidence, text)

    path = save_checkpoint(
        Path(args.output),
        model,
        kind="classifier",
        max_length=max_length,
        labels=SPAM_LABELS,
        metadata={
            "base_model": f"gpt2-{args.size}",
            "task": "sms-spam",
            "metrics": metrics,
            "examples_seen": history.examples_seen,
            "train_minutes": round(minutes, 2),
            "hyperparameters": {
                k: getattr(args, k)
                for k in ("epochs", "batch_size", "lr", "weight_decay", "max_steps", "seed")
            },
        },
    )
    logger.info("Saved checkpoint to %s", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
