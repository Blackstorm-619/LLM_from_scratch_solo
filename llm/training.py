"""Language-model training loop (book chapter 5.1-5.2; reused for chapter 7).

The book prints progress from inside the loop; here progress goes through ``logging``
and the loss curves are returned as a :class:`TrainingHistory`.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

import torch
from torch.utils.data import DataLoader

from llm.generation import generate
from llm.model import GPTModel
from llm.tokenizer import TokenEncoder, text_to_token_ids, token_ids_to_text

logger = logging.getLogger(__name__)

Batch = tuple[torch.Tensor, torch.Tensor]


def calc_loss_batch(
    input_batch: torch.Tensor,
    target_batch: torch.Tensor,
    model: torch.nn.Module,
    device: torch.device | str,
) -> torch.Tensor:
    """Mean next-token cross-entropy over one batch (book section 5.1.3).

    Targets equal to ``-100`` (PyTorch's default ``ignore_index``) are skipped, which
    is how chapter 7 masks padding.
    """
    input_batch = input_batch.to(device)
    target_batch = target_batch.to(device)
    logits = model(input_batch)
    return torch.nn.functional.cross_entropy(logits.flatten(0, 1), target_batch.flatten())


def calc_loss_loader(
    data_loader: Iterable[Batch],
    model: torch.nn.Module,
    device: torch.device | str,
    num_batches: int | None = None,
    *,
    loss_fn: Callable[
        [torch.Tensor, torch.Tensor, torch.nn.Module, torch.device | str], torch.Tensor
    ] = calc_loss_batch,
) -> float:
    """Average loss over the first ``num_batches`` batches (book listing 5.2).

    Returns ``nan`` for an empty loader, like the book.
    """
    total_batches = len(data_loader) if isinstance(data_loader, DataLoader) else None
    if total_batches == 0:
        return float("nan")
    if num_batches is not None and total_batches is not None:
        num_batches = min(num_batches, total_batches)

    total_loss, seen = 0.0, 0
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if num_batches is not None and i >= num_batches:
            break
        total_loss += loss_fn(input_batch, target_batch, model, device).item()
        seen += 1
    return total_loss / seen if seen else float("nan")


def evaluate_model(
    model: torch.nn.Module,
    train_loader: Iterable[Batch],
    val_loader: Iterable[Batch],
    device: torch.device | str,
    eval_iter: int,
) -> tuple[float, float]:
    """Train and validation loss over ``eval_iter`` batches each (book listing 5.3)."""
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            train_loss = calc_loss_loader(train_loader, model, device, num_batches=eval_iter)
            val_loss = calc_loss_loader(val_loader, model, device, num_batches=eval_iter)
    finally:
        model.train(was_training)
    return train_loss, val_loss


def generate_sample(
    model: GPTModel,
    tokenizer: TokenEncoder,
    device: torch.device | str,
    start_context: str,
    max_new_tokens: int = 50,
) -> str:
    """Greedy-decode a short continuation of ``start_context`` to eyeball progress."""
    encoded = text_to_token_ids(start_context, tokenizer).to(device)
    token_ids = generate(model, encoded, max_new_tokens)
    return token_ids_to_text(token_ids, tokenizer).replace("\n", " ")


@dataclass
class TrainingHistory:
    """Loss curves recorded every ``eval_freq`` optimizer steps."""

    train_losses: list[float] = field(default_factory=list)
    val_losses: list[float] = field(default_factory=list)
    tokens_seen: list[int] = field(default_factory=list)
    steps: list[int] = field(default_factory=list)


def train_model_simple(
    model: GPTModel,
    train_loader: DataLoader[Batch],
    val_loader: DataLoader[Batch],
    optimizer: torch.optim.Optimizer,
    device: torch.device | str,
    num_epochs: int,
    eval_freq: int,
    eval_iter: int,
    start_context: str | None = None,
    tokenizer: TokenEncoder | None = None,
    *,
    max_steps: int | None = None,
) -> TrainingHistory:
    """Train a language model (book listing 5.3).

    Args:
        model: Model to train (already on ``device``).
        train_loader: Training batches of ``(inputs, targets)``.
        val_loader: Validation batches.
        optimizer: Optimizer over the model's trainable parameters.
        device: Device the batches are moved to.
        num_epochs: Passes over ``train_loader``.
        eval_freq: Evaluate every ``eval_freq`` optimizer steps.
        eval_iter: Batches used per evaluation.
        start_context: If given (with ``tokenizer``), log a greedy sample after
            every epoch.
        tokenizer: Tokenizer for the sample.
        max_steps: Optional hard stop, useful for quick smoke runs.

    Raises:
        ValueError: For non-positive ``num_epochs``/``eval_freq``/``eval_iter``.
    """
    if num_epochs < 1 or eval_freq < 1 or eval_iter < 1:
        raise ValueError("num_epochs, eval_freq and eval_iter must all be >= 1")

    history = TrainingHistory()
    tokens_seen, global_step = 0, -1

    for epoch in range(num_epochs):
        model.train()
        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            loss.backward()
            optimizer.step()
            tokens_seen += input_batch.numel()
            global_step += 1

            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(
                    model, train_loader, val_loader, device, eval_iter
                )
                history.train_losses.append(train_loss)
                history.val_losses.append(val_loss)
                history.tokens_seen.append(tokens_seen)
                history.steps.append(global_step)
                logger.info(
                    "Ep %d (Step %06d): Train loss %.3f, Val loss %.3f",
                    epoch + 1,
                    global_step,
                    train_loss,
                    val_loss,
                )
            if max_steps is not None and global_step + 1 >= max_steps:
                break

        if start_context is not None and tokenizer is not None:
            logger.info("Sample: %s", generate_sample(model, tokenizer, device, start_context))
        if max_steps is not None and global_step + 1 >= max_steps:
            break

    return history
