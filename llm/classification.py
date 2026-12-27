"""Fine-tuning GPT-2 as a spam classifier (book chapter 6).

Pandas is only needed for :meth:`SpamDataset.from_csv`, so the inference path (used
by the API server) does not depend on it.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from llm.model import GPTModel
from llm.tokenizer import GPT2_EOS_ID, TokenEncoder
from llm.training import calc_loss_loader

logger = logging.getLogger(__name__)

Batch = tuple[torch.Tensor, torch.Tensor]

#: Class names in label-id order, as used by the book (0 = ham, 1 = spam).
SPAM_LABELS: tuple[str, ...] = ("not spam", "spam")


def _pad_or_truncate(ids: list[int], length: int, pad_token_id: int) -> list[int]:
    """Truncate ``ids`` to ``length`` tokens, then right-pad with ``pad_token_id``."""
    truncated = ids[:length]
    return truncated + [pad_token_id] * (length - len(truncated))


class SpamDataset(Dataset[Batch]):
    """Token ids padded/truncated to a fixed length, with integer labels (book listing 6.4).

    Args:
        texts: Messages.
        labels: Class ids (0 = ham, 1 = spam).
        tokenizer: Tokenizer for ``texts``.
        max_length: Pad/truncate to this many tokens. ``None`` uses the longest
            encoded text; pass the training set's value to the validation/test sets.
        pad_token_id: Padding id (``<|endoftext|>`` in the book).
    """

    def __init__(
        self,
        texts: Sequence[str],
        labels: Sequence[int],
        tokenizer: TokenEncoder,
        max_length: int | None = None,
        pad_token_id: int = GPT2_EOS_ID,
    ) -> None:
        if len(texts) != len(labels):
            raise ValueError(f"Got {len(texts)} texts but {len(labels)} labels")
        if not texts:
            raise ValueError("SpamDataset needs at least one example")
        self.labels = [int(label) for label in labels]
        encoded = [tokenizer.encode(text) for text in texts]
        self.max_length = max_length if max_length is not None else max(map(len, encoded))
        if self.max_length < 1:
            raise ValueError(f"max_length must be >= 1, got {self.max_length}")
        self.encoded_texts = [
            _pad_or_truncate(ids, self.max_length, pad_token_id) for ids in encoded
        ]

    @classmethod
    def from_csv(
        cls,
        csv_file: str | Path,
        tokenizer: TokenEncoder,
        max_length: int | None = None,
        pad_token_id: int = GPT2_EOS_ID,
    ) -> SpamDataset:
        """Load a CSV with ``Text`` and ``Label`` columns, as written by the book."""
        import pandas as pd  # optional dependency (``train`` extra), so imported lazily

        df = pd.read_csv(csv_file)
        missing = {"Text", "Label"} - set(df.columns)
        if missing:
            raise ValueError(f"{csv_file} is missing columns: {sorted(missing)}")
        return cls(
            df["Text"].astype(str).tolist(),
            df["Label"].astype(int).tolist(),
            tokenizer,
            max_length,
            pad_token_id,
        )

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> Batch:
        return (
            torch.tensor(self.encoded_texts[index], dtype=torch.long),
            torch.tensor(self.labels[index], dtype=torch.long),
        )


def prepare_classifier(model: GPTModel, num_classes: int = 2, seed: int = 123) -> GPTModel:
    """Turn a pretrained GPT into a classifier in place (book section 6.5).

    Freezes everything, replaces ``out_head`` with a ``num_classes``-way linear layer,
    and unfreezes the last transformer block and the final LayerNorm.
    """
    if num_classes < 2:
        raise ValueError(f"num_classes must be >= 2, got {num_classes}")
    for param in model.parameters():
        param.requires_grad = False
    torch.manual_seed(seed)
    model.out_head = nn.Linear(model.cfg.emb_dim, num_classes)
    for param in model.trf_blocks[-1].parameters():
        param.requires_grad = True
    for param in model.final_norm.parameters():
        param.requires_grad = True
    return model


def calc_loss_batch_classifier(
    input_batch: torch.Tensor,
    target_batch: torch.Tensor,
    model: nn.Module,
    device: torch.device | str,
) -> torch.Tensor:
    """Cross-entropy on the last token's logits (book listing 6.7)."""
    logits = model(input_batch.to(device))[:, -1, :]
    return nn.functional.cross_entropy(logits, target_batch.to(device))


def calc_accuracy_loader(
    data_loader: Iterable[Batch],
    model: nn.Module,
    device: torch.device | str,
    num_batches: int | None = None,
) -> float:
    """Classification accuracy over the first ``num_batches`` batches (book listing 6.6)."""
    was_training = model.training
    model.eval()
    correct, total = 0, 0
    try:
        for i, (input_batch, target_batch) in enumerate(data_loader):
            if num_batches is not None and i >= num_batches:
                break
            with torch.no_grad():
                logits = model(input_batch.to(device))[:, -1, :]
            predicted = torch.argmax(logits, dim=-1)
            total += predicted.shape[0]
            correct += int((predicted == target_batch.to(device)).sum().item())
    finally:
        model.train(was_training)
    return correct / total if total else float("nan")


def evaluate_classifier(
    model: nn.Module,
    train_loader: Iterable[Batch],
    val_loader: Iterable[Batch],
    device: torch.device | str,
    eval_iter: int,
) -> tuple[float, float]:
    """Train and validation classification loss over ``eval_iter`` batches."""
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            train_loss = calc_loss_loader(
                train_loader, model, device, eval_iter, loss_fn=calc_loss_batch_classifier
            )
            val_loss = calc_loss_loader(
                val_loader, model, device, eval_iter, loss_fn=calc_loss_batch_classifier
            )
    finally:
        model.train(was_training)
    return train_loss, val_loss


@dataclass
class ClassifierHistory:
    """Loss curves (every ``eval_freq`` steps) and accuracies (every epoch)."""

    train_losses: list[float] = field(default_factory=list)
    val_losses: list[float] = field(default_factory=list)
    train_accs: list[float] = field(default_factory=list)
    val_accs: list[float] = field(default_factory=list)
    examples_seen: int = 0


def train_classifier_simple(
    model: nn.Module,
    train_loader: DataLoader[Batch],
    val_loader: DataLoader[Batch],
    optimizer: torch.optim.Optimizer,
    device: torch.device | str,
    num_epochs: int,
    eval_freq: int,
    eval_iter: int,
    *,
    max_steps: int | None = None,
) -> ClassifierHistory:
    """Fine-tune the classifier (book listing 6.10).

    Raises:
        ValueError: For non-positive ``num_epochs``/``eval_freq``/``eval_iter``.
    """
    if num_epochs < 1 or eval_freq < 1 or eval_iter < 1:
        raise ValueError("num_epochs, eval_freq and eval_iter must all be >= 1")

    history = ClassifierHistory()
    global_step = -1
    for epoch in range(num_epochs):
        model.train()
        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()
            loss = calc_loss_batch_classifier(input_batch, target_batch, model, device)
            loss.backward()
            optimizer.step()
            history.examples_seen += input_batch.shape[0]
            global_step += 1

            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_classifier(
                    model, train_loader, val_loader, device, eval_iter
                )
                history.train_losses.append(train_loss)
                history.val_losses.append(val_loss)
                logger.info(
                    "Ep %d (Step %06d): Train loss %.3f, Val loss %.3f",
                    epoch + 1,
                    global_step,
                    train_loss,
                    val_loss,
                )
            if max_steps is not None and global_step + 1 >= max_steps:
                break

        train_acc = calc_accuracy_loader(train_loader, model, device, num_batches=eval_iter)
        val_acc = calc_accuracy_loader(val_loader, model, device, num_batches=eval_iter)
        history.train_accs.append(train_acc)
        history.val_accs.append(val_acc)
        logger.info(
            "Training accuracy: %.2f%% | Validation accuracy: %.2f%%",
            train_acc * 100,
            val_acc * 100,
        )
        if max_steps is not None and global_step + 1 >= max_steps:
            break
    return history


@dataclass(frozen=True, slots=True)
class ClassificationResult:
    """Prediction for one text."""

    label_id: int
    label: str
    confidence: float
    probabilities: tuple[float, ...]


def classify_text(
    text: str,
    model: GPTModel,
    tokenizer: TokenEncoder,
    device: torch.device | str,
    max_length: int | None = None,
    pad_token_id: int = GPT2_EOS_ID,
    labels: Sequence[str] = SPAM_LABELS,
) -> ClassificationResult:
    """Classify ``text`` (book listing 6.12, extended with probabilities).

    The text is truncated/padded to ``max_length`` exactly as during training — pass
    the training set's ``max_length`` (saved with the checkpoint); a different
    length changes which position is "last" and degrades accuracy.

    Raises:
        ValueError: If ``text`` is empty or ``labels`` does not match the head size.
    """
    if not text.strip():
        raise ValueError("text must not be empty")
    supported = model.pos_emb.weight.shape[0]
    length = supported if max_length is None else min(max_length, supported)

    input_ids = _pad_or_truncate(tokenizer.encode(text), length, pad_token_id)
    input_tensor = torch.tensor(input_ids, dtype=torch.long, device=device).unsqueeze(0)

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            logits = model(input_tensor)[:, -1, :]
    finally:
        model.train(was_training)

    probs = torch.softmax(logits, dim=-1)[0]
    if probs.shape[0] != len(labels):
        raise ValueError(f"Model has {probs.shape[0]} classes but {len(labels)} labels given")
    label_id = int(torch.argmax(probs).item())
    return ClassificationResult(
        label_id=label_id,
        label=labels[label_id],
        confidence=float(probs[label_id]),
        probabilities=tuple(float(p) for p in probs.tolist()),
    )


def classify_review(
    text: str,
    model: GPTModel,
    tokenizer: TokenEncoder,
    device: torch.device | str,
    max_length: int | None = None,
    pad_token_id: int = GPT2_EOS_ID,
) -> str:
    """Book-compatible wrapper returning ``"spam"`` or ``"not spam"``."""
    return classify_text(text, model, tokenizer, device, max_length, pad_token_id).label
