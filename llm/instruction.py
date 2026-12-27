"""Instruction fine-tuning (book chapter 7).

Pipeline: download → :func:`format_input` (Alpaca prompt style) → split →
:class:`InstructionDataset` → :func:`custom_collate_fn` (pad, shift, mask padding with
``-100``, truncate) → train with :func:`llm.training.train_model_simple` →
:func:`generate_response` / :func:`extract_response` → score with a larger local model
through Ollama (:func:`generate_model_scores`).
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from collections.abc import Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any, TypedDict, cast

import requests
import torch
from torch.utils.data import DataLoader, Dataset

from llm.generation import generate
from llm.model import GPTModel
from llm.tokenizer import GPT2_EOS_ID, TokenEncoder, text_to_token_ids, token_ids_to_text

logger = logging.getLogger(__name__)

INSTRUCTION_DATA_URL = (
    "https://raw.githubusercontent.com/rasbt/LLMs-from-scratch"
    "/main/ch07/01_main-chapter-code/instruction-data.json"
)
#: PyTorch's ``cross_entropy`` default ``ignore_index``.
IGNORE_INDEX = -100
RESPONSE_HEADER = "\n\n### Response:\n"
OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"


class InstructionEntry(TypedDict):
    """One example: ``input`` may be an empty string."""

    instruction: str
    input: str
    output: str


def _validate_entries(data: Any) -> list[InstructionEntry]:
    if not isinstance(data, list):
        raise ValueError("Instruction data must be a JSON list of objects")
    for i, entry in enumerate(data):
        if not isinstance(entry, dict):
            raise ValueError(f"Entry {i} is not an object")
        for key in ("instruction", "input", "output"):
            if not isinstance(entry.get(key), str):
                raise ValueError(f"Entry {i} is missing string field {key!r}")
    return cast(list[InstructionEntry], data)


def download_and_load_file(
    file_path: str | Path, url: str = INSTRUCTION_DATA_URL, timeout: float = 30.0
) -> list[InstructionEntry]:
    """Download the instruction dataset once, then load it (book listing 7.1).

    The download is written atomically, so an interrupted download never leaves a
    truncated JSON file behind.

    Raises:
        requests.HTTPError: If the download fails.
        ValueError: If the file is not a list of instruction entries.
    """
    path = Path(file_path)
    if not path.exists():
        response = requests.get(url, timeout=timeout)
        response.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(response.text)
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
    with path.open(encoding="utf-8") as f:
        return _validate_entries(json.load(f))


def format_input(entry: Mapping[str, Any]) -> str:
    """Format an entry as an Alpaca-style prompt, without the response (book listing 7.2)."""
    instruction_text = (
        "Below is an instruction that describes a task. "
        "Write a response that appropriately completes the request."
        f"\n\n### Instruction:\n{entry['instruction']}"
    )
    input_text = f"\n\n### Input:\n{entry['input']}" if entry.get("input") else ""
    return instruction_text + input_text


def format_example(entry: Mapping[str, Any]) -> str:
    """Prompt plus the desired response — the full training text."""
    return format_input(entry) + RESPONSE_HEADER + str(entry["output"])


def split_instruction_data(
    data: Sequence[InstructionEntry], train_frac: float = 0.85, test_frac: float = 0.10
) -> tuple[list[InstructionEntry], list[InstructionEntry], list[InstructionEntry]]:
    """Split into ``(train, val, test)``; the rest after train+test is validation (book 7.2).

    The split is in order (no shuffling), as in the book.
    """
    if not (0 < train_frac < 1 and 0 <= test_frac < 1 and train_frac + test_frac < 1):
        raise ValueError("Need 0 < train_frac, 0 <= test_frac, and train_frac + test_frac < 1")
    train_end = int(len(data) * train_frac)
    test_end = train_end + int(len(data) * test_frac)
    return list(data[:train_end]), list(data[test_end:]), list(data[train_end:test_end])


class InstructionDataset(Dataset[list[int]]):
    """Pre-tokenized prompt+response texts (book listing 7.4)."""

    def __init__(self, data: Sequence[InstructionEntry], tokenizer: TokenEncoder) -> None:
        self.data = list(data)
        self.encoded_texts = [tokenizer.encode(format_example(entry)) for entry in self.data]

    def __getitem__(self, index: int) -> list[int]:
        return self.encoded_texts[index]

    def __len__(self) -> int:
        return len(self.data)


def custom_collate_fn(
    batch: Sequence[Sequence[int]],
    pad_token_id: int = GPT2_EOS_ID,
    ignore_index: int = IGNORE_INDEX,
    allowed_max_length: int | None = None,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad a batch and build shifted, masked targets (book listing 7.5).

    For every sequence: append one ``<|endoftext|>``, pad to the longest sequence in
    the batch, take ``inputs = padded[:-1]`` and ``targets = padded[1:]``, then
    replace all *but the first* padding token in ``targets`` with ``ignore_index``.
    Keeping that first one teaches the model to emit ``<|endoftext|>`` when the
    response is complete; the rest are excluded from the loss.

    Args:
        batch: Token-id lists.
        pad_token_id: Padding / end-of-text id.
        ignore_index: Target value skipped by the loss.
        allowed_max_length: Truncate inputs and targets to this many tokens.
        device: Device for the returned tensors. Leave on CPU when using
            ``num_workers > 0`` and move batches in the training loop instead.

    Returns:
        ``(inputs, targets)`` of shape ``(batch, length)``.
    """
    if not batch:
        raise ValueError("Cannot collate an empty batch")
    if allowed_max_length is not None and allowed_max_length < 1:
        raise ValueError(f"allowed_max_length must be >= 1, got {allowed_max_length}")

    batch_max_length = max(len(item) + 1 for item in batch)
    inputs_lst, targets_lst = [], []
    for item in batch:
        new_item = [*item, pad_token_id]
        padded = new_item + [pad_token_id] * (batch_max_length - len(new_item))
        inputs = torch.tensor(padded[:-1], dtype=torch.long)
        targets = torch.tensor(padded[1:], dtype=torch.long)

        # ``targets`` is shifted left by one, so the appended end-of-text token sits at
        # index len(item) - 1 and pure padding starts at len(item). Masking by position
        # (the book searches for pad ids) also keeps any genuine <|endoftext|> tokens
        # inside the text from being masked.
        targets[len(item) :] = ignore_index

        if allowed_max_length is not None:
            inputs = inputs[:allowed_max_length]
            targets = targets[:allowed_max_length]
        inputs_lst.append(inputs)
        targets_lst.append(targets)

    return torch.stack(inputs_lst).to(device), torch.stack(targets_lst).to(device)


def create_instruction_dataloaders(
    train_data: Sequence[InstructionEntry],
    val_data: Sequence[InstructionEntry],
    test_data: Sequence[InstructionEntry],
    tokenizer: TokenEncoder,
    *,
    batch_size: int = 8,
    allowed_max_length: int = 1024,
    num_workers: int = 0,
    seed: int = 123,
) -> tuple[
    DataLoader[tuple[torch.Tensor, torch.Tensor]],
    DataLoader[tuple[torch.Tensor, torch.Tensor]],
    DataLoader[tuple[torch.Tensor, torch.Tensor]],
]:
    """Build train/val/test loaders (book listing 7.6).

    Batches are produced on the CPU; :func:`llm.training.calc_loss_batch` moves them
    to the training device.
    """
    collate = partial(custom_collate_fn, allowed_max_length=allowed_max_length)
    generator = torch.Generator().manual_seed(seed)

    def make(data: Sequence[InstructionEntry], train: bool) -> DataLoader[Any]:
        return DataLoader(
            InstructionDataset(data, tokenizer),
            batch_size=batch_size,
            collate_fn=collate,
            shuffle=train,
            drop_last=train,
            num_workers=num_workers,
            generator=generator if train else None,
        )

    return make(train_data, True), make(val_data, False), make(test_data, False)


def extract_response(generated_text: str, input_text: str) -> str:
    """Strip the prompt and the ``### Response:`` header from a generation (book 7.7)."""
    return generated_text[len(input_text) :].replace("### Response:", "").strip()


def generate_response(
    model: GPTModel,
    tokenizer: TokenEncoder,
    entry: Mapping[str, Any],
    device: torch.device | str,
    max_new_tokens: int = 256,
    eos_id: int = GPT2_EOS_ID,
) -> str:
    """Generate the model's response to one instruction (book section 7.7)."""
    input_text = format_input(entry)
    token_ids = generate(
        model,
        text_to_token_ids(input_text, tokenizer).to(device),
        max_new_tokens=max_new_tokens,
        context_size=model.cfg.context_length,
        eos_id=eos_id,
    )
    return extract_response(token_ids_to_text(token_ids, tokenizer), input_text)


# ---------------------------------------------------------------------------
# Evaluation with a larger local LLM via Ollama (book section 7.8)
# ---------------------------------------------------------------------------


def is_ollama_running(url: str = OLLAMA_CHAT_URL, timeout: float = 2.0) -> bool:
    """Return whether an Ollama server answers at ``url``'s host."""
    base = url.split("/api/")[0]
    try:
        return requests.get(base, timeout=timeout).ok
    except requests.RequestException:
        return False


def query_model(
    prompt: str,
    model: str = "llama3",
    url: str = OLLAMA_CHAT_URL,
    timeout: float = 120.0,
) -> str:
    """Send one chat prompt to Ollama and return the reply (book listing 7.10).

    Uses the book's deterministic options (seed 123, temperature 0, 2048 context).

    Raises:
        requests.RequestException: If Ollama is unreachable or returns an error.
    """
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "options": {"seed": 123, "temperature": 0, "num_ctx": 2048},
        "stream": False,
    }
    response = requests.post(url, json=payload, timeout=timeout)
    response.raise_for_status()
    return str(response.json()["message"]["content"])


def generate_model_scores(
    entries: Sequence[Mapping[str, Any]],
    json_key: str = "model_response",
    model: str = "llama3",
    url: str = OLLAMA_CHAT_URL,
) -> list[int]:
    """Score each entry's ``json_key`` response from 0-100 with an Ollama model (book 7.8).

    Replies that are not an integer are logged and skipped, as in the book.
    """
    scores: list[int] = []
    for entry in entries:
        prompt = (
            f"Given the input `{format_input(entry)}` "
            f"and correct output `{entry['output']}`, "
            f"score the model response `{entry[json_key]}`"
            " on a scale from 0 to 100, where 100 is the best score. "
            "Respond with the integer number only."
        )
        reply = query_model(prompt, model=model, url=url)
        try:
            scores.append(int(reply.strip()))
        except ValueError:
            logger.warning("Could not convert score: %r", reply)
    return scores
