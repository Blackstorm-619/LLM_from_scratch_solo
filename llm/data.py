"""Next-token-prediction dataset and data loader (book chapter 2.6)."""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader, Dataset

from llm.tokenizer import TokenEncoder, encode_text, get_gpt2_tokenizer


class GPTDatasetV1(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Sliding-window input/target pairs over a single text (book listing 2.5).

    Each sample is ``(input_ids, target_ids)`` where ``target_ids`` is ``input_ids``
    shifted one token to the right.

    Args:
        txt: Raw training text.
        tokenizer: Tokenizer used to encode ``txt``.
        max_length: Tokens per sample (usually the model's context length).
        stride: Step between consecutive windows; ``stride == max_length`` gives
            non-overlapping windows.

    Raises:
        ValueError: If ``max_length``/``stride`` are not positive, or the text is too
            short to produce a single sample.
    """

    def __init__(self, txt: str, tokenizer: TokenEncoder, max_length: int, stride: int) -> None:
        if max_length < 1 or stride < 1:
            raise ValueError(f"max_length and stride must be >= 1 (got {max_length}, {stride})")
        token_ids = encode_text(tokenizer, txt)
        if len(token_ids) <= max_length:
            raise ValueError(
                f"Text has {len(token_ids)} tokens; need more than max_length={max_length} "
                "to build one input/target pair"
            )
        self.input_ids: list[torch.Tensor] = []
        self.target_ids: list[torch.Tensor] = []
        for i in range(0, len(token_ids) - max_length, stride):
            self.input_ids.append(torch.tensor(token_ids[i : i + max_length]))
            self.target_ids.append(torch.tensor(token_ids[i + 1 : i + max_length + 1]))

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.input_ids[idx], self.target_ids[idx]


def create_dataloader_v1(
    txt: str,
    batch_size: int = 4,
    max_length: int = 256,
    stride: int = 128,
    shuffle: bool = True,
    drop_last: bool = True,
    num_workers: int = 0,
    *,
    tokenizer: TokenEncoder | None = None,
) -> DataLoader[tuple[torch.Tensor, torch.Tensor]]:
    """Build a :class:`GPTDatasetV1` data loader (book listing 2.6).

    Uses the GPT-2 BPE tokenizer unless ``tokenizer`` is given.
    """
    dataset = GPTDatasetV1(txt, tokenizer or get_gpt2_tokenizer(), max_length, stride)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
    )
