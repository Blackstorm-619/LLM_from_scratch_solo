"""Chapter 7: prompt formatting, collation/masking, loaders and response extraction."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from llm.instruction import (
    IGNORE_INDEX,
    InstructionEntry,
    create_instruction_dataloaders,
    custom_collate_fn,
    download_and_load_file,
    extract_response,
    format_example,
    format_input,
    generate_response,
    split_instruction_data,
)
from llm.model import GPTModel
from llm.tokenizer import get_gpt2_tokenizer
from llm.training import calc_loss_batch

ENTRY: InstructionEntry = {
    "instruction": "Identify the correct spelling of the following word.",
    "input": "Ocassion",
    "output": "The correct spelling is 'Occasion.'",
}
NO_INPUT: InstructionEntry = {
    "instruction": "What is an antonym of 'complicated'?",
    "input": "",
    "output": "An antonym of 'complicated' is 'simple'.",
}


class TestFormatting:
    def test_format_input_matches_book(self) -> None:
        assert format_input(ENTRY) == (
            "Below is an instruction that describes a task. Write a response that "
            "appropriately completes the request.\n\n"
            "### Instruction:\nIdentify the correct spelling of the following word.\n\n"
            "### Input:\nOcassion"
        )

    def test_empty_input_section_is_omitted(self) -> None:
        assert "### Input" not in format_input(NO_INPUT)

    def test_format_example_appends_response(self) -> None:
        assert format_example(ENTRY).endswith(
            "\n\n### Response:\nThe correct spelling is 'Occasion.'"
        )

    def test_extract_response(self) -> None:
        prompt = format_input(ENTRY)
        generated = prompt + "\n\n### Response:\n  The correct spelling is 'Occasion.'  "
        assert extract_response(generated, prompt) == "The correct spelling is 'Occasion.'"


class TestCollate:
    BATCH = ([0, 1, 2, 3, 4], [5, 6], [7, 8, 9])

    def test_matches_book_example(self) -> None:
        """Expected tensors printed in book section 7.3."""
        inputs, targets = custom_collate_fn(self.BATCH)
        assert inputs.tolist() == [
            [0, 1, 2, 3, 4],
            [5, 6, 50256, 50256, 50256],
            [7, 8, 9, 50256, 50256],
        ]
        assert targets.tolist() == [
            [1, 2, 3, 4, 50256],
            [6, 50256, -100, -100, -100],
            [8, 9, 50256, -100, -100],
        ]

    def test_truncates_to_allowed_max_length(self) -> None:
        inputs, targets = custom_collate_fn(self.BATCH, allowed_max_length=3)
        assert inputs.shape == targets.shape == (3, 3)
        assert targets[1].tolist() == [6, 50256, IGNORE_INDEX]

    def test_genuine_endoftext_in_text_is_not_masked(self) -> None:
        _, targets = custom_collate_fn([[1, 50256, 2], [3]])
        assert targets[0].tolist() == [50256, 2, 50256]

    def test_masked_targets_do_not_contribute_to_loss(self, tiny_model: GPTModel) -> None:
        inputs, targets = custom_collate_fn([[1, 2, 3, 4, 5, 6], [7]])
        loss = calc_loss_batch(inputs, targets, tiny_model, "cpu")
        logits = tiny_model(inputs)
        keep = targets != IGNORE_INDEX
        manual = torch.nn.functional.cross_entropy(logits[keep], targets[keep])
        assert loss.item() == pytest.approx(manual.item(), rel=1e-5)

    def test_rejects_empty_batch(self) -> None:
        with pytest.raises(ValueError, match="empty"):
            custom_collate_fn([])


class TestDataPipeline:
    def test_split_follows_book_proportions(self) -> None:
        data = [ENTRY] * 100
        train, val, test = split_instruction_data(data)
        assert (len(train), len(val), len(test)) == (85, 5, 10)

    def test_split_rejects_bad_fractions(self) -> None:
        with pytest.raises(ValueError):
            split_instruction_data([ENTRY], train_frac=0.9, test_frac=0.2)

    def test_loaders_yield_padded_batches(self) -> None:
        data = [ENTRY, NO_INPUT] * 6
        train, val, test = create_instruction_dataloaders(
            data, data[:3], data[:3], get_gpt2_tokenizer(), batch_size=4, allowed_max_length=40
        )
        inputs, targets = next(iter(train))
        assert inputs.shape == targets.shape
        assert inputs.shape[0] == 4 and inputs.shape[1] <= 40
        assert len(train) == 3  # drop_last on 12 examples
        assert len(val) == len(test) == 1

    def test_load_file_validates_entries(self, tmp_path: Path) -> None:
        good = tmp_path / "data.json"
        good.write_text(json.dumps([ENTRY]), encoding="utf-8")
        assert download_and_load_file(good) == [ENTRY]

        bad = tmp_path / "bad.json"
        bad.write_text(json.dumps([{"instruction": "x"}]), encoding="utf-8")
        with pytest.raises(ValueError, match="input"):
            download_and_load_file(bad)


def test_generate_response_returns_text_only(tiny_model: GPTModel) -> None:
    big = GPTModel(tiny_model.cfg.with_overrides(context_length=128))
    response = generate_response(big, get_gpt2_tokenizer(), ENTRY, "cpu", max_new_tokens=5)
    assert isinstance(response, str)
    assert "### Instruction" not in response
