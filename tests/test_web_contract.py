"""Contract between the Python package and the web frontend.

The frontend re-implements two pieces of Python for instant feedback without a
round trip: the chapter 7 Alpaca prompt (web/src/lib/alpaca.ts, for the raw prompt
view) and the next-token sampling rule (web/src/lib/sampling.ts, for the live
probability preview). Both sides test against ``tests/fixtures/web_contract.json``:
this file checks that the fixture matches the Python code, and the Vitest suite
checks that the TypeScript matches the fixture.

After changing the Python side on purpose, regenerate the fixture with::

    python tests/test_web_contract.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

FIXTURE = Path(__file__).parent / "fixtures" / "web_contract.json"

# Mirrors web/src/lib/sampling.ts BOOK_VOCAB / BOOK_LOGITS (book section 5.3.1).
BOOK_LOGITS = [4.51, 0.89, -1.90, 6.75, 1.63, -1.62, -1.89, 6.28, 1.79]

PROMPT_CASES: list[dict[str, str]] = [
    {"instruction": "Rewrite the sentence using a simile.", "input": "The car is very fast."},
    {"instruction": "Name the author of 'Pride and Prejudice'.", "input": ""},
    # Python's `if entry.get("input")` keeps any non-empty string, even blank or "0".
    {"instruction": "Echo the input.", "input": "   "},
    {"instruction": "Echo the input.", "input": "0"},
    {"instruction": "Line one.\nLine two.", "input": "Übersetze: café → 😀"},
]

SAMPLING_CASES: list[dict[str, Any]] = [
    {"temperature": 1.0, "top_k": None},
    {"temperature": 0.1, "top_k": None},  # book: sharper
    {"temperature": 5.0, "top_k": None},  # book: flatter
    {"temperature": 1.5, "top_k": 3},
    {"temperature": 1.0, "top_k": 1},
    {"temperature": 0.0, "top_k": None},  # greedy
]


def build_contract() -> dict[str, Any]:
    from api.inference import instruct_prompt
    from llm.generation import _sample_next

    prompts = [
        {**case, "prompt": instruct_prompt(case["instruction"], case["input"])}
        for case in PROMPT_CASES
    ]

    logits = torch.tensor([BOOK_LOGITS], dtype=torch.float64)
    sampling = []
    for case in SAMPLING_CASES:
        idx, probs = _sample_next(logits.clone(), case["temperature"], case["top_k"], None)
        entry: dict[str, Any] = {**case, "argmax": int(torch.argmax(probs[0]).item())}
        if case["temperature"] > 0:
            entry["probs"] = [round(p, 12) for p in probs[0].tolist()]
        else:
            # Greedy: Python reports the model's softmax, the preview puts all mass on
            # the pick. What both must agree on is the token chosen.
            entry["chosen"] = int(idx.item())
        sampling.append(entry)
    return {"book_logits": BOOK_LOGITS, "instruct_prompts": prompts, "sampling": sampling}


STALE = "tests/fixtures/web_contract.json is stale: run python tests/test_web_contract.py"


def test_fixture_matches_python() -> None:
    expected = build_contract()
    actual = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert actual["book_logits"] == expected["book_logits"], STALE
    assert actual["instruct_prompts"] == expected["instruct_prompts"], STALE
    assert len(actual["sampling"]) == len(expected["sampling"]), STALE
    for got, want in zip(actual["sampling"], expected["sampling"], strict=True):
        # Probabilities with a tolerance: another torch build may differ in the last bit.
        assert {k: v for k, v in got.items() if k != "probs"} == {
            k: v for k, v in want.items() if k != "probs"
        }, STALE
        assert got.get("probs") == pytest.approx(want.get("probs"), abs=1e-10), STALE


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    text = json.dumps(build_contract(), indent=2, ensure_ascii=False) + "\n"
    FIXTURE.write_text(text, encoding="utf-8")
    print(f"wrote {FIXTURE}")
