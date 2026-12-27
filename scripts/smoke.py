"""Smoke-test a running API with the real weights against the book's published results.

CI runs on tiny random models, so it can't tell whether the real checkpoints still
load and behave. Run this after changing model, generation or checkpoint code:

    python -m api                       # in one terminal
    python scripts/smoke.py             # in another; exit code 1 if any check fails
    python scripts/smoke.py --url http://127.0.0.1:8000

Checks:
- all three models are loaded and report their metrics,
- book section 5.5 is reproduced token for token, with and without the KV cache,
- the 355M instruction model gives the responses recorded in the chapter 7 evaluation,
- the book's section 6.8 spam and not-spam examples get the book's labels,
- the glass-box endpoints are consistent with the model's own next-token choice.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable, Iterator
from typing import Any

import requests

BOOK_PROMPT = "Every effort moves you"
# Book section 5.5: seed 123, top-k 50, temperature 1.5, 25 new tokens.
BOOK_CONTINUATION = (
    " toward finding an ideal new way to practice something!"
    "\n\nWhat makes us want to be on top of that?"
)

# Chapter 7 test-set entries and the greedy responses this repo's 355M model gave in
# its evaluation run (data/instruction-data-with-response-355M.json).
INSTRUCT_CASES = [
    (
        "Rewrite the sentence using a simile.",
        "The car is very fast.",
        "The car is as fast as a cheetah.",
    ),
    (
        "Name the author of 'Pride and Prejudice'.",
        "",
        "The author of 'Pride and Prejudice' is Jane Austen.",
    ),
    (
        'Transform the following sentence into a question using "could."',
        "You can help me tomorrow.",
        "Could you help me tomorrow?",
    ),
]

SPAM_CASES = [
    (
        "You are a winner you have been specially selected to receive $1000 cash or a $2000 award.",
        "spam",
    ),
    ("Hey, just wanted to check if we're still on for dinner tonight? Let me know!", "not spam"),
]


class Smoke:
    def __init__(self, url: str, timeout: float) -> None:
        self.url = url.rstrip("/")
        self.timeout = timeout
        self.failures = 0

    def get(self, path: str) -> Any:
        response = requests.get(self.url + path, timeout=self.timeout)
        response.raise_for_status()
        return response.json()

    def post(self, path: str, body: dict[str, Any]) -> Any:
        response = requests.post(self.url + path, json=body, timeout=self.timeout)
        response.raise_for_status()
        return response.json()

    def stream(self, path: str, body: dict[str, Any]) -> Iterator[tuple[str, Any]]:
        with requests.post(self.url + path, json=body, stream=True, timeout=self.timeout) as r:
            r.raise_for_status()
            event = "message"
            for raw in r.iter_lines():
                line = raw.decode("utf-8")  # SSE is always UTF-8
                if line.startswith("event:"):
                    event = line[6:].strip()
                elif line.startswith("data:"):
                    yield event, json.loads(line[5:])

    def generate(self, body: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        text, done = [], {}
        for event, data in self.stream("/api/generate/stream", body):
            if event == "token":
                text.append(data["token"])
            elif event == "done":
                done = data
            elif event == "error":
                raise RuntimeError(data)
        return "".join(text), done

    def check(self, name: str, fn: Callable[[], str | None]) -> None:
        start = time.perf_counter()
        try:
            problem = fn()
        except Exception as exc:
            problem = f"{type(exc).__name__}: {exc}"
        elapsed = time.perf_counter() - start
        status = "ok  " if problem is None else "FAIL"
        detail = "" if problem is None else f"\n     {problem}"
        print(f"{status} {name} ({elapsed:.1f}s){detail}")
        if problem is not None:
            self.failures += 1


def run(smoke: Smoke) -> None:
    def health() -> str | None:
        loaded = set(smoke.get("/api/health")["models_loaded"])
        missing = {"base", "instruct", "classifier"} - loaded
        return f"models not loaded: {sorted(missing)}" if missing else None

    def metrics() -> str | None:
        models = {m["name"]: m for m in smoke.get("/api/models")}
        accuracy = models["classifier"]["metadata"].get("metrics", {}).get("test_accuracy")
        # Deliberately strict: the checkpoint was trained with the book's seed and
        # matches its 95.67%. A retrained classifier should update this figure.
        if accuracy is None or abs(accuracy - 0.9567) > 0.0005:
            return f"classifier test accuracy {accuracy}, expected 0.9567 (book)"
        if "ollama_score" not in models["instruct"]["metadata"].get("eval", {}):
            return "instruct model has no evaluation score (missing .eval.json sidecar?)"
        return None

    def book(cache: bool) -> Callable[[], str | None]:
        def check() -> str | None:
            text, done = smoke.generate(
                {
                    "prompt": BOOK_PROMPT,
                    "max_new_tokens": 25,
                    "temperature": 1.5,
                    "top_k": 50,
                    "seed": 123,
                    "use_kv_cache": cache,
                }
            )
            if text.rstrip() != BOOK_CONTINUATION:
                return f"got {text!r}"
            return None if done.get("tokens") == 25 else f"done event: {done}"

        return check

    def instruct() -> str | None:
        for instruction, input_text, expected in INSTRUCT_CASES:
            body = {"instruction": instruction, "input": input_text}
            got = smoke.post("/api/instruct", body)["response"]
            if got.strip() != expected:
                return f"{instruction!r}: got {got!r}, recorded {expected!r}"
        return None

    def classify() -> str | None:
        for text, label in SPAM_CASES:
            got = smoke.post("/api/classify", {"text": text})["label"]
            if got != label:
                return f"{text[:40]!r}...: got {got!r}, book says {label!r}"
        return None

    def glass_box() -> str | None:
        greedy, _ = smoke.generate({"prompt": BOOK_PROMPT, "max_new_tokens": 1, "temperature": 0})
        lens = smoke.post("/api/logit-lens", {"prompt": BOOK_PROMPT, "layers": [1, 4, 8, 12]})
        if lens["layers"] != [1, 4, 8, 12]:
            return f"lens returned layers {lens['layers']}"
        last = lens["positions"][-1]["layers"][-1]["top"][0]["piece"]
        if last != greedy:
            return f"lens layer 12 top-1 {last!r} != greedy next token {greedy!r}"
        attention = smoke.post("/api/attention", {"prompt": BOOK_PROMPT, "layer": 12})
        for i, row in enumerate(attention["weights"]):
            if any(w != 0 for w in row[i + 1 :]) or abs(sum(row) - 1) > 1e-3:
                return f"attention row {i} is not causal or doesn't sum to 1: {row}"
        neighbors = smoke.post("/api/embeddings/neighbors", {"text": " toward", "k": 8})
        pieces = [n["piece"] for n in neighbors["neighbors"]]
        return None if " towards" in pieces else f"neighbours of ' toward': {pieces}"

    smoke.check("health: base, instruct and classifier loaded", health)
    smoke.check("models: classifier 95.67% test accuracy, instruct eval score", metrics)
    smoke.check("book 5.5 reproduced with KV cache", book(True))
    smoke.check("book 5.5 reproduced without KV cache", book(False))
    smoke.check("instruct: responses match the chapter 7 evaluation run", instruct)
    smoke.check("classify: book 6.8 examples get the book's labels", classify)
    smoke.check("glass box: lens, attention and neighbours agree with the model", glass_box)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--timeout", type=float, default=120.0, help="seconds per request")
    args = parser.parse_args(argv)

    smoke = Smoke(args.url, args.timeout)
    try:
        smoke.get("/api/health")
    except requests.RequestException as exc:
        print(f"Can't reach the API at {args.url} ({exc}). Start it with: python -m api")
        return 2
    run(smoke)
    print("all checks passed" if smoke.failures == 0 else f"{smoke.failures} check(s) failed")
    return 0 if smoke.failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
