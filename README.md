# GPT-2 from scratch

GPT-2 built from the ground up in PyTorch, following Sebastian Raschka's
[*Build a Large Language Model (From Scratch)*](https://www.manning.com/books/build-a-large-language-model-from-scratch),
then served through a FastAPI backend and a React app that lets you look inside the model while it writes.

![The Playground: GPT-2 124M continues "Every effort moves you". Greedy and sampled outputs side by side, each token tinted by its probability, with the logit lens open on one token.](docs/screenshots/playground-dark.png)

The app has three demos, one for each model the book trains or loads:

- **Playground.** Pretrained GPT-2 124M continues your text. Tap or hover any token to see the five tokens it ranked highest, and how that ranking forms layer by layer (logit lens). You can also colour tokens by probability, compare sampling with greedy decoding, view attention maps, and replay the generation step by step while the KV cache grows.
- **Instruct.** GPT-2 355M, instruction fine-tuned in chapter 7. It shows the exact prompt template the model reads and which tokens count towards the loss, and can run the same prompt through base GPT-2 for comparison.
- **Spam Detector.** GPT-2 124M with a two-class head, fine-tuned in chapter 6.

## Results

Every number below comes from this code and these checkpoints, checked against the book.

| Model | Task | Metric | This repo | Book |
|---|---|---|---|---|
| GPT-2 124M, OpenAI weights (ch. 5) | Text generation, section 5.5 example | Output for seed 123, top-k 50, temperature 1.5 | Same 25 tokens | Printed output |
| GPT-2 124M + classification head (ch. 6) | SMS spam | Test accuracy | **95.67%** | 95.67% |
| GPT-2 355M, instruction fine-tuned (ch. 7) | Alpaca-style instructions | Judge score, 0–100, 110 test examples | **50.27** | ~50 |

- **The section 5.5 check runs live.** When the book's example finishes, the app shows "Matches the output printed in the book, token for token". `scripts/smoke.py` checks the same thing, with and without the KV cache.
- **The instruction score uses a different judge.** It follows the book's section 7.8 method, with `qwen2.5:7b-instruct` running locally in Ollama as the judge. The book's ~50 came from Llama 3 8B. Different judges grade differently, so the two numbers are close but not strictly comparable.
- **The KV cache (from the book's bonus material) makes generation about 3× faster on CPU.** The app measures this on your machine instead of quoting a fixed figure.

## Screenshots

| | |
|---|---|
| ![Instruct tab comparing the instruction-tuned 355M model, which answers in one line and stops, with base GPT-2, which repeats the input until the token limit.](docs/screenshots/instruct-compare-dark.png) | ![Instruct tab with the raw prompt shown: the Alpaca template, the response, the end-of-text token, and the padding that the loss ignores.](docs/screenshots/instruct-raw-prompt-light.png) |
| **Instruct, compare.** The fine-tuned model answers and stops; base GPT-2 never learned to end a response. | **Instruct, raw prompt.** What the model actually reads, and which tokens the training loss sees. |
| ![Spam Detector labelling the book's "cash prize" message as spam, 62.2% confident, matching the book's label.](docs/screenshots/spam-dark.png) | ![Playground in the light theme with the book's example output tinted by token probability.](docs/screenshots/playground-light.png) |
| **Spam Detector.** The book's section 6.8 example, with the same label as the book. | **Playground, light theme.** Heat shows how sure the model was of each token it picked. |

## How it fits together

```mermaid
flowchart TB
    subgraph learn["Learning record"]
        NB["01–07 chapter notebooks"]
    end
    pkg["<b>llm/</b> package (typed, tested)<br/>model + KV cache · generation · introspection<br/>tokenizer · weights · training · fine-tuning"]
    subgraph run["Entry points"]
        S["scripts/<br/>download, train, generate, smoke"]
        A["api/ (FastAPI)<br/>REST + streaming"]
    end
    W["web/ (React + Vite)<br/>Playground · Instruct · Spam"]
    CK[("checkpoints/<br/>GPT-2 weights,<br/>fine-tuned models")]

    NB -- "imports" --> pkg
    S --> pkg
    A --> pkg
    S -- "writes" --> CK
    A -- "loads" --> CK
    W -- "/api, server-sent events" --> A
```

Each generated token streams to the browser with its top-5 alternatives, so the app can show heat and the token popover without extra requests:

```mermaid
sequenceDiagram
    participant B as Browser
    participant A as FastAPI
    participant M as GPT-2
    B->>A: POST /api/generate/stream (prompt, temperature, top-k, seed)
    A->>M: encode prompt, fill KV cache
    A-->>B: event: start (prompt tokens, KV cache on/off)
    loop each new token
        M->>A: next-token logits
        A-->>B: event: token (text, probability, top-5)
    end
    A-->>B: event: done (finish reason, tokens/s)
    B->>A: POST /api/logit-lens · /api/attention (on demand)
```

## Run it locally

You need Python 3.11+ and Node 24. A GPU helps for training but isn't needed to run the demos.

**1. Install the package and the web app**

```bash
pip install -e ".[api,train]"
cd web && npm ci && cd ..
```

**2. Get the models**

The demos read their models from `checkpoints/`, which isn't in the repository.

```bash
# GPT-2 124M from Hugging Face, SHA-256 verified -> checkpoints/gpt2/124M/model.safetensors
python scripts/download_weights.py

# Chapter 6: spam classifier (downloads the SMS Spam Collection; runs on CPU, faster on a GPU)
python scripts/train_classifier.py          # -> checkpoints/llm_checkpoints/spam_classifier.pt

# Chapter 7: instruction fine-tune of GPT-2 355M (needs a GPU, e.g. Colab)
python scripts/download_weights.py --size 355M
python scripts/train_instruct.py            # -> checkpoints/llm_checkpoints/gpt2-355M-sft.pt
```

The API serves whichever models it finds. If a checkpoint is missing, its tab says so and the other tabs still work. To keep checkpoints somewhere else, set `LLM_MODEL_DIR`, or set a single path with `LLM_CLASSIFIER_CHECKPOINT` or `LLM_INSTRUCT_CHECKPOINT`.

**3. Start the API and the app**

```bash
python -m api                 # http://127.0.0.1:8000, API docs at /docs
cd web && npm run dev         # http://localhost:5173
```

**Generate from the command line instead**

```bash
python scripts/generate.py "Every effort moves you" --top-k 50 --temperature 1.5 --seed 123
python scripts/generate.py "Every effort moves you" --max-new-tokens 200 --benchmark   # KV cache speedup
```

## Repository layout

| Path | What's there |
|---|---|
| `01_tokenization/` … `07_finetuning_instructions/` | The chapter notebooks, kept as the learning record |
| `llm/` | The model and training code as a typed package: tokenizer, attention with KV cache, GPT-2, weight loading, generation, fine-tuning, introspection |
| `api/` | FastAPI server: `/api/generate/stream`, `/api/instruct`, `/api/classify`, `/api/tokenize`, `/api/attention`, `/api/logit-lens`, `/api/embeddings/neighbors` |
| `web/` | React + TypeScript app (Vite) |
| `scripts/` | Weight download, training, command-line generation, smoke test |
| `tests/` | pytest suite, plus a JSON fixture shared with the web tests so the Python and TypeScript sides agree on the API contract |

## Tests

```bash
ruff check . && ruff format --check .
mypy
pytest -m "not slow"          # tiny random models, no downloads
cd web && npm run typecheck && npm test && npm run build
```

CI runs all of the above on every push. It uses tiny random models, so it can't tell whether the real checkpoints still behave. For that, `scripts/smoke.py` checks a running API against the book's published results: section 5.5 token for token, the chapter 6 labels, and the chapter 7 responses.

```bash
python -m api               # in one terminal
python scripts/smoke.py     # in another
```

## Limitations

- **The instruction model is small.** GPT-2 355M follows simple instructions but fails some, for example rewriting a sentence in the passive voice.
- **The API runs one generation at a time per model.** Extra requests wait, then get a 503. That suits one person exploring locally, not heavy traffic.
- **Speed depends on your machine.** On a laptop CPU, expect roughly 4–12 tokens per second.

## Credits and license

Written while working through Sebastian Raschka's
[*Build a Large Language Model (From Scratch)*](https://www.manning.com/books/build-a-large-language-model-from-scratch)
(Manning, 2024). Parts are derived from the book's [companion code](https://github.com/rasbt/LLMs-from-scratch) (Apache 2.0).

- GPT-2 weights: OpenAI, MIT License.
- SMS Spam Collection: Almeida and Gómez Hidalgo, UCI Machine Learning Repository, CC BY 4.0.

This project is licensed under Apache 2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE).
