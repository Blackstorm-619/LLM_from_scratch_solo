# LLM_from_scratch
### using raschka book

## Results

| Model | Task | Metric | Result | Book reference |
|---|---|---|---|---|
| GPT-2 124M + classification head (ch. 6) | SMS spam | Test accuracy | 95.67% | 95.67% |
| GPT-2 355M instruction fine-tuned (ch. 7) | Alpaca-style instructions | Ollama judge score (0-100, 110 test examples) | **50.27** | ~50 |

The instruction-following score follows the book's section 7.8 method, with
**`qwen2.5:7b-instruct`** as the judge model, run locally with Ollama. Raschka's
reference of about 50 used **Llama 3 8B** as the judge. Different judges grade
differently, so the two numbers are close but not strictly comparable.

