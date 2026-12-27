"""Request and response models. Limits here are the API's input validation."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

MAX_TEXT_CHARS = 2000
MAX_GENERATE_TOKENS = 200
MAX_INSTRUCT_TOKENS = 256


class _Request(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _not_blank(value: str) -> str:
    if not value.strip():
        raise ValueError("must not be blank")
    return value


class TokenizeRequest(_Request):
    text: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)


class TokenOut(BaseModel):
    id: int
    piece: str


class TokenizeResponse(BaseModel):
    tokens: list[TokenOut]
    count: int


MIN_TEMPERATURE = 0.01


def _check_temperature(value: float) -> float:
    # Tiny positive temperatures overflow logits / T to inf and break sampling.
    if 0.0 < value < MIN_TEMPERATURE:
        raise ValueError(f"must be 0 (greedy) or at least {MIN_TEMPERATURE}")
    return value


class SamplingParams(_Request):
    temperature: float = Field(default=0.8, ge=0.0, le=2.0)
    top_k: int | None = Field(default=40, ge=1, le=200, strict=True)
    seed: int | None = Field(default=None, ge=0, le=2**32 - 1, strict=True)

    _check_temp = field_validator("temperature")(_check_temperature)


class GenerateRequest(SamplingParams):
    prompt: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)
    max_new_tokens: int = Field(default=50, ge=1, le=MAX_GENERATE_TOKENS, strict=True)
    # Same output either way; off shows how much slower uncached decoding is.
    use_kv_cache: bool = Field(default=True, strict=True)

    _check_prompt = field_validator("prompt")(_not_blank)


# -- glass-box inspection (pretrained GPT-2 124M) ------------------------------

# Keeps the attention matrix (tokens x tokens floats) to a reasonable JSON size.
MAX_INSPECT_TOKENS = 256
MAX_LENS_TOP_N = 10
MAX_NEIGHBORS = 50
GPT2_VOCAB_SIZE = 50257


class InspectRequest(_Request):
    """Text to inspect, given as ``prompt`` or as exact ``token_ids`` (one of the two).

    Pass ``token_ids`` for generated text: re-encoding decoded text does not always
    give back the tokens the model produced.
    """

    prompt: str | None = Field(default=None, min_length=1, max_length=MAX_TEXT_CHARS)
    token_ids: list[Annotated[int, Field(ge=0, lt=GPT2_VOCAB_SIZE, strict=True)]] | None = Field(
        default=None, min_length=1, max_length=MAX_INSPECT_TOKENS
    )

    @model_validator(mode="after")
    def _one_source(self) -> InspectRequest:
        if (self.prompt is None) == (self.token_ids is None):
            raise ValueError("give exactly one of 'prompt' or 'token_ids'")
        if self.prompt is not None:
            _not_blank(self.prompt)
        return self


class AttentionRequest(InspectRequest):
    layer: int | None = Field(default=None, ge=1, strict=True, description="1-based; default last")
    head: int | None = Field(
        default=None, ge=1, strict=True, description="1-based; default: average of all heads"
    )


class AttentionResponse(BaseModel):
    tokens: list[TokenOut]
    layer: int
    head: int | None
    num_layers: int
    num_heads: int
    weights: list[list[float]] = Field(
        description="weights[i][j]: attention from token i to token j (0 for j > i)"
    )


class LogitLensRequest(InspectRequest):
    layers: list[Annotated[int, Field(ge=1, strict=True)]] | None = Field(
        default=None,
        min_length=1,
        max_length=48,
        description="1-based blocks; default first, 1/3, 2/3 and last (1, 4, 8, 12 for 124M)",
    )
    top_n: int = Field(default=5, ge=1, le=MAX_LENS_TOP_N, strict=True)


class CandidateOut(BaseModel):
    id: int
    piece: str
    p: float


class LensPrediction(BaseModel):
    layer: int
    top: list[CandidateOut]


class LensPosition(BaseModel):
    position: int
    token: TokenOut
    layers: list[LensPrediction] = Field(description="next-token guesses after each layer")


class LogitLensResponse(BaseModel):
    layers: list[int]
    num_layers: int
    positions: list[LensPosition]


class NeighborsRequest(_Request):
    """A single token, as ``token_id`` or as ``text`` that encodes to exactly one token."""

    token_id: int | None = Field(default=None, ge=0, lt=GPT2_VOCAB_SIZE, strict=True)
    text: str | None = Field(default=None, min_length=1, max_length=100)
    k: int = Field(default=10, ge=1, le=MAX_NEIGHBORS, strict=True)

    @model_validator(mode="after")
    def _one_source(self) -> NeighborsRequest:
        if (self.text is None) == (self.token_id is None):
            raise ValueError("give exactly one of 'token_id' or 'text'")
        return self


class Neighbor(BaseModel):
    id: int
    piece: str
    similarity: float


class NeighborsResponse(BaseModel):
    token: TokenOut
    neighbors: list[Neighbor]


class InstructRequest(SamplingParams):
    instruction: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)
    input: str = Field(default="", max_length=MAX_TEXT_CHARS)
    max_new_tokens: int = Field(default=128, ge=1, le=MAX_INSTRUCT_TOKENS, strict=True)
    # The book evaluates the instruction model with greedy decoding.
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_k: int | None = Field(default=None, ge=1, le=200, strict=True)

    _check_instruction = field_validator("instruction")(_not_blank)


FinishReason = Literal["eos", "length"]


class InstructResponse(BaseModel):
    response: str
    prompt: str
    tokens: int
    finish_reason: FinishReason
    elapsed_ms: float


class ClassifyRequest(_Request):
    text: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)

    _check_text = field_validator("text")(_not_blank)


class ClassifyResponse(BaseModel):
    label: str
    confidence: float
    probabilities: dict[str, float]


class ModelInfo(BaseModel):
    name: str
    display_name: str
    kind: str
    loaded: bool
    parameters: int | None = None
    context_length: int | None = None
    error: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    models_loaded: list[str]
    device: str


class ErrorBody(BaseModel):
    code: str
    message: str
    details: list[Any] | None = None


class ErrorResponse(BaseModel):
    error: ErrorBody
