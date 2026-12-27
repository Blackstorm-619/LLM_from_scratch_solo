"""Request and response models. Limits here are the API's input validation."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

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

    _check_prompt = field_validator("prompt")(_not_blank)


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
