"""FastAPI app: tokenization, streaming generation, instruction following, spam classification.

All routes live under ``/api``. Errors share one JSON shape::

    {"error": {"code": "...", "message": "...", "details": [...] | null}}
"""

from __future__ import annotations

import json
import logging
import math
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from typing import Any

from fastapi import APIRouter, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import Receive, Scope, Send

from api.inference import (
    Candidate,
    PlainTextEncoder,
    TokenEvent,
    attention,
    classify,
    instruct_prompt,
    lens,
    neighbors,
    token_events,
    tokenize,
)
from api.locking import acquire, run_with_lock
from api.registry import (
    DISPLAY_NAMES,
    ROLES,
    LoadedModel,
    ModelBusyError,
    ModelRegistry,
    ModelUnavailableError,
    load_registry,
)
from api.schemas import (
    MAX_INSPECT_TOKENS,
    AttentionRequest,
    AttentionResponse,
    CandidateOut,
    ClassifyRequest,
    ClassifyResponse,
    ErrorResponse,
    GenerateRequest,
    HealthResponse,
    InspectRequest,
    InstructRequest,
    InstructResponse,
    LensPosition,
    LensPrediction,
    LogitLensRequest,
    LogitLensResponse,
    ModelInfo,
    Neighbor,
    NeighborsRequest,
    NeighborsResponse,
    SamplingParams,
    TokenizeRequest,
    TokenizeResponse,
    TokenOut,
)
from api.settings import Settings
from api.streaming import BackgroundStream
from llm.classification import SPAM_LABELS
from llm.introspection import default_lens_layers
from llm.model import count_parameters

logger = logging.getLogger(__name__)

ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    422: {"model": ErrorResponse, "description": "Invalid request"},
    503: {"model": ErrorResponse, "description": "Model not loaded or busy"},
}


class _StoppableStreamingResponse(StreamingResponse):
    """A StreamingResponse that runs ``on_close`` however the response ends.

    The body generator's own ``finally`` only runs once Starlette starts iterating
    it. A client that disconnects before then would otherwise leave the worker
    decoding and holding the model lock.
    """

    def __init__(
        self, content: AsyncIterator[str], on_close: Callable[[], None], **kwargs: Any
    ) -> None:
        super().__init__(content, **kwargs)
        self._on_close = on_close

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._on_close()


class PromptTooLongError(Exception):
    def __init__(self, tokens: int, limit: int, what: str = "the model's context") -> None:
        super().__init__(f"prompt has {tokens} tokens, limit {limit}")
        self.tokens = tokens
        self.limit = limit
        self.what = what


class InvalidParameterError(Exception):
    """A request value that is valid on its own but not for the loaded model."""


def _error(
    status: int,
    code: str,
    message: str,
    details: list[Any] | None = None,
    headers: Mapping[str, str] | None = None,
) -> JSONResponse:
    body = {"error": {"code": code, "message": message, "details": details}}
    return JSONResponse(status_code=status, content=body, headers=headers)


def _json_safe(value: Any) -> Any:
    """Keep only JSON-native data, so arbitrary checkpoint metadata can't break /models."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items() if _is_jsonable(v)}
    if isinstance(value, list | tuple):
        return [_json_safe(v) for v in value if _is_jsonable(v)]
    return value


def _is_jsonable(value: Any) -> bool:
    if isinstance(value, float):
        return math.isfinite(value)  # NaN/inf are not valid JSON
    return value is None or isinstance(value, str | int | bool | dict | list | tuple)


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _token_payload(event: TokenEvent) -> dict[str, Any]:
    return {
        "id": event.id,
        "token": event.text,
        "p": event.p,
        "top5": [{"id": c.id, "piece": c.piece, "p": c.p} for c in event.top],
    }


def create_app(settings: Settings | None = None, registry: ModelRegistry | None = None) -> FastAPI:
    """Build the app. Pass ``registry`` to skip loading models from disk (tests)."""
    settings = settings or Settings()
    encoder = PlainTextEncoder()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if app.state.registry is None:
            app.state.registry = await run_in_threadpool(load_registry, settings)
        yield

    app = FastAPI(
        title="LLM from Scratch API",
        version="0.1.0",
        summary="GPT-2 built from scratch (Raschka): generation, instructions, classification",
        lifespan=lifespan,
    )
    app.state.registry = registry

    @app.middleware("http")
    async def limit_body_size(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        if "chunked" in request.headers.get("transfer-encoding", "").lower():
            return _error(411, "length_required", "Chunked request bodies are not accepted")
        length = request.headers.get("content-length")
        if length is not None:
            if not length.isdigit():
                return _error(400, "bad_request", "Invalid Content-Length header")
            if int(length) > settings.max_body_bytes:
                return _error(413, "payload_too_large", "Request body is too large")
        return await call_next(request)

    # Added last so it is the outermost middleware: early error responses (413/411)
    # still carry CORS headers, so the browser can read them.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    # -- error handlers -------------------------------------------------------

    @app.exception_handler(RequestValidationError)
    async def on_validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        details = [
            {"loc": list(err.get("loc", ())), "msg": err.get("msg", ""), "type": err.get("type")}
            for err in exc.errors()
        ]
        return _error(422, "validation_error", "Invalid request", details)

    @app.exception_handler(PromptTooLongError)
    async def on_prompt_too_long(_: Request, exc: PromptTooLongError) -> JSONResponse:
        return _error(
            422,
            "prompt_too_long",
            f"Prompt is {exc.tokens} tokens; {exc.what} is {exc.limit} tokens",
        )

    @app.exception_handler(InvalidParameterError)
    async def on_invalid_parameter(_: Request, exc: InvalidParameterError) -> JSONResponse:
        return _error(422, "invalid_parameter", str(exc))

    @app.exception_handler(ModelUnavailableError)
    async def on_unavailable(_: Request, exc: ModelUnavailableError) -> JSONResponse:
        return _error(503, "model_unavailable", f"The '{exc.role}' model is not loaded")

    @app.exception_handler(ModelBusyError)
    async def on_busy(_: Request, exc: ModelBusyError) -> JSONResponse:
        return _error(
            503, "model_busy", "The model is busy, try again shortly", headers={"Retry-After": "5"}
        )

    @app.exception_handler(StarletteHTTPException)
    async def on_http_error(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = {404: "not_found", 405: "method_not_allowed"}.get(exc.status_code, "http_error")
        return _error(exc.status_code, code, str(exc.detail), headers=exc.headers)

    @app.exception_handler(Exception)
    async def on_unexpected(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error", exc_info=exc)
        return _error(500, "internal_error", "Internal server error")

    # -- helpers --------------------------------------------------------------

    def check_prompt_length(handle: LoadedModel, prompt_ids: list[int]) -> None:
        # Longer prompts would be silently cut from the front (losing e.g. the
        # instruction header), so reject them instead.
        limit = handle.model.cfg.context_length
        if len(prompt_ids) > limit:
            raise PromptTooLongError(len(prompt_ids), limit)

    def get_registry(request: Request) -> ModelRegistry:
        reg: ModelRegistry | None = request.app.state.registry
        if reg is None:  # only possible if the lifespan did not run
            raise ModelUnavailableError("all")
        return reg

    async def stream_response(
        reg: ModelRegistry,
        handle: LoadedModel,
        prompt_ids: list[int],
        params: SamplingParams,
        max_new_tokens: int,
        use_kv_cache: bool = True,
    ) -> StreamingResponse:
        check_prompt_length(handle, prompt_ids)
        # Take the lock before answering, so a busy model gives a real 503 status. The
        # worker thread releases it when generation ends or is stopped.
        if not await acquire(handle.lock, settings.lock_timeout_s):
            raise ModelBusyError(handle.role)
        try:
            events = BackgroundStream(
                lambda: token_events(
                    handle.model,
                    encoder,
                    prompt_ids,
                    max_new_tokens=max_new_tokens,
                    temperature=params.temperature,
                    top_k=params.top_k,
                    seed=params.seed,
                    device=reg.device,
                    use_kv_cache=use_kv_cache,
                ),
                on_exit=handle.lock.release,
            )
        except BaseException:
            handle.lock.release()
            raise

        async def body() -> AsyncIterator[str]:
            # The outer finally covers every exit, including a disconnect at the very
            # first yield, so an abandoned stream stops decoding and frees the model.
            try:
                yield _sse(
                    "start",
                    {
                        "model": handle.role,
                        "prompt_tokens": len(prompt_ids),
                        "kv_cache": use_kv_cache,
                    },
                )
                start = time.perf_counter()
                count = 0
                try:
                    async for event in events:
                        count += 1
                        yield _sse("token", _token_payload(event))
                except Exception:
                    logger.exception("Generation failed")
                    yield _sse(
                        "error", {"code": "generation_failed", "message": "Generation failed"}
                    )
                    return
                elapsed = time.perf_counter() - start
                yield _sse(
                    "done",
                    {
                        "tokens": count,
                        "finish_reason": "length" if count >= max_new_tokens else "eos",
                        "elapsed_ms": round(elapsed * 1000, 1),
                        "tokens_per_s": round(count / elapsed, 2) if elapsed > 0 else None,
                    },
                )
            finally:
                events.stop()

        return _StoppableStreamingResponse(
            body(),
            on_close=events.stop,
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    def inspect_ids(handle: LoadedModel, req: InspectRequest) -> list[int]:
        ids = req.token_ids if req.token_ids is not None else encoder.encode(req.prompt or "")
        limit = min(MAX_INSPECT_TOKENS, handle.model.cfg.context_length)
        if len(ids) > limit:
            raise PromptTooLongError(len(ids), limit, "the inspection limit")
        return ids

    def tokens_out(ids: list[int]) -> list[TokenOut]:
        return [TokenOut(id=i, piece=encoder.decode([i])) for i in ids]

    def candidate_out(c: Candidate) -> CandidateOut:
        return CandidateOut(id=c.id, piece=c.piece, p=c.p)

    # -- routes ---------------------------------------------------------------

    router = APIRouter(prefix="/api", responses=ERROR_RESPONSES)

    @router.get("/health")
    async def health(request: Request) -> HealthResponse:
        reg = get_registry(request)
        loaded: list[str] = [role for role in ROLES if role in reg.models]
        return HealthResponse(
            status="ok" if len(loaded) == len(ROLES) else "degraded",
            models_loaded=loaded,
            device=str(reg.device),
        )

    @router.get("/models")
    async def models(request: Request) -> list[ModelInfo]:
        reg = get_registry(request)
        infos = []
        for role in ROLES:
            handle = reg.models.get(role)
            info = ModelInfo(
                name=role, display_name=DISPLAY_NAMES[role], kind=role, loaded=bool(handle)
            )
            if handle is None:
                info.error = reg.errors.get(role, "not configured")
            else:
                info.parameters = count_parameters(handle.model)
                info.context_length = handle.model.cfg.context_length
                info.metadata = _json_safe(handle.metadata)
            infos.append(info)
        return infos

    @router.post("/tokenize")
    async def tokenize_text(req: TokenizeRequest) -> TokenizeResponse:
        tokens = [TokenOut(id=i, piece=p) for i, p in tokenize(encoder, req.text)]
        return TokenizeResponse(tokens=tokens, count=len(tokens))

    @router.post(
        "/generate/stream",
        response_class=StreamingResponse,
        responses={200: {"content": {"text/event-stream": {}}}},
    )
    async def generate_stream(req: GenerateRequest, request: Request) -> StreamingResponse:
        """Stream a continuation from pretrained GPT-2 124M as Server-Sent Events.

        Events: ``start``, then one ``token`` per token (``{id, token, p, top5}``), then
        ``done`` (``{tokens, finish_reason, elapsed_ms, tokens_per_s}``) or ``error``.
        """
        reg = get_registry(request)
        handle = reg.get("base")
        return await stream_response(
            reg, handle, encoder.encode(req.prompt), req, req.max_new_tokens, req.use_kv_cache
        )

    @router.post(
        "/instruct/stream",
        response_class=StreamingResponse,
        responses={200: {"content": {"text/event-stream": {}}}},
    )
    async def instruct_stream(req: InstructRequest, request: Request) -> StreamingResponse:
        """Stream the instruction-tuned model's response (same events as /generate/stream)."""
        reg = get_registry(request)
        handle = reg.get("instruct")
        prompt_ids = encoder.encode(instruct_prompt(req.instruction, req.input))
        return await stream_response(reg, handle, prompt_ids, req, req.max_new_tokens)

    @router.post("/instruct")
    async def instruct(req: InstructRequest, request: Request) -> InstructResponse:
        """Answer an instruction with the 355M instruction-tuned model (book ch. 7)."""
        reg = get_registry(request)
        handle = reg.get("instruct")
        prompt = instruct_prompt(req.instruction, req.input)
        prompt_ids = encoder.encode(prompt)
        check_prompt_length(handle, prompt_ids)

        def run() -> tuple[str, int]:
            pieces = [
                event.text
                for event in token_events(
                    handle.model,
                    encoder,
                    prompt_ids,
                    max_new_tokens=req.max_new_tokens,
                    temperature=req.temperature,
                    top_k=req.top_k,
                    seed=req.seed,
                    device=reg.device,
                )
            ]
            return "".join(pieces), len(pieces)

        start = time.perf_counter()
        text, count = await run_with_lock(handle.lock, settings.lock_timeout_s, run)
        return InstructResponse(
            response=text.strip(),
            prompt=prompt,
            tokens=count,
            finish_reason="length" if count >= req.max_new_tokens else "eos",
            elapsed_ms=round((time.perf_counter() - start) * 1000, 1),
        )

    @router.post("/classify")
    async def classify_message(req: ClassifyRequest, request: Request) -> ClassifyResponse:
        """Classify a text message as spam or not spam (book ch. 6)."""
        reg = get_registry(request)
        handle = reg.get("classifier")
        labels = handle.labels or SPAM_LABELS
        result = await run_with_lock(
            handle.lock,
            settings.lock_timeout_s,
            lambda: classify(
                handle.model,
                encoder,
                req.text,
                max_length=handle.max_length,
                labels=tuple(labels),
                device=reg.device,
            ),
        )
        return ClassifyResponse(
            label=result.label,
            confidence=result.confidence,
            probabilities=dict(zip(labels, result.probabilities, strict=True)),
        )

    @router.post("/attention")
    async def attention_weights(req: AttentionRequest, request: Request) -> AttentionResponse:
        """Causal self-attention weights of pretrained GPT-2 124M for a prompt.

        One layer (default: last) and one head (default: the mean of all heads).
        """
        reg = get_registry(request)
        handle = reg.get("base")
        cfg = handle.model.cfg
        layer = req.layer if req.layer is not None else cfg.n_layers
        if layer > cfg.n_layers:
            raise InvalidParameterError(f"layer must be between 1 and {cfg.n_layers}")
        if req.head is not None and req.head > cfg.n_heads:
            raise InvalidParameterError(f"head must be between 1 and {cfg.n_heads}")
        ids = inspect_ids(handle, req)
        weights = await run_with_lock(
            handle.lock,
            settings.lock_timeout_s,
            lambda: attention(handle.model, ids, layer=layer, head=req.head, device=reg.device),
        )
        return AttentionResponse(
            tokens=tokens_out(ids),
            layer=layer,
            head=req.head,
            num_layers=cfg.n_layers,
            num_heads=cfg.n_heads,
            weights=weights,
        )

    @router.post("/logit-lens")
    async def logit_lens_route(req: LogitLensRequest, request: Request) -> LogitLensResponse:
        """Next-token guesses of GPT-2 124M after intermediate layers (logit lens).

        Each listed block's hidden states go through the model's own ``final_norm`` and
        ``out_head``. Returned for every position of the input.
        """
        reg = get_registry(request)
        handle = reg.get("base")
        n_layers = handle.model.cfg.n_layers
        layers = req.layers if req.layers is not None else default_lens_layers(n_layers)
        if any(layer > n_layers for layer in layers):
            raise InvalidParameterError(f"layers must be between 1 and {n_layers}")
        layers = sorted(set(layers))
        ids = inspect_ids(handle, req)
        result = await run_with_lock(
            handle.lock,
            settings.lock_timeout_s,
            lambda: lens(
                handle.model, encoder, ids, layers=layers, top_n=req.top_n, device=reg.device
            ),
        )
        tokens = tokens_out(ids)
        return LogitLensResponse(
            layers=list(result.layers),
            num_layers=n_layers,
            positions=[
                LensPosition(
                    position=t,
                    token=tokens[t],
                    layers=[
                        LensPrediction(layer=layer, top=[candidate_out(c) for c in top])
                        for layer, top in zip(result.layers, per_layer, strict=True)
                    ],
                )
                for t, per_layer in enumerate(result.positions)
            ],
        )

    @router.post("/embeddings/neighbors")
    async def embedding_neighbors(req: NeighborsRequest, request: Request) -> NeighborsResponse:
        """Nearest tokens to one token by cosine similarity of GPT-2 124M's ``tok_emb``."""
        reg = get_registry(request)
        handle = reg.get("base")
        if req.token_id is not None:
            token_id = req.token_id
        else:
            ids = encoder.encode(req.text or "")
            if len(ids) != 1:
                pieces = [encoder.decode([i]) for i in ids]
                raise InvalidParameterError(
                    f"text must be exactly one token; it encodes to {len(ids)}: {pieces!r}"
                )
            token_id = ids[0]
        found = await run_with_lock(
            handle.lock,
            settings.lock_timeout_s,
            lambda: neighbors(handle.model, encoder, token_id, k=req.k),
        )
        return NeighborsResponse(
            token=TokenOut(id=token_id, piece=encoder.decode([token_id])),
            neighbors=[Neighbor(id=c.id, piece=c.piece, similarity=c.p) for c in found],
        )

    app.include_router(router)
    return app


app = create_app()
