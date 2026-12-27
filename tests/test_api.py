"""API tests against tiny, randomly initialised models injected into the registry."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import Iterator
from typing import Any

import pytest
import torch
from fastapi.testclient import TestClient

from api.inference import PlainTextEncoder, token_events
from api.main import create_app
from api.registry import LoadedModel, ModelRegistry
from api.settings import Settings
from api.streaming import BackgroundStream
from llm.classification import SPAM_LABELS
from llm.config import GPTConfig
from llm.model import GPTModel

ORIGIN = "http://localhost:5173"
TINY_CFG = GPTConfig(
    context_length=16, emb_dim=32, n_heads=4, n_layers=2, drop_rate=0.0, qkv_bias=True
)


def _tiny(seed: int = 0) -> GPTModel:
    torch.manual_seed(seed)
    return GPTModel(TINY_CFG).eval()


def _tiny_classifier() -> GPTModel:
    model = _tiny(1)
    model.out_head = torch.nn.Linear(TINY_CFG.emb_dim, 2)
    return model.eval()


def _registry(roles: tuple[str, ...] = ("base", "instruct", "classifier")) -> ModelRegistry:
    reg = ModelRegistry(device=torch.device("cpu"))
    if "base" in roles:
        reg.models["base"] = LoadedModel(role="base", model=_tiny())
    if "instruct" in roles:
        torch.manual_seed(2)
        # The Alpaca template alone is ~40 tokens, so this model needs a longer context.
        instruct_model = GPTModel(TINY_CFG.with_overrides(context_length=128)).eval()
        reg.models["instruct"] = LoadedModel(
            role="instruct", model=instruct_model, metadata={"final_losses": {"val": 0.6}}
        )
    if "classifier" in roles:
        reg.models["classifier"] = LoadedModel(
            role="classifier",
            model=_tiny_classifier(),
            max_length=8,
            labels=SPAM_LABELS,
            metadata={"metrics": {"test_acc": 0.95}, "tensor": torch.zeros(1)},
        )
    for role in ("base", "instruct", "classifier"):
        if role not in roles:
            reg.errors[role] = "weights or checkpoint file not found"
    return reg


@pytest.fixture
def registry() -> ModelRegistry:
    return _registry()


@pytest.fixture
def client(registry: ModelRegistry) -> Iterator[TestClient]:
    app = create_app(Settings(lock_timeout_s=0.2, allowed_origins=[ORIGIN]), registry=registry)
    with TestClient(app) as test_client:
        yield test_client


def parse_sse(text: str) -> list[tuple[str, dict[str, Any]]]:
    events = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((lines["event"], json.loads(lines["data"])))
    return events


def assert_error(response: Any, status: int, code: str) -> dict[str, Any]:
    assert response.status_code == status, response.text
    body: dict[str, Any] = response.json()
    assert set(body) == {"error"}
    assert body["error"]["code"] == code
    assert body["error"]["message"]
    return body


# -- health / models ---------------------------------------------------------


def test_health_ok(client: TestClient) -> None:
    body = client.get("/api/health").json()
    assert body == {
        "status": "ok",
        "models_loaded": ["base", "instruct", "classifier"],
        "device": "cpu",
    }


def test_health_degraded_and_models_report_missing() -> None:
    app = create_app(Settings(), registry=_registry(("base",)))
    with TestClient(app) as client:
        assert client.get("/api/health").json()["status"] == "degraded"
        models = {m["name"]: m for m in client.get("/api/models").json()}
    assert models["base"]["loaded"] is True
    assert models["base"]["parameters"] > 0
    assert models["instruct"]["loaded"] is False
    assert models["instruct"]["error"] == "weights or checkpoint file not found"


def test_models_metadata_is_json_safe(client: TestClient) -> None:
    models = {m["name"]: m for m in client.get("/api/models").json()}
    assert models["classifier"]["metadata"] == {"metrics": {"test_acc": 0.95}}
    assert models["classifier"]["context_length"] == TINY_CFG.context_length


# -- tokenize ----------------------------------------------------------------


def test_tokenize_matches_tiktoken(client: TestClient) -> None:
    body = client.post("/api/tokenize", json={"text": "Hello world"}).json()
    assert body == {
        "tokens": [{"id": 15496, "piece": "Hello"}, {"id": 995, "piece": " world"}],
        "count": 2,
    }


def test_tokenize_treats_special_token_text_literally(client: TestClient) -> None:
    response = client.post("/api/tokenize", json={"text": "a<|endoftext|>b"})
    assert response.status_code == 200
    ids = [t["id"] for t in response.json()["tokens"]]
    assert 50256 not in ids
    assert "".join(t["piece"] for t in response.json()["tokens"]) == "a<|endoftext|>b"


@pytest.mark.parametrize("payload", [{"text": ""}, {"text": "x" * 2001}, {}, {"text": 5}])
def test_tokenize_validation(client: TestClient, payload: dict[str, Any]) -> None:
    body = assert_error(client.post("/api/tokenize", json=payload), 422, "validation_error")
    assert body["error"]["details"]


def test_unknown_fields_rejected(client: TestClient) -> None:
    assert_error(
        client.post("/api/tokenize", json={"text": "hi", "extra": 1}), 422, "validation_error"
    )


def test_body_size_limit() -> None:
    app = create_app(Settings(max_body_bytes=100), registry=_registry())
    with TestClient(app) as client:
        response = client.post("/api/tokenize", json={"text": "x" * 500})
    assert_error(response, 413, "payload_too_large")


def test_not_found_uses_error_shape(client: TestClient) -> None:
    assert_error(client.get("/api/nope"), 404, "not_found")


# -- generate ----------------------------------------------------------------


def _stream(client: TestClient, path: str, payload: dict[str, Any]) -> list[tuple[str, Any]]:
    response = client.post(path, json=payload)
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/event-stream")
    return parse_sse(response.text)


def test_generate_stream_events(client: TestClient) -> None:
    events = _stream(
        client, "/api/generate/stream", {"prompt": "Every effort moves", "max_new_tokens": 6}
    )
    kinds = [kind for kind, _ in events]
    assert kinds[0] == "start" and kinds[-1] == "done"
    assert events[0][1] == {"model": "base", "prompt_tokens": 3, "kv_cache": True}
    tokens = [data for kind, data in events if kind == "token"]
    assert 1 <= len(tokens) <= 6
    for token in tokens:
        assert 0.0 <= token["p"] <= 1.0
        assert len(token["top5"]) == 5
        assert token["top5"][0]["p"] >= token["top5"][-1]["p"]
    done = events[-1][1]
    assert done["tokens"] == len(tokens)
    assert done["finish_reason"] in {"eos", "length"}


def test_generate_seed_is_reproducible(client: TestClient) -> None:
    payload = {"prompt": "Hello", "max_new_tokens": 8, "temperature": 1.5, "top_k": 50, "seed": 7}

    def ids() -> list[int]:
        events = _stream(client, "/api/generate/stream", payload)
        return [data["id"] for kind, data in events if kind == "token"]

    assert ids() == ids()


def test_generate_greedy_matches_library(client: TestClient, registry: ModelRegistry) -> None:
    from llm.generation import generate

    events = _stream(
        client,
        "/api/generate/stream",
        {"prompt": "Hello", "max_new_tokens": 5, "temperature": 0.0, "top_k": None},
    )
    streamed = [data["id"] for kind, data in events if kind == "token"]
    expected = generate(
        registry.get("base").model,
        torch.tensor([[15496]]),
        max_new_tokens=5,
        context_size=TINY_CFG.context_length,
        eos_id=50256,
    )[0, 1:].tolist()
    assert streamed == expected


@pytest.mark.parametrize(
    "patch",
    [
        {"temperature": 2.5},
        {"temperature": -0.1},
        {"top_k": 0},
        {"top_k": 1.5},
        {"max_new_tokens": 0},
        {"max_new_tokens": 201},
        {"max_new_tokens": True},
        {"seed": -1},
        {"prompt": "   "},
    ],
)
def test_generate_validation(client: TestClient, patch: dict[str, Any]) -> None:
    payload = {"prompt": "Hi", **patch}
    assert_error(client.post("/api/generate/stream", json=payload), 422, "validation_error")


def test_generate_model_unavailable() -> None:
    app = create_app(Settings(), registry=_registry(("classifier",)))
    with TestClient(app) as client:
        response = client.post("/api/generate/stream", json={"prompt": "Hi"})
    assert_error(response, 503, "model_unavailable")


def test_busy_model_returns_503(client: TestClient, registry: ModelRegistry) -> None:
    lock = registry.get("base").lock
    lock.acquire()
    try:
        response = client.post("/api/generate/stream", json={"prompt": "Hi"})
    finally:
        lock.release()
    assert_error(response, 503, "model_busy")
    assert response.headers["retry-after"] == "5"


def test_lock_released_after_stream(client: TestClient, registry: ModelRegistry) -> None:
    for _ in range(2):
        _stream(client, "/api/generate/stream", {"prompt": "Hi", "max_new_tokens": 3})
    lock = registry.get("base").lock
    assert lock.acquire(timeout=2)
    lock.release()
    assert registry.get("base").model.current_pos == 0


# -- instruct ----------------------------------------------------------------


def test_instruct(client: TestClient) -> None:
    response = client.post(
        "/api/instruct", json={"instruction": "Name a color.", "max_new_tokens": 4}
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["prompt"].endswith("### Instruction:\nName a color.\n\n### Response:\n")
    assert "### Input" not in body["prompt"]
    assert 0 <= body["tokens"] <= 4
    assert isinstance(body["response"], str)


def test_instruct_includes_input_section(client: TestClient) -> None:
    body = client.post(
        "/api/instruct",
        json={"instruction": "Translate.", "input": "Hola", "max_new_tokens": 1},
    ).json()
    assert "### Input:\nHola\n\n### Response:\n" in body["prompt"]


def test_instruct_stream(client: TestClient) -> None:
    events = _stream(client, "/api/instruct/stream", {"instruction": "Hi", "max_new_tokens": 3})
    assert events[0][1]["model"] == "instruct"
    assert events[-1][0] == "done"


def test_instruct_validation(client: TestClient) -> None:
    assert_error(client.post("/api/instruct", json={"instruction": " "}), 422, "validation_error")
    assert_error(
        client.post("/api/instruct", json={"instruction": "x", "max_new_tokens": 257}),
        422,
        "validation_error",
    )


# -- classify ----------------------------------------------------------------


def test_classify(client: TestClient) -> None:
    body = client.post("/api/classify", json={"text": "You won a free prize!"}).json()
    assert body["label"] in SPAM_LABELS
    assert set(body["probabilities"]) == set(SPAM_LABELS)
    assert sum(body["probabilities"].values()) == pytest.approx(1.0, abs=1e-5)
    assert body["confidence"] == max(body["probabilities"].values())


def test_classify_accepts_special_token_text(client: TestClient) -> None:
    response = client.post("/api/classify", json={"text": "<|endoftext|> win cash"})
    assert response.status_code == 200, response.text


def test_classify_busy(client: TestClient, registry: ModelRegistry) -> None:
    lock = registry.get("classifier").lock
    lock.acquire()
    try:
        response = client.post("/api/classify", json={"text": "hello"})
    finally:
        lock.release()
    assert_error(response, 503, "model_busy")


# -- CORS --------------------------------------------------------------------


def test_cors_allows_configured_origin_only(client: TestClient) -> None:
    preflight = {"Access-Control-Request-Method": "POST"}
    ok = client.options("/api/tokenize", headers={"Origin": ORIGIN, **preflight})
    assert ok.headers.get("access-control-allow-origin") == ORIGIN
    bad = client.options("/api/tokenize", headers={"Origin": "http://evil.test", **preflight})
    assert "access-control-allow-origin" not in bad.headers


def test_settings_parse_comma_separated_origins(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_ALLOWED_ORIGINS", "http://a.test, http://b.test")
    assert Settings().allowed_origins == ["http://a.test", "http://b.test"]


# -- streaming internals -----------------------------------------------------


def test_background_stream_stops_early_and_releases() -> None:
    """A consumer that stops early makes the worker close the generator and run on_exit."""
    model = _tiny()
    lock = threading.Lock()
    lock.acquire()
    produced: list[int] = []

    def make_iter() -> Iterator[int]:
        for event in token_events(
            model,
            PlainTextEncoder(),
            [15496],
            max_new_tokens=12,
            temperature=0.0,
            top_k=None,
            seed=None,
            device=torch.device("cpu"),
        ):
            produced.append(event.id)
            yield event.id

    async def consume_two() -> list[int]:
        stream = BackgroundStream(make_iter, on_exit=lock.release)
        got = []
        try:
            async for item in stream:
                got.append(item)
                if len(got) == 2:
                    break
        finally:
            stream.stop()
        return got

    got = asyncio.run(consume_two())
    assert len(got) == 2
    assert lock.acquire(timeout=5), "worker never released the lock"
    assert model.current_pos == 0, "KV cache was not reset"
    assert len(produced) < 12


def test_background_stream_propagates_errors() -> None:
    released = threading.Event()

    def boom() -> Iterator[int]:
        yield 1
        raise RuntimeError("boom")

    async def consume() -> list[int]:
        got = []
        async for item in BackgroundStream(boom, on_exit=released.set):
            got.append(item)
        return got

    with pytest.raises(RuntimeError, match="boom"):
        asyncio.run(consume())
    assert released.wait(timeout=5)


# -- review fixes ------------------------------------------------------------


def test_cancelled_lock_wait_does_not_leak_the_lock() -> None:
    """A request cancelled while waiting for a busy model must not take the lock later."""
    from api.locking import acquire

    lock = threading.Lock()
    lock.acquire()  # another request is using the model

    async def scenario() -> None:
        waiter = asyncio.create_task(acquire(lock, timeout=5))
        await asyncio.sleep(0.05)
        waiter.cancel()  # client disconnected while waiting
        with pytest.raises(asyncio.CancelledError):
            await waiter
        lock.release()  # first request finishes
        await asyncio.sleep(0.1)

    asyncio.run(scenario())
    assert lock.acquire(blocking=False), "lock was leaked by the cancelled waiter"


def test_run_with_lock_releases_when_caller_is_cancelled() -> None:
    from api.locking import run_with_lock

    lock = threading.Lock()
    started, finish = threading.Event(), threading.Event()

    def slow() -> int:
        started.set()
        finish.wait(5)
        return 1

    async def scenario() -> None:
        task = asyncio.create_task(run_with_lock(lock, 1.0, slow))
        await asyncio.to_thread(started.wait, 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        finish.set()

    asyncio.run(scenario())
    assert lock.acquire(timeout=5), "worker did not release the lock"


def test_run_with_lock_busy() -> None:
    from api.locking import run_with_lock
    from api.registry import ModelBusyError

    lock = threading.Lock()
    lock.acquire()
    with pytest.raises(ModelBusyError):
        asyncio.run(run_with_lock(lock, 0.05, lambda: 1))


@pytest.mark.parametrize("path", ["/api/generate/stream", "/api/instruct"])
def test_tiny_positive_temperature_rejected(client: TestClient, path: str) -> None:
    payload = {"prompt": "Hi", "instruction": "Hi", "temperature": 1e-40}
    payload.pop("instruction" if path.startswith("/api/generate") else "prompt")
    assert_error(client.post(path, json=payload), 422, "validation_error")


def test_chunked_body_rejected(client: TestClient) -> None:
    def chunks() -> Iterator[bytes]:
        yield b'{"text": "hi"}'

    response = client.post(
        "/api/tokenize", content=chunks(), headers={"Content-Type": "application/json"}
    )
    assert_error(response, 411, "length_required")


def test_models_drop_non_finite_metadata() -> None:
    reg = _registry(("base",))
    reg.models["base"].metadata = {"loss": float("nan"), "ok": 1.5, "nested": {"x": float("inf")}}
    with TestClient(create_app(Settings(), registry=reg)) as client:
        response = client.get("/api/models")
    assert response.status_code == 200
    base = next(m for m in response.json() if m["name"] == "base")
    assert base["metadata"] == {"ok": 1.5, "nested": {}}


def test_early_error_responses_carry_cors_headers() -> None:
    app = create_app(Settings(max_body_bytes=100, allowed_origins=[ORIGIN]), registry=_registry())
    with TestClient(app) as client:
        response = client.post(
            "/api/tokenize", json={"text": "x" * 500}, headers={"Origin": ORIGIN}
        )
    assert_error(response, 413, "payload_too_large")
    assert response.headers.get("access-control-allow-origin") == ORIGIN


@pytest.mark.parametrize(
    ("path", "payload"),
    [
        ("/api/generate/stream", {"prompt": "word " * 40}),
        ("/api/instruct", {"instruction": "word " * 200}),
        ("/api/instruct/stream", {"instruction": "word " * 200}),
    ],
)
def test_prompt_longer_than_context_rejected(
    client: TestClient, path: str, payload: dict[str, Any]
) -> None:
    body = assert_error(client.post(path, json=payload), 422, "prompt_too_long")
    assert "context is" in body["error"]["message"]


def test_stream_stopped_before_first_item_releases_quickly() -> None:
    """A client that disconnects before reading anything must not keep the model busy."""
    released = threading.Event()

    def slow() -> Iterator[int]:
        for i in range(100):  # would take ~5 s if not stopped
            time.sleep(0.05)
            yield i

    async def scenario() -> None:
        stream = BackgroundStream(slow, on_exit=released.set)
        stream.stop()  # body() closed at its first yield; never iterated

    asyncio.run(scenario())
    assert released.wait(timeout=1), "worker kept running after stop()"


def test_disconnect_after_start_event_frees_model(
    registry: ModelRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A client that hangs up right after the start event must not keep the model busy.

    Driven at the ASGI level so the server sees a real ``http.disconnect``. The fake
    generator would take ~10 s to finish, so a released lock proves it was stopped.
    """
    from api.inference import Candidate, TokenEvent

    def slow_events(*args: Any, **kwargs: Any) -> Iterator[TokenEvent]:
        for i in range(200):
            time.sleep(0.05)
            yield TokenEvent(id=i, text="x", p=1.0, top=(Candidate(id=i, piece="x", p=1.0),))

    monkeypatch.setattr("api.main.token_events", slow_events)
    app = create_app(Settings(), registry=registry)
    handle = registry.get("base")
    payload = json.dumps({"prompt": "Hi", "max_new_tokens": 200}).encode()

    async def scenario() -> None:
        got_start = asyncio.Event()
        request_sent = False

        async def receive() -> dict[str, Any]:
            nonlocal request_sent
            if not request_sent:
                request_sent = True
                return {"type": "http.request", "body": payload, "more_body": False}
            await got_start.wait()
            return {"type": "http.disconnect"}

        async def send(message: dict[str, Any]) -> None:
            if message["type"] == "http.response.body" and b"event: start" in message.get(
                "body", b""
            ):
                got_start.set()

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/api/generate/stream",
            "raw_path": b"/api/generate/stream",
            "root_path": "",
            "query_string": b"",
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(payload)).encode()),
            ],
            "client": ("test", 1),
            "server": ("test", 80),
        }
        await asyncio.wait_for(app(scope, receive, send), timeout=5)  # type: ignore[arg-type]
        assert got_start.is_set()
        # Checked inside the running loop: asyncio.run's shutdown would close the body
        # generator anyway and hide a stream that was never stopped.
        freed = await asyncio.to_thread(lambda: handle.lock.acquire(timeout=1))
        assert freed, "model lock still held after client disconnect"
        handle.lock.release()

    asyncio.run(scenario())


def test_disconnect_before_body_frees_model_through_route(
    registry: ModelRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The route wires ``on_close`` to stop the worker: a client gone before any
    byte is sent (send fails at ``http.response.start``) must not keep the model busy.

    Unlike the unit test of ``_StoppableStreamingResponse``, this goes through the real
    route, so it fails if the route ever stops passing ``on_close=events.stop``.
    """
    from api.inference import Candidate, TokenEvent

    def slow_events(*args: Any, **kwargs: Any) -> Iterator[TokenEvent]:
        for i in range(200):
            time.sleep(0.05)
            yield TokenEvent(id=i, text="x", p=1.0, top=(Candidate(id=i, piece="x", p=1.0),))

    monkeypatch.setattr("api.main.token_events", slow_events)
    app = create_app(Settings(), registry=registry)
    handle = registry.get("base")
    payload = json.dumps({"prompt": "Hi", "max_new_tokens": 200}).encode()

    async def scenario() -> None:
        request_sent = False

        async def receive() -> dict[str, Any]:
            nonlocal request_sent
            if not request_sent:
                request_sent = True
                return {"type": "http.request", "body": payload, "more_body": False}
            await asyncio.sleep(10)  # never hangs up politely; the send failure is the signal
            return {"type": "http.disconnect"}

        async def send(message: dict[str, Any]) -> None:
            if message["type"] == "http.response.start":
                raise OSError("client gone")

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/api/generate/stream",
            "raw_path": b"/api/generate/stream",
            "root_path": "",
            "query_string": b"",
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(payload)).encode()),
            ],
            "client": ("test", 1),
            "server": ("test", 80),
        }
        # Starlette may re-raise the send error (possibly grouped) or swallow it as a
        # disconnect; either way the request must end promptly.
        try:
            await asyncio.wait_for(app(scope, receive, send), timeout=5)  # type: ignore[arg-type]
        except TimeoutError:
            raise
        except (OSError, BaseExceptionGroup):
            pass
        # Check while the loop is still running: asyncio.run's shutdown would close the
        # body generator and free the lock anyway, hiding a missing on_close. A real
        # server's loop keeps running.
        freed = await asyncio.to_thread(lambda: handle.lock.acquire(timeout=1))
        assert freed, "model lock still held after a pre-body disconnect"
        handle.lock.release()

    asyncio.run(scenario())


@pytest.mark.parametrize(("extra", "status"), [(0, 200), (1, 422)])
def test_prompt_length_boundary(client: TestClient, extra: int, status: int) -> None:
    # "Hi" + " x" * n encodes to exactly 1 + n tokens with the GPT-2 BPE.
    n = TINY_CFG.context_length - 1 + extra
    prompt = "Hi" + " x" * n
    assert len(PlainTextEncoder().encode(prompt)) == TINY_CFG.context_length + extra
    response = client.post("/api/generate/stream", json={"prompt": prompt, "max_new_tokens": 1})
    assert response.status_code == status, response.text


def test_response_stops_stream_even_if_body_never_iterated() -> None:
    """Disconnect before the body starts: the response's own finally must stop the worker."""
    from api.main import _StoppableStreamingResponse

    stopped = threading.Event()

    async def body() -> Any:
        yield "never sent"

    async def scenario() -> None:
        response = _StoppableStreamingResponse(body(), on_close=stopped.set)

        async def receive() -> dict[str, Any]:
            return {"type": "http.disconnect"}

        async def send(message: dict[str, Any]) -> None:
            raise OSError("client gone")  # fails at http.response.start

        with pytest.raises(OSError):
            await response({"type": "http", "asgi": {"version": "3.0"}}, receive, send)  # type: ignore[arg-type]

    asyncio.run(scenario())
    assert stopped.is_set()


# -- eval sidecar --------------------------------------------------------------


def test_eval_sidecar_merged_into_metadata(tmp_path: Any) -> None:
    from pathlib import Path

    from api.registry import _read_eval_sidecar, _with_eval, eval_sidecar_path

    ckpt = Path(tmp_path) / "gpt2-355M-sft.pt"
    assert eval_sidecar_path(ckpt).name == "gpt2-355M-sft.eval.json"
    assert _read_eval_sidecar(ckpt) == {}  # missing file is fine

    eval_sidecar_path(ckpt).write_text('{"ollama_score": 50.27}', encoding="utf-8")
    merged = _with_eval({"task": "instruct"}, _read_eval_sidecar(ckpt))
    assert merged == {"task": "instruct", "eval": {"ollama_score": 50.27}}

    for bad in (b"not json", b"[1, 2]", b"\xff\xfe{"):
        eval_sidecar_path(ckpt).write_bytes(bad)
        assert _read_eval_sidecar(ckpt) == {}


def test_loaded_checkpoint_exposes_eval_sidecar(tmp_path: Any) -> None:
    """End to end through the real loader: checkpoint + sidecar -> metadata.eval."""
    from pathlib import Path

    from api.registry import _load_finetuned, eval_sidecar_path
    from llm.checkpoint import save_checkpoint

    ckpt = Path(tmp_path) / "sft.pt"
    save_checkpoint(ckpt, _tiny(), kind="instruct", metadata={"task": "instruct"})
    before = ckpt.read_bytes()
    eval_sidecar_path(ckpt).write_text('{"ollama_score": 50.27}', encoding="utf-8")

    loaded = _load_finetuned("instruct", ckpt, "instruct", torch.device("cpu"))

    assert loaded.metadata == {"task": "instruct", "eval": {"ollama_score": 50.27}}
    assert ckpt.read_bytes() == before  # the checkpoint itself is never modified


# -- KV cache toggle ---------------------------------------------------------


def test_generate_without_kv_cache_gives_same_tokens(client: TestClient) -> None:
    base = {"prompt": "Every effort moves", "max_new_tokens": 6, "temperature": 0.0}
    cached = _stream(client, "/api/generate/stream", base)
    uncached = _stream(client, "/api/generate/stream", {**base, "use_kv_cache": False})
    assert uncached[0][1]["kv_cache"] is False

    def ids(events: list[tuple[str, Any]]) -> list[int]:
        return [data["id"] for kind, data in events if kind == "token"]

    assert ids(cached) == ids(uncached)


def test_generate_kv_cache_flag_must_be_bool(client: TestClient) -> None:
    payload = {"prompt": "Hi", "use_kv_cache": "no"}
    assert_error(client.post("/api/generate/stream", json=payload), 422, "validation_error")


# -- glass box: attention ----------------------------------------------------


def test_attention_defaults_to_last_layer_mean(client: TestClient) -> None:
    response = client.post("/api/attention", json={"prompt": "Hello world, I am"})
    assert response.status_code == 200, response.text
    body = response.json()
    assert [t["piece"] for t in body["tokens"]] == ["Hello", " world", ",", " I", " am"]
    assert (body["layer"], body["head"]) == (TINY_CFG.n_layers, None)
    assert (body["num_layers"], body["num_heads"]) == (TINY_CFG.n_layers, TINY_CFG.n_heads)
    weights = body["weights"]
    assert len(weights) == 5 and all(len(row) == 5 for row in weights)
    for i, row in enumerate(weights):
        assert sum(row) == pytest.approx(1.0, abs=1e-3)
        assert all(w == 0 for w in row[i + 1 :])


def test_attention_accepts_token_ids_and_head(client: TestClient) -> None:
    body = client.post(
        "/api/attention", json={"token_ids": [15496, 995], "layer": 1, "head": 2}
    ).json()
    assert body["head"] == 2
    assert body["tokens"] == [{"id": 15496, "piece": "Hello"}, {"id": 995, "piece": " world"}]
    assert body["weights"][0] == [1.0, 0.0]


@pytest.mark.parametrize(
    ("payload", "code"),
    [
        ({"prompt": "Hi", "layer": 3}, "invalid_parameter"),
        ({"prompt": "Hi", "head": 5}, "invalid_parameter"),
        ({"prompt": "Hi", "layer": 0}, "validation_error"),
        ({}, "validation_error"),
        ({"prompt": "Hi", "token_ids": [1]}, "validation_error"),
        ({"prompt": "   "}, "validation_error"),
        ({"token_ids": []}, "validation_error"),
        ({"token_ids": [50257]}, "validation_error"),
        ({"token_ids": [1.5]}, "validation_error"),
    ],
)
def test_attention_validation(client: TestClient, payload: dict[str, Any], code: str) -> None:
    assert_error(client.post("/api/attention", json=payload), 422, code)


def test_inspection_rejects_prompt_longer_than_context(client: TestClient) -> None:
    body = assert_error(
        client.post("/api/attention", json={"prompt": "word " * 40}), 422, "prompt_too_long"
    )
    assert "inspection limit" in body["error"]["message"]


def test_attention_busy(client: TestClient, registry: ModelRegistry) -> None:
    lock = registry.get("base").lock
    assert lock.acquire()
    try:
        response = client.post("/api/attention", json={"prompt": "Hi"})
    finally:
        lock.release()
    assert_error(response, 503, "model_busy")


def test_inspection_needs_base_model() -> None:
    app = create_app(Settings(), registry=_registry(("classifier",)))
    with TestClient(app) as client:
        for path, payload in [
            ("/api/attention", {"prompt": "Hi"}),
            ("/api/logit-lens", {"prompt": "Hi"}),
            ("/api/embeddings/neighbors", {"token_id": 1}),
        ]:
            assert_error(client.post(path, json=payload), 503, "model_unavailable")


# -- glass box: logit lens ---------------------------------------------------


def test_logit_lens_every_position_and_default_layers(
    client: TestClient, registry: ModelRegistry
) -> None:
    response = client.post("/api/logit-lens", json={"token_ids": [15496, 995, 11]})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["layers"] == [1, 2] and body["num_layers"] == TINY_CFG.n_layers
    assert [p["position"] for p in body["positions"]] == [0, 1, 2]
    last = body["positions"][-1]
    assert last["token"] == {"id": 11, "piece": ","}
    assert [entry["layer"] for entry in last["layers"]] == [1, 2]
    top = last["layers"][-1]["top"]
    assert len(top) == 5
    with torch.no_grad():
        logits = registry.get("base").model(torch.tensor([[15496, 995, 11]]))[0, -1]
    assert top[0]["id"] == int(torch.argmax(logits))
    assert top[0]["p"] == pytest.approx(float(torch.softmax(logits, -1).max()), rel=1e-5)


def test_logit_lens_custom_layers_are_deduplicated_and_sorted(client: TestClient) -> None:
    body = client.post(
        "/api/logit-lens", json={"prompt": "Hello", "layers": [2, 1, 2], "top_n": 2}
    ).json()
    assert body["layers"] == [1, 2]
    assert len(body["positions"][0]["layers"][0]["top"]) == 2


@pytest.mark.parametrize(
    ("payload", "code"),
    [
        ({"prompt": "Hi", "layers": [12]}, "invalid_parameter"),
        ({"prompt": "Hi", "layers": []}, "validation_error"),
        ({"prompt": "Hi", "layers": [0]}, "validation_error"),
        ({"prompt": "Hi", "top_n": 11}, "validation_error"),
    ],
)
def test_logit_lens_validation(client: TestClient, payload: dict[str, Any], code: str) -> None:
    assert_error(client.post("/api/logit-lens", json=payload), 422, code)


# -- glass box: embedding neighbours ------------------------------------------


def test_neighbors_by_text_and_id_agree(client: TestClient) -> None:
    by_text = client.post("/api/embeddings/neighbors", json={"text": " world", "k": 4})
    assert by_text.status_code == 200, by_text.text
    body = by_text.json()
    assert body["token"] == {"id": 995, "piece": " world"}
    assert len(body["neighbors"]) == 4
    assert 995 not in [n["id"] for n in body["neighbors"]]
    sims = [n["similarity"] for n in body["neighbors"]]
    assert sims == sorted(sims, reverse=True) and all(-1 <= s <= 1 for s in sims)
    by_id = client.post("/api/embeddings/neighbors", json={"token_id": 995, "k": 4}).json()
    assert by_id == body


@pytest.mark.parametrize(
    ("payload", "code"),
    [
        ({"text": "Hello world"}, "invalid_parameter"),
        ({"text": " world", "token_id": 995}, "validation_error"),
        ({}, "validation_error"),
        ({"token_id": 50257}, "validation_error"),
        ({"token_id": 1, "k": 0}, "validation_error"),
        ({"token_id": 1, "k": 51}, "validation_error"),
    ],
)
def test_neighbors_validation(client: TestClient, payload: dict[str, Any], code: str) -> None:
    assert_error(client.post("/api/embeddings/neighbors", json=payload), 422, code)
