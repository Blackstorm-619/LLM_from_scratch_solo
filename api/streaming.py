"""Run a blocking token generator in a worker thread and consume it asynchronously.

PyTorch decoding is blocking, so each stream runs in its own thread that pushes
items onto an asyncio queue. When the consumer stops early (for example, the
client disconnects), a stop flag makes the worker break at the next token and
close the generator *in the worker thread*. Closing it there matters: the
generator's ``finally`` resets the model's KV cache, and that must never race
with a decoding step running in another thread.
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
from collections.abc import AsyncGenerator, Callable, Iterator
from typing import Literal, TypeVar, cast

T = TypeVar("T")

_Message = tuple[Literal["item", "error", "done"], object]


def start_background_stream(
    make_iter: Callable[[], Iterator[T]], on_exit: Callable[[], None]
) -> AsyncGenerator[T, None]:
    """Start iterating ``make_iter()`` in a thread now; return an async iterator of its items.

    ``on_exit`` runs in the worker thread once iteration has finished, failed or
    been stopped. Use it to release the model lock. The worker starts
    immediately, so ``on_exit`` runs even if the returned iterator is never
    consumed.
    """
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[_Message] = asyncio.Queue()
    stop = threading.Event()

    def post(message: _Message) -> None:
        # RuntimeError: the event loop is already closed (server shutting down).
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(queue.put_nowait, message)

    def worker() -> None:
        try:
            iterator = make_iter()
            try:
                for item in iterator:
                    if stop.is_set():
                        break
                    post(("item", item))
            finally:
                close = getattr(iterator, "close", None)
                if close is not None:
                    close()
            post(("done", None))
        except BaseException as exc:
            post(("error", exc))
        finally:
            on_exit()

    threading.Thread(target=worker, name="llm-stream", daemon=True).start()

    async def consume() -> AsyncGenerator[T, None]:
        try:
            while True:
                kind, payload = await queue.get()
                if kind == "item":
                    yield cast(T, payload)
                elif kind == "error":
                    raise cast(BaseException, payload)
                else:
                    return
        finally:
            stop.set()

    return consume()
