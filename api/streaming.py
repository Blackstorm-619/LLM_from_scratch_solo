"""Run a blocking token generator in a worker thread and consume it asynchronously.

PyTorch decoding is blocking, so each stream runs in its own thread that pushes
items onto an asyncio queue. When the consumer stops early (for example, the
client disconnects), :meth:`BackgroundStream.stop` makes the worker break at the
next token and close the generator *in the worker thread*. Closing it there
matters: the generator's ``finally`` resets the model's KV cache, and that must
never race with a decoding step running in another thread.
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
from collections.abc import Callable, Iterator
from typing import Generic, Literal, TypeVar, cast

T = TypeVar("T")

_Message = tuple[Literal["item", "error", "done"], object]


class BackgroundStream(Generic[T]):
    """Iterate ``make_iter()`` in a daemon thread, started at construction.

    Consume it with ``async for``. Always call :meth:`stop` when you are done
    (in a ``finally``), even if you never started iterating, so an abandoned
    stream stops decoding right away. ``on_exit`` runs in the worker thread once
    iteration has finished, failed or been stopped. Use it to release the model
    lock.
    """

    def __init__(self, make_iter: Callable[[], Iterator[T]], on_exit: Callable[[], None]) -> None:
        self._loop = asyncio.get_running_loop()
        self._queue: asyncio.Queue[_Message] = asyncio.Queue()
        self._stop = threading.Event()
        self._finished = False
        self._make_iter = make_iter
        self._on_exit = on_exit
        threading.Thread(target=self._worker, name="llm-stream", daemon=True).start()

    def stop(self) -> None:
        """Ask the worker to stop at the next token. Safe to call more than once."""
        self._stop.set()

    def _post(self, message: _Message) -> None:
        # RuntimeError: the event loop is already closed (server shutting down).
        with contextlib.suppress(RuntimeError):
            self._loop.call_soon_threadsafe(self._queue.put_nowait, message)

    def _worker(self) -> None:
        try:
            iterator = self._make_iter()
            try:
                for item in iterator:
                    if self._stop.is_set():
                        break
                    self._post(("item", item))
            finally:
                close = getattr(iterator, "close", None)
                if close is not None:
                    close()
            self._post(("done", None))
        except BaseException as exc:
            self._post(("error", exc))
        finally:
            self._on_exit()

    def __aiter__(self) -> BackgroundStream[T]:
        return self

    async def __anext__(self) -> T:
        if self._finished:
            raise StopAsyncIteration
        try:
            kind, payload = await self._queue.get()
        except BaseException:  # cancelled while waiting (e.g. client disconnected)
            self.stop()
            raise
        if kind == "item":
            return cast(T, payload)
        self._finished = True
        if kind == "error":
            raise cast(BaseException, payload)
        raise StopAsyncIteration
