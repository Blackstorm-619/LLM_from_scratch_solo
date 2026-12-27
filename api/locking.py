"""Cancellation-safe use of a model's ``threading.Lock`` from async code.

Waiting for the lock in a worker thread (``run_in_threadpool(lock.acquire, ...)``)
is unsafe. If the request is cancelled while it waits, the thread still acquires
the lock later and nothing releases it, so the model is wedged until restart. It
also ties up a pool thread per waiting request. Here the waiting is done on the
event loop by polling, which a cancellation simply interrupts. The lock is then
handed to a worker thread that always releases it.
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Callable
from typing import TypeVar

from api.registry import ModelBusyError

T = TypeVar("T")

POLL_INTERVAL_S = 0.02


async def acquire(lock: threading.Lock, timeout: float) -> bool:
    """Try to take ``lock`` within ``timeout`` seconds without blocking the event loop."""
    deadline = time.monotonic() + timeout
    while not lock.acquire(blocking=False):
        if time.monotonic() >= deadline:
            return False
        await asyncio.sleep(POLL_INTERVAL_S)
    return True


async def run_with_lock(lock: threading.Lock, timeout: float, fn: Callable[[], T]) -> T:
    """Run blocking ``fn`` in a thread while holding ``lock``.

    Raises:
        ModelBusyError: If the lock is not free within ``timeout``.
    """
    if not await acquire(lock, timeout):
        raise ModelBusyError()

    def job() -> T:
        try:
            return fn()
        finally:
            lock.release()

    try:
        # Submitted synchronously: from here the worker owns the lock and will release it,
        # even if this request is cancelled while we wait for the result.
        future = asyncio.get_running_loop().run_in_executor(None, job)
    except BaseException:
        lock.release()
        raise
    return await asyncio.shield(future)
