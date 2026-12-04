import asyncio
import threading
from contextvars import ContextVar

import pytest

from utils.async_workers import run_blocking


def test_run_blocking_preserves_context_and_arguments():
    context = ContextVar("worker_context", default="unset")
    caller_thread = threading.get_ident()

    def operation(value: int, *, increment: int) -> tuple[str, int]:
        assert threading.get_ident() != caller_thread
        before = context.get()
        context.set("worker")
        return before, value + increment

    async def scenario():
        token = context.set("request")
        try:
            assert await run_blocking(operation, 3, increment=4) == ("request", 7)
            assert context.get() == "request"
        finally:
            context.reset(token)

    asyncio.run(scenario())


def test_run_blocking_preserves_worker_exception():
    error = RuntimeError("worker failed")

    def operation():
        raise error

    async def scenario():
        with pytest.raises(RuntimeError) as raised:
            await run_blocking(operation)
        assert raised.value is error

    asyncio.run(scenario())
