import threading
from asyncio import get_running_loop, shield
from collections.abc import Awaitable
from contextlib import AbstractAsyncContextManager
from functools import partial, wraps


async def cleanup_in_executor(loop, executor, cleanup, res):
    """Run ``cleanup(res)`` on ``executor``, shielding against re-cancellation."""
    try:
        fut = loop.run_in_executor(executor, cleanup, res)
    except RuntimeError:
        cleanup(res)
    else:
        await shield(fut)


async def run_in_executor_with_cleanup(loop, executor, cb, cleanup):
    """Run ``cb`` in ``executor``, calling ``cleanup(res)`` if aborted."""
    lock = threading.Lock()
    aborted = False
    has_result = False
    result = None

    def _run():
        nonlocal has_result, result
        res = cb()
        with lock:
            if aborted:
                cleanup(res)
                return None
            result = res
            has_result = True
            return res

    try:
        return await loop.run_in_executor(executor, _run)
    except BaseException:
        with lock:
            aborted = True
            if has_result:
                res_to_clean = result
                result = None
                has_result = False
            else:
                res_to_clean = None
        if res_to_clean is not None:
            await cleanup_in_executor(loop, executor, cleanup, res_to_clean)
        raise


def wrap(func):
    @wraps(func)
    async def run(*args, loop=None, executor=None, **kwargs):
        if loop is None:
            loop = get_running_loop()
        pfunc = partial(func, *args, **kwargs)
        return await loop.run_in_executor(executor, pfunc)

    return run


class AsyncBase:
    def __init__(self, file, loop, executor):
        self._file = file
        self._executor = executor
        self._ref_loop = loop

    @property
    def _loop(self):
        return self._ref_loop or get_running_loop()

    def __aiter__(self):
        """We are our own iterator."""
        return self

    def __repr__(self):
        return super().__repr__() + " wrapping " + repr(self._file)

    async def __anext__(self):
        """Simulate normal file iteration."""

        if line := await self.readline():
            return line
        raise StopAsyncIteration


class AsyncIndirectBase(AsyncBase):
    def __init__(self, name, loop, executor, indirect):
        self._indirect = indirect
        self._name = name
        super().__init__(None, loop, executor)

    @property
    def _file(self):
        return self._indirect()

    @_file.setter
    def _file(self, v):
        pass  # discard writes


class AiofilesContextManager(Awaitable, AbstractAsyncContextManager):
    """An adjusted async context manager for aiofiles."""

    __slots__ = ("_coro", "_obj")

    def __init__(self, coro):
        self._coro = coro
        self._obj = None

    def __await__(self):
        if self._obj is None:
            self._obj = yield from self._coro.__await__()
        return self._obj

    async def __aenter__(self):
        return await self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        obj = self._obj
        if obj is None:
            return
        self._obj = None
        fut = obj._loop.run_in_executor(
            obj._executor, obj._file.__exit__, exc_type, exc_val, exc_tb
        )
        await shield(fut)
