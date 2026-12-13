"""Async wrappers for spooled temp files and temp directory objects"""

import asyncio
from functools import partial

from ..base import AsyncBase
from ..threadpool.utils import (
    cond_delegate_to_executor,
    delegate_to_executor,
    proxy_property_directly,
)


@cond_delegate_to_executor(
    "close",
    "flush",
    "isatty",
    "read",
    "readline",
    "readlines",
    "seek",
    "tell",
    "truncate",
)
@proxy_property_directly("closed", "encoding", "mode", "name", "newlines")
class AsyncSpooledTemporaryFile(AsyncBase):
    """Async wrapper for SpooledTemporaryFile class"""

    def __init__(self, file, loop, executor):
        super().__init__(file, loop, executor)
        self._rollover_lock = None
        self._rollover_fut = None

    def _get_lock(self):
        if self._rollover_lock is None:
            self._rollover_lock = asyncio.Lock()
        return self._rollover_lock

    async def _await_rollover_fut(self, fut):
        try:
            await asyncio.shield(fut)
        finally:
            if fut.done() and self._rollover_fut is fut:
                self._rollover_fut = None

    async def _wait_rollover(self):
        if self._rollover_fut is not None:
            await self._await_rollover_fut(self._rollover_fut)

    async def _do_rollover(self):
        await self._wait_rollover()
        if not self._file._rolled:
            fut = self._loop.run_in_executor(self._executor, self._file.rollover)
            self._rollover_fut = fut
            await self._await_rollover_fut(fut)

    async def rollover(self):
        async with self._get_lock():
            await self._do_rollover()

    async def fileno(self):
        async with self._get_lock():
            await self._do_rollover()
        return await self._loop.run_in_executor(self._executor, self._file.fileno)

    async def _check(self):
        if self._file._rolled:
            return
        max_size = self._file._max_size
        if max_size and self._file.tell() > max_size:
            await self._do_rollover()

    async def _write_impl(self, method_name, data):
        async with self._get_lock():
            await self._wait_rollover()
            if not self._file._rolled:
                file = self._file._file  # reference underlying base IO object
                rv = getattr(file, method_name)(data)
                await self._check()
                return rv
        cb = partial(getattr(self._file, method_name), data)
        return await self._loop.run_in_executor(self._executor, cb)

    async def write(self, s):
        """Implementation to anticipate rollover"""
        return await self._write_impl("write", s)

    async def writelines(self, iterable):
        """Implementation to anticipate rollover"""
        return await self._write_impl("writelines", iterable)


@delegate_to_executor("cleanup")
@proxy_property_directly("name")
class AsyncTemporaryDirectory:
    """Async wrapper for TemporaryDirectory class"""

    def __init__(self, file, loop, executor):
        self._file = file
        self._loop = loop
        self._executor = executor

    async def close(self):
        await self.cleanup()
