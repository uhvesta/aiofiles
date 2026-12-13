"""Test concurrency properties of the implementation."""

import asyncio
import socket
import time
from contextlib import suppress
from os.path import dirname, join

import aiofiles.threadpool


async def test_slow_file(monkeypatch, unused_tcp_port_factory):
    """Monkey patch open and file.read(), and assert the loop still works."""
    filename = join(dirname(__file__), "..", "resources", "multiline_file.txt")

    with open(filename, mode="rb") as f:
        contents = f.read()

    def new_open(*args, **kwargs):
        time.sleep(1)
        return open(*args, **kwargs)

    monkeypatch.setattr(aiofiles.threadpool, "sync_open", value=new_open)

    file_tasks = []
    open_started = asyncio.Event()

    async def serve_file(_, writer):
        file_tasks.append(asyncio.current_task())
        open_started.set()
        file = await aiofiles.threadpool.open(filename, mode="rb")
        try:
            while True:
                data = await file.read(1)
                if not data:
                    break
                writer.write(data)
                await writer.drain()
            await writer.drain()
        finally:
            writer.close()
            await file.close()

    async def return_one(_, writer):
        writer.write(b"1")
        await writer.drain()
        writer.close()

    counter = 0
    spam_progressed = asyncio.Event()
    file_port = unused_tcp_port_factory()
    spam_port = unused_tcp_port_factory()

    async def spam_client():
        nonlocal counter
        await open_started.wait()
        while True:
            sock = socket.create_connection(("127.0.0.1", spam_port))
            r, w = await asyncio.open_connection(sock=sock)
            assert (await r.read()) == b"1"
            counter += 1
            spam_progressed.set()
            w.close()
            await asyncio.sleep(0.2)

    file_server = await asyncio.start_server(
        serve_file, host="127.0.0.1", port=file_port
    )
    spam_server = await asyncio.start_server(
        return_one, host="127.0.0.1", port=spam_port
    )

    file_sock = socket.create_connection(("127.0.0.1", file_port))
    reader, writer = await asyncio.open_connection(sock=file_sock)
    await open_started.wait()

    spam_task = asyncio.ensure_future(spam_client())

    actual_contents = await reader.read()
    writer.close()

    await asyncio.wait_for(spam_progressed.wait(), timeout=5)

    file_server.close()
    spam_server.close()

    await file_server.wait_closed()
    await spam_server.wait_closed()

    spam_task.cancel()
    with suppress(asyncio.CancelledError):
        await spam_task
    await asyncio.gather(*file_tasks)

    assert actual_contents == contents
    assert counter >= 1
