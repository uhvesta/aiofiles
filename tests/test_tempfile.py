import asyncio
import io
import os
import platform
import shutil
import sys

import pytest

from aiofiles import tempfile


@pytest.mark.parametrize("mode", ["r+", "w+", "rb+", "wb+"])
async def test_temporary_file(mode):
    """Test temporary file."""
    data = b"Hello World!\n" if "b" in mode else "Hello World!\n"

    async with tempfile.TemporaryFile(mode=mode) as f:
        for _ in range(3):
            await f.write(data)

        await f.flush()
        await f.seek(0)

        async for line in f:
            assert line == data


@pytest.mark.parametrize("mode", ["r+", "w+", "rb+", "wb+"])
@pytest.mark.skipif(
    sys.version_info >= (3, 12),
    reason=("3.12+ doesn't support tempfile.NamedTemporaryFile.delete"),
)
async def test_named_temporary_file(mode):
    data = b"Hello World!" if "b" in mode else "Hello World!"
    filename = None

    async with tempfile.NamedTemporaryFile(mode=mode) as f:
        await f.write(data)
        await f.flush()
        await f.seek(0)
        assert await f.read() == data

        filename = f.name
        assert os.path.exists(filename)
        assert os.path.isfile(filename)
        assert f.delete

    assert not os.path.exists(filename)


@pytest.mark.parametrize("mode", ["r+", "w+", "rb+", "wb+"])
@pytest.mark.skipif(
    sys.version_info < (3, 12),
    reason=("3.12+ doesn't support tempfile.NamedTemporaryFile.delete"),
)
async def test_named_temporary_file_312(mode):
    data = b"Hello World!" if "b" in mode else "Hello World!"
    filename = None

    async with tempfile.NamedTemporaryFile(mode=mode) as f:
        await f.write(data)
        await f.flush()
        await f.seek(0)
        assert await f.read() == data

        filename = f.name
        assert os.path.exists(filename)
        assert os.path.isfile(filename)

    assert not os.path.exists(filename)


@pytest.mark.parametrize("mode", ["r+", "w+", "rb+", "wb+"])
@pytest.mark.skipif(
    sys.version_info < (3, 12), reason=("3.12+ supports delete_on_close")
)
async def test_named_temporary_delete_on_close(mode):
    data = b"Hello World!" if "b" in mode else "Hello World!"
    filename = None

    async with tempfile.NamedTemporaryFile(mode=mode, delete_on_close=True) as f:
        await f.write(data)
        await f.flush()
        await f.close()

        filename = f.name
        assert not os.path.exists(filename)

    async with tempfile.NamedTemporaryFile(mode=mode, delete_on_close=False) as f:
        await f.write(data)
        await f.flush()
        await f.close()

        filename = f.name
        assert os.path.exists(filename)

    assert not os.path.exists(filename)


@pytest.mark.parametrize("mode", ["r+", "w+", "rb+", "wb+"])
async def test_spooled_temporary_file(mode):
    """Test spooled temporary file."""
    data = b"Hello World!" if "b" in mode else "Hello World!"

    async with tempfile.SpooledTemporaryFile(max_size=len(data) + 1, mode=mode) as f:
        await f.write(data)
        await f.flush()
        if "b" in mode:
            assert type(f._file._file) is io.BytesIO

        await f.write(data)
        await f.flush()
        if "b" in mode:
            assert type(f._file._file) is not io.BytesIO

        await f.seek(0)
        assert await f.read() == data + data


@pytest.mark.skipif(
    platform.system() == "Windows", reason="Doesn't work on Win properly"
)
@pytest.mark.parametrize(
    "test_string, newlines", [("LF\n", "\n"), ("CRLF\r\n", "\r\n")]
)
async def test_spooled_temporary_file_newlines(test_string, newlines):
    """
    Test `newlines` property in spooled temporary file.
    issue https://github.com/Tinche/aiofiles/issues/118
    """

    async with tempfile.SpooledTemporaryFile(mode="w+") as f:
        await f.write(test_string)
        await f.flush()
        await f.seek(0)

        assert f.newlines is None

        await f.read()

        assert f.newlines == newlines


@pytest.mark.parametrize("prefix, suffix", [("a", "b"), ("c", "d"), ("e", "f")])
async def test_temporary_directory(prefix, suffix, tmp_path):
    """Test temporary directory."""
    dir_path = None

    async with tempfile.TemporaryDirectory(
        suffix=suffix, prefix=prefix, dir=tmp_path
    ) as d:
        dir_path = d
        assert os.path.exists(dir_path)
        assert os.path.isdir(dir_path)
        assert d[-1] == suffix
        assert d.split(os.sep)[-1][0] == prefix
    assert not os.path.exists(dir_path)


@pytest.mark.skipif(
    sys.version_info < (3, 12),
    reason="tempfile.TemporaryDirectory.delete added in 3.12",
)
async def test_temporary_directory_delete(tmp_path):
    """Test temporary directory delete parameter."""
    dir_path = None

    async with tempfile.TemporaryDirectory(dir=tmp_path, delete=False) as d:
        dir_path = d
        assert os.path.exists(dir_path)
    assert os.path.exists(dir_path)

    shutil.rmtree(dir_path)

    async with tempfile.TemporaryDirectory(dir=tmp_path, delete=True) as d:
        dir_path = d
        assert os.path.exists(dir_path)
    assert not os.path.exists(dir_path)


async def test_spooled_temporary_file_concurrent_rollover():
    """Concurrent writes and operations across max_size rollover must not race."""
    async with tempfile.SpooledTemporaryFile(max_size=4, mode="w+b") as f:
        await f.write(b"1234")
        await asyncio.gather(
            f.write(b"5678"),
            f.write(b"90ab"),
        )
        await f.seek(0)
        content = await f.read()
        assert len(content) == 12
        assert content.startswith(b"1234")
        assert sorted((content[4:8], content[8:12])) == [b"5678", b"90ab"]

    async with tempfile.SpooledTemporaryFile(max_size=4, mode="w+b") as f:
        await f.write(b"1234")
        await asyncio.gather(
            f.write(b"5678"),
            f.tell(),
            f.flush(),
            f.fileno(),
        )
        await f.seek(0)
        assert await f.read() == b"12345678"

    async with tempfile.SpooledTemporaryFile(max_size=4, mode="w+") as f:
        await f.write("abcd")
        await asyncio.gather(
            f.writelines(["ef", "gh"]),
            f.writelines(["ij", "kl"]),
            f.rollover(),
        )
        await f.seek(0)
        text = await f.read()
        assert len(text) == 12
        assert text.startswith("abcd")
        assert sorted((text[4:8], text[8:12])) == ["efgh", "ijkl"]
