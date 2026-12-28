"""Files on servers, which fsspec gets."""

import asyncio
import errno
import os
import weakref
from concurrent.futures import Future, ThreadPoolExecutor

# So often does a server get the same question, if it has no answer that is worth something.
TRIES = 4
# So many answers of S3 can come at the same time. Its library allows 10 if nobody says more.
CONNECTIONS = 64

# Ways to ask for all of a file, but for no more than so many bytes. s3fs looks up the size of a file before it asks
# for all of it, so the first way is a part. A few servers refuse one that ends behind the end of its file, although
# RFC 9110 says that they send what there is. They send the last bytes of a file, even if there are fewer. And nobody
# has a part of an empty file, so the last way is to ask for no part.
WHOLE = (lambda most: (0, most), lambda most: (-most, None), lambda most: (None, None))

NOBODY = (FileNotFoundError, IsADirectoryError, NotADirectoryError)

# The file systems of this process, and those of the processes that it was forked from. A child has the connections of
# its parent as well. If such a file system lost its last user there, it would close them, and take them out of the list
# of what the parent waits for, which both share. Then the parent would wait for its server for ever.
OURS, INHERITED = weakref.WeakValueDictionary(), []

if hasattr(os, "register_at_fork"):
    # They get another user before the fork, because fsspec forgets them right after it.
    os.register_at_fork(
        before=lambda: INHERITED.append([system() for system in OURS.valuerefs()]),
        after_in_parent=INHERITED.pop,
        after_in_child=OURS.clear,
    )


class Store:
    """All files of a folder, or one file.

    `source` is an address such as `s3://bucket/data.ps.zarr`, or anything with a file system of fsspec and a path in
    it: what `get_mapper` gives, a `UPath`, or a store of Zarr.
    """

    def __init__(self, source):
        if isinstance(source, str):
            try:
                from fsspec.core import url_to_fs
            except ImportError:
                raise ImportError(f"to read {source}, install fsspec and what it needs for this address") from None
            self.system, path = url_to_fs(source, **options(source))
            self.name = source.rstrip("/")
        else:
            self.system = source.fs
            path = getattr(source, "path", None) or source.root
            self.name = self.system.unstrip_protocol(path).rstrip("/")
        self.path = path.rstrip("/")
        self.process = None
        # The first of the ways that this server may understand.
        self.way = 0
        OURS[id(self.system)] = self.system

    def begin(self):
        """Get ready in this process. A child process can use nothing that has threads of its parent."""
        if self.process == os.getpid():
            return
        old = self.system
        # One that belongs to a program with an event loop would wait for us, and we for it.
        is_foreign = getattr(old, "asynchronous", False)
        if self.process is not None or is_foreign or getattr(old, "_pid", os.getpid()) != os.getpid():
            changes = {"asynchronous": False} if is_foreign else {}
            self.system = type(old)(*old.storage_args, **{**old.storage_options, **changes})
            OURS[id(self.system)] = self.system
        # Nobody knows which of the others can do several things at the same time.
        self.worker = None if self.system.async_impl else ThreadPoolExecutor(1)
        self.process = os.getpid()

    def join(self, path):
        return f"{self.path}/{path}" if path else self.path

    def ask(self, wanted):
        """Ask for parts of files, from the first byte up to the last one. Without a first one, it is all of a file, but
        no more than so many bytes. Each answer is bytes, or None without a file."""
        self.begin()
        wanted = [(self.join(path), start, end) for path, start, end in wanted]
        if self.worker is None:
            loop = self.system.loop
            return [asyncio.run_coroutine_threadsafe(self.get(self.system, *part), loop) for part in wanted]
        futures = [Future() for _ in wanted]
        self.worker.submit(self.get_all, wanted, futures)
        return futures

    async def get(self, system, path, start, end):
        if start is not None:
            return await get(system, path, start, end)
        for way in range(self.way, len(WHOLE)):
            try:
                found = await get(system, path, *WHOLE[way](end))
            except Exception as error:
                if way + 1 == len(WHOLE) or not is_refused(error):
                    raise
            else:
                # What a server says about an empty file is no reason to ask for the others in another way.
                if found:
                    self.way = max(self.way, way)
                return found

    def get_all(self, wanted, futures):
        paths, starts, ends = (list(some) for some in zip(*wanted))
        starts = [start or 0 for start in starts]
        try:
            answers = self.system.cat_ranges(paths, starts, ends, on_error="return")
        except Exception as error:
            answers = [error] * len(futures)
        for future, answer in zip(futures, answers):
            if isinstance(answer, NOBODY):
                future.set_result(None)
            elif isinstance(answer, Exception):
                future.set_exception(answer)
            else:
                future.set_result(answer)

    def size(self):
        self.begin()
        return self.system.size(self.path)

    def folders(self, path):
        """The names of the folders in a group."""
        self.begin()
        try:
            found = self.system.ls(self.join(path), detail=True)
        except NOBODY:
            found = []
        # The group has a description, so there is at least one file.
        if not found:
            text = "the server does not list its files, and there is no summary. What has a known name can be opened"
            raise OSError(text)
        return [entry["name"].rstrip("/").rsplit("/", 1)[-1] for entry in found if entry["type"] == "directory"]


async def get(system, path, start, end):
    for left in reversed(range(TRIES)):
        try:
            return await system._cat_file(path, start=start, end=end)
        except NOBODY:
            return None
        except Exception as error:
            if left == 0 or not is_passing(error):
                raise
        await asyncio.sleep(0.25 * 2 ** (TRIES - left))


def is_passing(error):
    """Whether the same question may have an answer a little later."""
    if is_refused(error) or isinstance(error, (PermissionError, ValueError, TypeError, NotImplementedError)):
        return False
    status = getattr(error, "status", None)
    return status is None or status >= 500 or status in (408, 429)


def is_refused(error):
    """Whether the server says that the file does not have this part. s3fs makes an error of the system of that."""
    return getattr(error, "status", None) == 416 or getattr(error, "errno", None) == errno.EINVAL


def options(address):
    """What makes it quicker to read from this address, unless somebody has set it up."""
    from fsspec.config import conf

    protocol = address.split("://", 1)[0]
    if protocol in ("s3", "s3a") and "config_kwargs" not in {**conf.get("s3", {}), **conf.get("s3a", {})}:
        return {"config_kwargs": {"max_pool_connections": CONNECTIONS}}
    return {}
