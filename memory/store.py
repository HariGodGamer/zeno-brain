"""Append-only log, one line per change: CRC-32, a space, JSON, newline. A change is confirmed once it is flushed to
disk. One process may have a log open at a time."""
import json
import os
import warnings
import zlib
from contextlib import contextmanager

if os.name == "nt":
    import msvcrt

    def _lock(f):
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
else:
    import fcntl

    def _lock(f):
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)


class DamagedLog(RuntimeError):
    """A line of the log is damaged or missing. Nothing was changed."""


def _parse(line):
    """The record, or None if the line is damaged."""
    try:
        if int(line[:8], 16) == zlib.crc32(line[9:]) and line[8:9] == b" ":
            return json.loads(line[9:])
    except ValueError:
        pass


class Log:
    def __init__(self, path):
        self.path, self.count, self.end, self._batch = os.fspath(path), 0, 0, False
        self._guard = open(f"{self.path}.lock", "ab")  # the OS frees the lock if this process dies
        try:
            _lock(self._guard)
            self._f = open(self.path, "r+b" if os.path.exists(self.path) else "w+b", buffering=0)
        except OSError as e:
            self._guard.close()
            raise RuntimeError(f"{self.path} is open in another process, or cannot be written") from e

    def read(self):
        """All confirmed records. An unfinished last line is cut off after a copy went to <path>.damaged."""
        self._f.seek(0)
        lines, records = self._f.read().split(b"\n"), []
        for i, line in enumerate(lines[:-1]):
            record = _parse(line)
            if record is None or record.get("n") != i:  # an interrupted save leaves no newline, so this is damage
                raise DamagedLog(f"{self.path}: line {i + 1} is damaged or missing")
            records.append(record)
            self.end += len(line) + 1
        self.count = len(records)
        self._f.seek(self.end)
        if tail := self._f.read():
            warnings.warn(f"{self.path}: dropped an unfinished change at the end ({len(tail)} bytes)", stacklevel=3)
            with open(f"{self.path}.damaged", "ab") as f:
                f.write(tail)
                f.flush()
                os.fsync(f.fileno())
            self._f.truncate(self.end)
        return records

    def append(self, record):
        body = json.dumps({"n": self.count, **record}, ensure_ascii=False, allow_nan=False).encode()
        line = b"%08x %s\n" % (zlib.crc32(body), body)
        try:
            self._f.seek(self.end)
            if self._f.write(line) != len(line):
                raise OSError(f"{self.path}: could not write the whole change")
            if not self._batch:
                os.fsync(self._f.fileno())
        except BaseException:  # disk full, Ctrl+C: leave no half line behind
            self._f.truncate(self.end)
            raise
        self.end += len(line)
        self.count += 1

    @contextmanager
    def batch(self):
        """Many changes with one flush at the end: they are confirmed when the block ends."""
        self._batch = True
        try:
            yield
        finally:
            self._batch = False
            os.fsync(self._f.fileno())

    def close(self):
        self._f.close()
        self._guard.close()
