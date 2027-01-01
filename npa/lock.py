"""One writer at a time per .npa file, across threads and processes."""
import os
from contextlib import contextmanager

if os.name == "nt":
    import msvcrt

    def _lock(f, on):
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK if on else msvcrt.LK_UNLCK, 1)
else:
    import fcntl

    def _lock(f, on):
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB if on else fcntl.LOCK_UN)


class StaleFileError(RuntimeError):
    """Another writer changed the file, or is changing it right now. Reopen it and redo the update."""


@contextmanager
def writer_lock(path):
    """Fail at once if another writer holds the lock. The OS frees it if its owner dies. The empty <path>.lock file
    stays: compaction replaces the .npa file itself, and deleting a lock file others may be opening is unsafe."""
    with open(f"{path}.lock", "ab") as f:
        try:
            _lock(f, True)
        except OSError as e:
            raise StaleFileError(f"{path} is locked: another writer is changing it") from e
        try:
            yield
        finally:
            _lock(f, False)
