"""Serialize this study's memory-intensive entry points on a Mac."""

from pathlib import Path
import sys


_reservation = None


def reserve_mac_memory_slot(workload):
    """Hold the same user-local lock until this process exits."""
    global _reservation
    if sys.platform != "darwin" or _reservation is not None:
        return

    import fcntl

    directory = Path.home() / "Library" / "Caches" / "Inv_SLAM"
    directory.mkdir(parents=True, exist_ok=True)
    # Keep the lock path shared across the working and published copies.
    lock = (directory / "maxwell-heavy.lock").open("a")
    try:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"{workload} 等待本机高内存作业结束。", file=sys.stderr, flush=True)
            fcntl.flock(lock, fcntl.LOCK_EX)
    except BaseException:
        lock.close()
        raise
    _reservation = lock
