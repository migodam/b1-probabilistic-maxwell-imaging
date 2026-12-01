"""Keep unrelated CUDA work out of timed measurements on the shared RTX 4060."""
from __future__ import annotations

import csv
import os
from pathlib import Path
import subprocess
from threading import Condition, Event, Thread
from time import time


IDLE_APPS = {"chatgpt.exe", "steam.exe", "dwm.exe"}


class GPUAvailability:
    """Watch visible compute processes, allowing only this worker and known desktop clients."""

    def __init__(self, enabled, interval=1.25):
        self.enabled = enabled
        self.interval = interval
        self.stop = Event()
        self.condition = Condition()
        self.history = []
        self.last = None
        self.surface = None
        self.worker = None
        if enabled:
            self.worker = Thread(target=self._watch, daemon=True)
            self.worker.start()

    def _get(self):
        cmd = ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"]
        try:
            result = subprocess.run(cmd, capture_output=True, check=True, timeout=8)
            text = result.stdout.decode("utf-8", errors="replace")
        except (OSError, subprocess.SubprocessError) as error:
            return {"probe_error": type(error).__name__}
        visible = {}
        for row in csv.reader(text.splitlines(), skipinitialspace=True):
            if len(row) < 2 or not row[0].strip().isdigit():
                continue
            pid = int(row[0])
            name = row[1].replace("\\", "/").rsplit("/", 1)[-1].lower()
            if pid != os.getpid() and name not in IDLE_APPS:
                visible[pid] = name
        return visible

    def _watch(self):
        while not self.stop.is_set():
            current = self._get()
            with self.condition:
                if current:
                    self.history.append((time(), current))
                self.last = current
                self.condition.notify_all()
            self.stop.wait(self.interval)

    def ready(self):
        if not self.enabled:
            return 0
        with self.condition:
            while self.last != {}:
                if self.last and self.last != self.surface:
                    print("PART2_GPU_WAIT", self.last, flush=True)
                    self.surface = self.last
                self.condition.wait(timeout=5)
            self.surface = None
            return len(self.history)

    def uncertainty(self, index):
        if not self.enabled:
            return ()
        current = self._get()
        with self.condition:
            in_window = tuple(self.history[index:])
        return (*in_window, (time(), current)) if current else in_window

    def close(self):
        if self.worker is not None:
            self.stop.set()
            self.worker.join()


def contended_path(path, attempt):
    directory = path.parent / "contended"
    return directory / f"{path.stem}__attempt{attempt}_{int(time() * 1000)}{path.suffix}"
