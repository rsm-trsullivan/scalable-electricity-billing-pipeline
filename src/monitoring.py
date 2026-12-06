"""Small runtime monitoring utilities used by the pipeline and benchmarks."""

import threading

import psutil


def tree_rss(process):
    """Return summed resident bytes for a process and its descendants."""
    total = 0
    for process_info in [process, *process.children(recursive=True)]:
        try:
            total += process_info.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return total


class MemorySampler:
    """Sample process-tree RSS while a context block is running."""

    def __init__(self, interval=0.05):
        self.interval = interval
        self.process = psutil.Process()
        self.stop = threading.Event()
        self.error = None
        self.baseline = self.peak = 0
        self.samples = 0

    def _sample(self):
        self.peak = max(self.peak, tree_rss(self.process))
        self.samples += 1

    def _loop(self):
        try:
            while not self.stop.wait(self.interval):
                self._sample()
        except Exception as exc:
            self.error = exc

    def __enter__(self):
        self.baseline = self.peak = tree_rss(self.process)
        self.samples = 1
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, typ, value, trace):
        self.stop.set()
        self.thread.join()
        self._sample()
        if self.error is not None and typ is None:
            raise self.error


__all__ = ["MemorySampler", "tree_rss"]
