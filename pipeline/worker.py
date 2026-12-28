"""The one thread that is allowed to touch PyMuPDF and the OCR models.

PyMuPDF is not thread-safe, not even across separate documents, so every call
to it goes through this worker. Work the user is waiting for (opening a file,
showing a page) is queued with ``urgent`` and goes ahead of page reading, so a
click never waits behind a long batch - only behind the page being read now.

Both queues offer ``submit``, which is all ``loop.run_in_executor`` needs.
"""

import itertools
import queue
import threading
from concurrent.futures import Executor, Future


class PriorityWorker(Executor):
    def __init__(self, name: str = "ocr-worker") -> None:
        self._queue = queue.PriorityQueue()
        self._order = itertools.count()
        self._name = name
        self._thread = None
        self._start = threading.Lock()
        self.urgent = _Urgent(self)

    def submit(self, fn, /, *args, **kwargs) -> Future:
        return self.submit_at(1, fn, *args, **kwargs)

    def submit_at(self, priority: int, fn, /, *args, **kwargs) -> Future:
        future = Future()
        self._queue.put((priority, next(self._order), future, fn, args, kwargs))
        if self._thread is None:
            with self._start:
                if self._thread is None:
                    self._thread = threading.Thread(
                        target=self._run, name=self._name + "_0", daemon=True)
                    self._thread.start()
        return future

    def _run(self) -> None:
        while True:
            _, _, future, fn, args, kwargs = self._queue.get()
            if not future.set_running_or_notify_cancel():
                continue
            try:
                result = fn(*args, **kwargs)
            except BaseException as exc:
                future.set_exception(exc)
            else:
                future.set_result(result)
            # Do not keep the last page's image alive while idle.
            future = fn = args = kwargs = result = None


class _Urgent(Executor):
    def __init__(self, worker: PriorityWorker) -> None:
        self._worker = worker

    def submit(self, fn, /, *args, **kwargs) -> Future:
        return self._worker.submit_at(0, fn, *args, **kwargs)
