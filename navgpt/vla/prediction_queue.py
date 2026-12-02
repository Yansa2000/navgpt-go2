"""Cancellable, deadline-bounded admission to a stateful inference worker."""
from contextlib import contextmanager
import threading
import time


class PredictionCancelled(RuntimeError):
    pass


class PredictionQueue:
    def __init__(self):
        self.condition = threading.Condition()
        self.active = False
        self.epochs = {}
        self.blocked = set()
        self.cancelled = set()

    def cancel(self, task_id, request_ids):
        with self.condition:
            self.epochs[task_id] = self.epochs.get(task_id, 0) + 1
            self.blocked.add(task_id)
            self.cancelled.update((task_id, request_id) for request_id in request_ids)
            self.condition.notify_all()

    @contextmanager
    def enter(self, task_id=None, request_id=None, timeout=300., reset=False):
        deadline = time.monotonic() + timeout
        with self.condition:
            epoch = self.epochs.get(task_id, 0)

            def check():
                if (epoch != self.epochs.get(task_id, 0)
                        or (task_id, request_id) in self.cancelled
                        or (task_id in self.blocked and not reset)):
                    raise PredictionCancelled('prediction task or request cancelled')
                if time.monotonic() >= deadline:
                    raise PredictionCancelled('prediction request deadline exceeded')

            while True:
                check()
                if not self.active:
                    self.active = True
                    if reset:
                        self.blocked.discard(task_id)
                    break
                self.condition.wait(max(0., deadline-time.monotonic()))
        try:
            yield check
            with self.condition:
                check()  # Never publish a cancelled or expired inference result.
        finally:
            with self.condition:
                self.active = False
                self.condition.notify_all()
