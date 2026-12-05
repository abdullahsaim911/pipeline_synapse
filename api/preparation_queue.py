"""Priority-aware queue used between the three explanation preparation workers."""

from __future__ import annotations

import queue
import time
from datetime import datetime


class _PreparationQueue(queue.Queue):
    """Stable priority at dispatch, including promotion of already queued work."""

    def __init__(self, priorities, maxsize=0, wait_for_priority=False, priority_order=None, deferred=None, completed=None):
        self.priorities = priorities
        self.priority_order = priority_order if priority_order is not None else {}
        self.deferred = deferred if deferred is not None else set()
        self.completed = completed if completed is not None else set()
        self.wait_for_priority = wait_for_priority
        super().__init__(maxsize)

    def get(self, block=True, timeout=None):
        # Keep synthesis available for an explicit request whose evidence is
        # still preparing, rather than starting another background generation.
        if not self.wait_for_priority or not block:
            return super().get(block, timeout)
        deadline = time.monotonic() + timeout if timeout is not None else None
        with self.not_empty:
            while True:
                foreground = any(item is not None and getattr(item, "job", item).key in self.priorities for item in self.queue)
                stopping = any(item is None for item in self.queue)
                runnable_priority = self.priorities - self.deferred - self.completed
                if self._qsize() and (not runnable_priority or foreground or stopping):
                    item = self._get()
                    self.not_full.notify()
                    return item
                remaining = deadline - time.monotonic() if deadline is not None else 0.1
                if deadline is not None and remaining <= 0:
                    raise queue.Empty
                self.not_empty.wait(min(remaining, 0.1))

    def displace_background(self):
        """Move one ready background checkpoint out to make room for a request."""
        with self.mutex:
            for item in reversed(self.queue):
                if item is not None and item.job.key not in self.priorities:
                    self.queue.remove(item)
                    self.unfinished_tasks -= 1
                    if not self.unfinished_tasks:
                        self.all_tasks_done.notify_all()
                    self.not_full.notify()
                    return item
        return None

    def _get(self):
        candidates = [item for item in self.queue if item is not None
            and getattr(item, "job", item).key in self.priorities]
        if candidates:
            item = min(candidates, key=lambda entry: self.priority_order.get(
                getattr(entry, "job", entry).key, datetime.max))
            self.queue.remove(item)
            return item
        return super()._get()
