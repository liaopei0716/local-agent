from __future__ import annotations

import asyncio
import logging
from collections import defaultdict

from app.models import StateEvent, TaskRecord

logger = logging.getLogger(__name__)


class InMemoryStateStore:
    def __init__(self) -> None:
        self._tasks: dict[str, TaskRecord] = {}
        self._events_by_task: dict[str, list[StateEvent]] = defaultdict(list)
        self._callbacks: set[str] = set()
        self._lock = asyncio.Lock()

    async def upsert_task(self, task: TaskRecord) -> None:
        async with self._lock:
            self._tasks[task.task_id] = task

    async def get_task(self, task_id: str) -> TaskRecord | None:
        async with self._lock:
            task = self._tasks.get(task_id)
            return task.model_copy(deep=True) if task else None

    async def append_event(self, event: StateEvent) -> None:
        logger.info(
            "event=%s task_id=%s payload=%s",
            event.event_type,
            event.task_id,
            event.payload,
        )
        async with self._lock:
            self._events_by_task[event.task_id].append(event)

    async def list_events(self, task_id: str) -> list[StateEvent]:
        async with self._lock:
            return [e.model_copy(deep=True) for e in self._events_by_task.get(task_id, [])]

    async def register_callback(self, url: str) -> None:
        async with self._lock:
            self._callbacks.add(url)

    async def list_callbacks(self) -> list[str]:
        async with self._lock:
            return sorted(self._callbacks)
