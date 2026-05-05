from __future__ import annotations

import asyncio

from app.models import TaskRecord


class InMemoryTaskQueue:
    def __init__(self) -> None:
        self._queue: asyncio.Queue[TaskRecord] = asyncio.Queue()

    async def enqueue(self, task: TaskRecord) -> None:
        await self._queue.put(task)

    async def dequeue(self) -> TaskRecord:
        return await self._queue.get()

    def task_done(self) -> None:
        self._queue.task_done()
