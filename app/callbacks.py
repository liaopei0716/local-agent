from __future__ import annotations

import logging

import httpx

from app.config import settings
from app.models import CallbackEvent, StateEvent, TaskStatus
from app.storage import InMemoryStateStore

logger = logging.getLogger(__name__)


class CallbackNotifier:
    def __init__(self, store: InMemoryStateStore) -> None:
        self.store = store

    async def notify(self, event: CallbackEvent) -> None:
        callbacks = await self.store.list_callbacks()
        if not callbacks:
            return
        async with httpx.AsyncClient(timeout=settings.callback_timeout_seconds) as client:
            for url in callbacks:
                try:
                    response = await client.post(url, json=event.model_dump())
                    response.raise_for_status()
                    await self.store.append_event(
                        StateEvent(
                            task_id=event.task_id,
                            event_type="callback_sent",
                            payload={"url": url, "status_code": response.status_code},
                        )
                    )
                except Exception as exc:  # pragma: no cover
                    logger.exception("Failed callback delivery: %s", exc)
                    await self.store.append_event(
                        StateEvent(
                            task_id=event.task_id,
                            event_type="callback_failed",
                            payload={"url": url, "error": str(exc)},
                        )
                    )

    @staticmethod
    def task_completion_event(task_id: str, status: TaskStatus, result: dict | None, error: str | None) -> CallbackEvent:
        return CallbackEvent(task_id=task_id, status=status, result=result, error=error)
