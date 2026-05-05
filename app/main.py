from __future__ import annotations

import logging

from fastapi import FastAPI, HTTPException

from app.callbacks import CallbackNotifier
from app.config import settings
from app.llm_adapter import build_llm_adapter
from app.message_router import MessageRouter
from app.models import CallbackRegistration, IncomingMessage, StateEvent, TaskRecord
from app.orchestrator import AgentOrchestrator
from app.storage import InMemoryStateStore
from app.task_queue import InMemoryTaskQueue
from app.tool_executor import build_default_tool_executor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)

app = FastAPI(title="Cloud Message-Driven Agent Platform", version="0.1.0")

store = InMemoryStateStore()
queue = InMemoryTaskQueue()
router = MessageRouter()
llm_adapter = build_llm_adapter()
tool_executor = build_default_tool_executor()
notifier = CallbackNotifier(store)
orchestrator = AgentOrchestrator(queue=queue, store=store, llm=llm_adapter, tools=tool_executor, notifier=notifier)


@app.on_event("startup")
async def startup_event() -> None:
    await orchestrator.start(worker_count=settings.worker_count)


@app.on_event("shutdown")
async def shutdown_event() -> None:
    await orchestrator.stop()


@app.post("/callbacks/register")
async def register_callback(payload: CallbackRegistration) -> dict:
    await store.register_callback(payload.url)
    return {"ok": True, "registered": payload.url}


@app.post("/webhook/messages")
async def receive_message(message: IncomingMessage) -> dict:
    plan = router.build_plan(message)
    task = TaskRecord(task_id=plan.task_id, source=message.source, message=message.content, plan=plan)
    await store.upsert_task(task)
    await store.append_event(StateEvent(task_id=task.task_id, event_type="task_received"))
    await queue.enqueue(task)
    await store.append_event(StateEvent(task_id=task.task_id, event_type="task_queued"))
    return {"task_id": task.task_id, "status": task.status}


@app.get("/tasks/{task_id}")
async def get_task(task_id: str) -> dict:
    task = await store.get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")
    events = await store.list_events(task_id)
    return {"task": task.model_dump(), "events": [e.model_dump() for e in events]}


@app.get("/health")
async def health() -> dict:
    return {"ok": True, "tools": tool_executor.list_tool_names(), "llm_adapter": settings.llm_adapter}
