from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse

from app.api_proxy import APIProxy
from app.callbacks import CallbackNotifier
from app.config import settings
from app.llm_adapter import build_llm_adapter
from app.message_router import MessageRouter
from app.models import CallbackRegistration, IncomingMessage, StateEvent, TaskRecord
from app.orchestrator import AgentOrchestrator
from app.proxy_models import AnthropicRequest, AnthropicResponse
from app.storage import InMemoryStateStore
from app.task_queue import InMemoryTaskQueue
from app.tool_executor import build_default_tool_executor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)

app = FastAPI(title="Cloud Message-Driven Agent Platform", version="0.2.0")

# Initialize original components
store = InMemoryStateStore()
queue = InMemoryTaskQueue()
router = MessageRouter()
llm_adapter = build_llm_adapter()
tool_executor = build_default_tool_executor()
notifier = CallbackNotifier(store)
orchestrator = AgentOrchestrator(queue=queue, store=store, llm=llm_adapter, tools=tool_executor, notifier=notifier)

# Initialize API proxy for multi-provider routing
api_proxy = APIProxy()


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


# API Proxy routes for multi-provider routing
@app.post("/v1/messages")
async def v1_messages(request: Request) -> Any:
    """Handle Anthropic-compatible chat completions with multi-provider routing."""
    try:
        body = await request.json()
        anthropic_request = AnthropicRequest(**body)

        if anthropic_request.stream:
            async def stream_generator():
                async for chunk in api_proxy.process_stream_request(anthropic_request):
                    yield chunk

            return StreamingResponse(
                stream_generator(),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                },
            )
        else:
            response = await api_proxy.process_request(anthropic_request)
            return response.model_dump()
    except Exception as e:
        logging.exception("Error processing request")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/config")
async def get_config() -> dict:
    """Get current configuration."""
    return api_proxy.config_manager.get_config().model_dump()


@app.post("/api/reload")
async def reload_config() -> dict:
    """Reload configuration."""
    api_proxy.config_manager.reload()
    return {"status": "Configuration reloaded"}
