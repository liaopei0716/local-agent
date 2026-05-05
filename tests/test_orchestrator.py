import asyncio

import pytest

from app.callbacks import CallbackNotifier
from app.llm_adapter import EchoLLMAdapter
from app.message_router import MessageRouter
from app.models import IncomingMessage, MessageSource, StateEvent, TaskRecord, TaskStatus
from app.orchestrator import AgentOrchestrator
from app.storage import InMemoryStateStore
from app.task_queue import InMemoryTaskQueue
from app.tool_executor import build_default_tool_executor


@pytest.mark.asyncio
async def test_orchestrator_executes_calc_task():
    store = InMemoryStateStore()
    queue = InMemoryTaskQueue()
    orchestrator = AgentOrchestrator(
        queue=queue,
        store=store,
        llm=EchoLLMAdapter(),
        tools=build_default_tool_executor(),
        notifier=CallbackNotifier(store),
    )
    await orchestrator.start(worker_count=1)
    try:
        router = MessageRouter()
        message = IncomingMessage(source=MessageSource.user, content="/calc 2 + 3")
        plan = router.build_plan(message)
        task = TaskRecord(task_id=plan.task_id, source=message.source, message=message.content, plan=plan)
        await store.upsert_task(task)
        await store.append_event(StateEvent(task_id=task.task_id, event_type="task_received"))
        await queue.enqueue(task)
        await asyncio.sleep(0.2)
        loaded = await store.get_task(task.task_id)
        assert loaded is not None
        assert loaded.status == TaskStatus.succeeded
        assert loaded.result is not None
        assert loaded.result["all_steps"][0]["output"]["value"] == 5
    finally:
        await orchestrator.stop()
