from __future__ import annotations

import asyncio
import logging
from typing import Any

from app.callbacks import CallbackNotifier
from app.llm_adapter import LLMAdapter
from app.models import StateEvent, StepType, TaskRecord, TaskStatus, utc_now_iso
from app.storage import InMemoryStateStore
from app.task_queue import InMemoryTaskQueue
from app.tool_executor import ToolExecutor

logger = logging.getLogger(__name__)


class AgentOrchestrator:
    def __init__(
        self,
        queue: InMemoryTaskQueue,
        store: InMemoryStateStore,
        llm: LLMAdapter,
        tools: ToolExecutor,
        notifier: CallbackNotifier,
    ) -> None:
        self.queue = queue
        self.store = store
        self.llm = llm
        self.tools = tools
        self.notifier = notifier
        self._workers: list[asyncio.Task[Any]] = []
        self._running = False

    async def start(self, worker_count: int = 1) -> None:
        if self._running:
            return
        self._running = True
        for i in range(worker_count):
            self._workers.append(asyncio.create_task(self._worker_loop(i)))

    async def stop(self) -> None:
        self._running = False
        for worker in self._workers:
            worker.cancel()
        if self._workers:
            await asyncio.gather(*self._workers, return_exceptions=True)
        self._workers.clear()

    async def _worker_loop(self, worker_id: int) -> None:
        while self._running:
            task = await self.queue.dequeue()
            try:
                await self._run_task(task, worker_id)
            finally:
                self.queue.task_done()

    async def _run_task(self, task: TaskRecord, worker_id: int) -> None:
        logger.info("worker=%s task=%s started", worker_id, task.task_id)
        task.status = TaskStatus.running
        task.updated_at = utc_now_iso()
        await self.store.upsert_task(task)
        await self.store.append_event(StateEvent(task_id=task.task_id, event_type="task_started"))

        context: dict[str, Any] = {"task_id": task.task_id, "source": task.source.value, "message": task.message}

        try:
            for step in task.plan.steps:
                if step.step_type == StepType.llm:
                    output = await self.llm.infer(step.instruction, context)
                elif step.step_type == StepType.tool:
                    output = await self.tools.execute(step.tool_name or "", step.tool_args)
                elif step.step_type == StepType.summary:
                    output = {
                        "summary": self._summarize(task.step_results),
                        "steps_executed": len(task.step_results),
                    }
                else:  # pragma: no cover
                    raise ValueError(f"Unsupported step type: {step.step_type}")

                step_result = {
                    "step_id": step.step_id,
                    "step_type": step.step_type.value,
                    "instruction": step.instruction,
                    "output": output,
                }
                task.step_results.append(step_result)
                context[f"step_{len(task.step_results)}"] = step_result
                await self.store.append_event(
                    StateEvent(
                        task_id=task.task_id,
                        event_type="step_completed",
                        payload={"step_id": step.step_id, "step_type": step.step_type.value},
                    )
                )

            task.status = TaskStatus.succeeded
            task.result = {"final": task.step_results[-1]["output"], "all_steps": task.step_results}
            task.updated_at = utc_now_iso()
            await self.store.upsert_task(task)
            await self.store.append_event(StateEvent(task_id=task.task_id, event_type="task_succeeded"))
            await self.notifier.notify(
                self.notifier.task_completion_event(
                    task_id=task.task_id,
                    status=task.status,
                    result=task.result,
                    error=None,
                )
            )
        except Exception as exc:
            task.status = TaskStatus.failed
            task.error = str(exc)
            task.updated_at = utc_now_iso()
            await self.store.upsert_task(task)
            await self.store.append_event(
                StateEvent(task_id=task.task_id, event_type="task_failed", payload={"error": str(exc)})
            )
            await self.notifier.notify(
                self.notifier.task_completion_event(
                    task_id=task.task_id,
                    status=task.status,
                    result=None,
                    error=task.error,
                )
            )

    @staticmethod
    def _summarize(step_results: list[dict[str, Any]]) -> str:
        if not step_results:
            return "No steps executed."
        snippets = []
        for item in step_results[-3:]:
            snippets.append(f"{item['step_type']}: {item['output']}")
        return " | ".join(snippets)
