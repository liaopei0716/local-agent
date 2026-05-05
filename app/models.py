from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class AnthropicUsage(BaseModel):
    """Token usage information from LLM responses."""
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0


class MessageSource(str, Enum):
    user = "user"
    system = "system"


class TaskStatus(str, Enum):
    queued = "queued"
    running = "running"
    succeeded = "succeeded"
    failed = "failed"


class StepType(str, Enum):
    llm = "llm"
    tool = "tool"
    summary = "summary"


class IncomingMessage(BaseModel):
    source: MessageSource
    content: str = Field(min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)


class TaskStep(BaseModel):
    step_id: str = Field(default_factory=lambda: str(uuid4()))
    step_type: StepType
    instruction: str
    tool_name: str | None = None
    tool_args: dict[str, Any] = Field(default_factory=dict)


class TaskPlan(BaseModel):
    task_id: str = Field(default_factory=lambda: str(uuid4()))
    steps: list[TaskStep]


class TaskRecord(BaseModel):
    task_id: str
    source: MessageSource
    message: str
    status: TaskStatus = TaskStatus.queued
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)
    plan: TaskPlan
    step_results: list[dict[str, Any]] = Field(default_factory=list)
    result: dict[str, Any] | None = None
    error: str | None = None


class StateEvent(BaseModel):
    task_id: str
    event_type: Literal[
        "task_received",
        "task_queued",
        "task_started",
        "step_completed",
        "task_succeeded",
        "task_failed",
        "callback_sent",
        "callback_failed",
    ]
    timestamp: str = Field(default_factory=utc_now_iso)
    payload: dict[str, Any] = Field(default_factory=dict)


class CallbackRegistration(BaseModel):
    url: str = Field(min_length=1)


class CallbackEvent(BaseModel):
    task_id: str
    status: TaskStatus
    result: dict[str, Any] | None = None
    error: str | None = None

