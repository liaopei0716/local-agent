from __future__ import annotations

from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from app.models import AnthropicUsage


# --------------- Configuration Models ---------------


class ProviderConfig(BaseModel):
    """Configuration for a single LLM provider."""
    name: str
    api_base_url: str
    api_key: str = ""
    models: list[str] = Field(default_factory=list)
    transformer: dict[str, Any] = Field(default_factory=dict)


class RouterConfig(BaseModel):
    """Routing rules for scenario-based model selection."""
    default: str = Field(default="", description="provider,model")
    background: str = Field(default="", description="provider,model")
    think: str = Field(default="", description="provider,model")
    longContext: str = Field(default="", description="provider,model")
    longContextThreshold: int = Field(default=60000)
    webSearch: str = Field(default="", description="provider,model")
    image: str = Field(default="", description="provider,model")


class ProxyConfig(BaseModel):
    """Top-level configuration for the API proxy layer."""
    host: str = "0.0.0.0"
    port: int = 8080
    apikey: str = ""
    proxy_url: str = ""
    log: bool = True
    log_level: str = "debug"
    api_timeout_ms: int = 600000
    non_interactive_mode: bool = False
    providers: list[ProviderConfig] = Field(default_factory=list)
    router: RouterConfig = Field(default_factory=RouterConfig)


# --------------- Unified Request/Response Models ---------------


class UnifiedMessage(BaseModel):
    role: str
    content: str | list[dict[str, Any]]


class UnifiedTool(BaseModel):
    name: str
    description: str = ""
    input_schema: dict[str, Any] = Field(default_factory=dict)


class UnifiedChatRequest(BaseModel):
    messages: list[UnifiedMessage]
    model: str
    max_tokens: int = 4096
    temperature: float = 1.0
    stream: bool = False
    tools: list[UnifiedTool] = Field(default_factory=list)
    tool_choice: dict[str, Any] = Field(default_factory=dict)
    reasoning: dict[str, Any] = Field(default_factory=dict)


class UnifiedContentBlock(BaseModel):
    type: str
    text: str = ""
    tool_use: dict[str, Any] | None = None


class UnifiedChatResponse(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    model: str = ""
    content: list[UnifiedContentBlock]
    stop_reason: str | None = None
    usage: AnthropicUsage = Field(default_factory=AnthropicUsage)


# --------------- Anthropic-API-Compatible Models ---------------


class AnthropicMessage(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str | list[dict[str, Any]]


class AnthropicTool(BaseModel):
    name: str
    description: str = ""
    input_schema: dict[str, Any] = Field(default_factory=dict)


class AnthropicToolUse(BaseModel):
    id: str
    name: str
    input: dict[str, Any]


class AnthropicContentBlock(BaseModel):
    type: Literal["text", "tool_use"]
    text: str = ""
    tool_use: AnthropicToolUse | None = None


class AnthropicRequest(BaseModel):
    model: str
    max_tokens: int = 4096
    messages: list[AnthropicMessage]
    system: str | list[dict[str, Any]] = ""
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0
    stream: bool = False
    tools: list[AnthropicTool] = Field(default_factory=list)
    tool_choice: dict[str, Any] = Field(default_factory=dict)
    stop_sequences: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class AnthropicResponse(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    type: str = "message"
    role: str = "assistant"
    content: list[AnthropicContentBlock]
    model: str = ""
    stop_reason: str | None = None
    stop_sequence: str | None = None
    usage: AnthropicUsage = Field(default_factory=AnthropicUsage)


class AnthropicStreamEvent(BaseModel):
    type: str
    index: int | None = None
    delta: dict[str, Any] = Field(default_factory=dict)
    message: dict[str, Any] = Field(default_factory=dict)
    content_block: dict[str, Any] = Field(default_factory=dict)
    usage: AnthropicUsage = Field(default_factory=AnthropicUsage)
