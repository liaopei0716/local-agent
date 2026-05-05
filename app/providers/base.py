from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from app.proxy_models import AnthropicRequest, AnthropicResponse, ProviderConfig


class BaseProvider(ABC):
    """Unified provider interface for LLM API calls."""

    name: str = ""

    def __init__(self, config: ProviderConfig) -> None:
        self.config = config

    @abstractmethod
    async def chat_completions(
        self, request: AnthropicRequest
    ) -> AnthropicResponse:
        """Send a chat completion request and return the response."""
        raise NotImplementedError

    @abstractmethod
    async def chat_completions_stream(
        self, request: AnthropicRequest
    ) -> Any:
        """Send a streaming chat completion request and yield SSE events."""
        raise NotImplementedError

    @property
    def supports_streaming(self) -> bool:
        """Whether this provider supports streaming responses."""
        return True
