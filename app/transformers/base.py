from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from app.proxy_models import AnthropicRequest, AnthropicResponse, UnifiedChatRequest, UnifiedChatResponse


class TransformerContext:
    """Context passed through the transformer pipeline."""

    def __init__(self) -> None:
        self.provider_name: str = ""
        self.model_name: str = ""
        self.scenario: str = "default"
        self.metadata: dict[str, Any] = {}


class BaseTransformer(ABC):
    """Base interface for request/response transformers."""

    name: str = ""

    @abstractmethod
    async def transform_request_in(
        self,
        request: AnthropicRequest,
        context: TransformerContext,
    ) -> dict[str, Any]:
        """Transform outgoing request from Anthropic format to provider format."""
        raise NotImplementedError

    @abstractmethod
    async def transform_response_in(
        self,
        response: Any,
        context: TransformerContext,
    ) -> Any:
        """Transform incoming response from provider format."""
        raise NotImplementedError

    async def transform_response_out(
        self,
        response: Any,
        context: TransformerContext,
    ) -> AnthropicResponse:
        """Transform response back to Anthropic-compatible format."""
        raise NotImplementedError

    async def transform_stream_chunk(
        self,
        chunk: Any,
        context: TransformerContext,
    ) -> dict[str, Any]:
        """Transform a single streaming response chunk to Anthropic SSE format."""
        raise NotImplementedError


class TransformerPipeline:
    """Chain of transformers applied in sequence."""

    def __init__(self) -> None:
        self._transformers: list[BaseTransformer] = []

    def add(self, transformer: BaseTransformer) -> None:
        """Add a transformer to the pipeline."""
        self._transformers.append(transformer)

    def get_transformer(self, name: str) -> BaseTransformer | None:
        """Get a transformer by name."""
        for t in self._transformers:
            if t.name == name:
                return t
        return None

    async def transform_request(
        self,
        request: AnthropicRequest,
        context: TransformerContext,
    ) -> dict[str, Any]:
        """Apply all transformers in sequence to the request."""
        current: dict[str, Any] = request.model_dump()
        for transformer in self._transformers:
            current = await transformer.transform_request_in(
                request, context
            )
        return current

    async def transform_response(
        self,
        response: Any,
        context: TransformerContext,
    ) -> AnthropicResponse:
        """Apply all transformers in sequence to the response."""
        current = response
        for transformer in self._transformers:
            current = await transformer.transform_response_out(
                current, context
            )
        return current
