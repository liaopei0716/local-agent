from __future__ import annotations

from typing import Any

from app.proxy_models import AnthropicRequest, AnthropicResponse
from app.transformers.base import BaseTransformer, TransformerContext


class MaxTokenTransformer(BaseTransformer):
    """Transformer to enforce max token limits."""

    name = "maxtoken"

    def __init__(self, max_tokens: int = 4096) -> None:
        self._max_tokens = max_tokens

    async def transform_request_in(
        self, request: AnthropicRequest, context: TransformerContext
    ) -> dict[str, Any]:
        """Enforce max token limit on request."""
        request_data = request.model_dump()
        if request_data.get("max_tokens", 0) > self._max_tokens:
            request_data["max_tokens"] = self._max_tokens
        return request_data

    async def transform_response_in(
        self, response: Any, context: TransformerContext
    ) -> Any:
        return response

    async def transform_response_out(
        self, response: Any, context: TransformerContext
    ) -> AnthropicResponse:
        if isinstance(response, AnthropicResponse):
            return response
        return AnthropicResponse(
            id=str(response.get("id", "")),
            content=[],
            model=context.model_name,
        )


class ToolUseTransformer(BaseTransformer):
    """Transformer to enhance tool use capabilities."""

    name = "tooluse"

    async def transform_request_in(
        self, request: AnthropicRequest, context: TransformerContext
    ) -> dict[str, Any]:
        """Ensure tools are properly formatted."""
        request_data = request.model_dump()

        # Add tool_choice if not present and tools exist
        if request_data.get("tools") and not request_data.get("tool_choice"):
            request_data["tool_choice"] = {"type": "auto"}

        return request_data

    async def transform_response_in(
        self, response: Any, context: TransformerContext
    ) -> Any:
        return response

    async def transform_response_out(
        self, response: Any, context: TransformerContext
    ) -> AnthropicResponse:
        if isinstance(response, AnthropicResponse):
            return response
        return AnthropicResponse(
            id=str(response.get("id", "")),
            content=[],
            model=context.model_name,
        )


class ReasoningTransformer(BaseTransformer):
    """Transformer to handle reasoning/thinking content."""

    name = "reasoning"

    async def transform_request_in(
        self, request: AnthropicRequest, context: TransformerContext
    ) -> dict[str, Any]:
        """Add reasoning parameters if present in context."""
        request_data = request.model_dump()

        if context.metadata.get("thinking_enabled"):
            request_data["thinking"] = {
                "type": "enabled",
                "budget_tokens": context.metadata.get("thinking_budget", 1024),
            }

        return request_data

    async def transform_response_in(
        self, response: Any, context: TransformerContext
    ) -> Any:
        return response

    async def transform_response_out(
        self, response: Any, context: TransformerContext
    ) -> AnthropicResponse:
        if isinstance(response, AnthropicResponse):
            return response
        return AnthropicResponse(
            id=str(response.get("id", "")),
            content=[],
            model=context.model_name,
        )


class EnhanceToolTransformer(BaseTransformer):
    """Transformer to enhance tool descriptions and schemas."""

    name = "enhancetool"

    async def transform_request_in(
        self, request: AnthropicRequest, context: TransformerContext
    ) -> dict[str, Any]:
        """Enhance tool definitions for better model understanding."""
        request_data = request.model_dump()

        for tool in request_data.get("tools", []):
            if isinstance(tool, dict):
                func_def = tool.get("function", tool)
                if func_def.get("name"):
                    # Add helpful prefixes to descriptions
                    if not func_def.get("description"):
                        func_def["description"] = f"Execute the {func_def['name']} tool"

        return request_data

    async def transform_response_in(
        self, response: Any, context: TransformerContext
    ) -> Any:
        return response

    async def transform_response_out(
        self, response: Any, context: TransformerContext
    ) -> AnthropicResponse:
        if isinstance(response, AnthropicResponse):
            return response
        return AnthropicResponse(
            id=str(response.get("id", "")),
            content=[],
            model=context.model_name,
        )
