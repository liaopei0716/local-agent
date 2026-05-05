from __future__ import annotations

import logging
from typing import Any

import httpx

from app.proxy_models import (
    AnthropicContentBlock,
    AnthropicRequest,
    AnthropicResponse,
    AnthropicToolUse,
    AnthropicUsage,
    ProviderConfig,
)
from app.providers.base import BaseProvider

logger = logging.getLogger(__name__)


class AnthropicProvider(BaseProvider):
    """Direct Anthropic API provider."""

    name = "anthropic"

    def __init__(self, config: ProviderConfig) -> None:
        super().__init__(config)
        base_url = config.api_base_url.rstrip("/messages").rstrip("/v1")
        self._client = httpx.AsyncClient(
            base_url=base_url,
            timeout=config.api_timeout_ms / 1000 if config.api_timeout_ms else 60.0,
        )

    async def chat_completions(self, request: AnthropicRequest) -> AnthropicResponse:
        """Send a chat completion request to Anthropic API."""
        response = await self._client.post(
            "/v1/messages",
            headers=self._build_headers(),
            json=request.model_dump(),
        )
        response.raise_for_status()
        data = response.json()

        content_blocks = []
        for block in data.get("content", []):
            if block.get("type") == "text":
                content_blocks.append(
                    AnthropicContentBlock(type="text", text=block.get("text", ""))
                )
            elif block.get("type") == "tool_use":
                content_blocks.append(
                    AnthropicContentBlock(
                        type="tool_use",
                        tool_use=AnthropicToolUse(
                            id=block.get("id", ""),
                            name=block.get("name", ""),
                            input=block.get("input", {}),
                        ),
                    )
                )

        usage_data = data.get("usage", {})
        usage = AnthropicUsage(
            input_tokens=usage_data.get("input_tokens", 0),
            output_tokens=usage_data.get("output_tokens", 0),
            cache_read_input_tokens=usage_data.get("cache_read_input_tokens", 0),
            cache_creation_input_tokens=usage_data.get("cache_creation_input_tokens", 0),
        )

        return AnthropicResponse(
            id=data.get("id", ""),
            model=data.get("model", request.model),
            content=content_blocks,
            stop_reason=data.get("stop_reason"),
            stop_sequence=data.get("stop_sequence"),
            usage=usage,
        )

    async def chat_completions_stream(self, request: AnthropicRequest) -> Any:
        """Send a streaming chat completion request to Anthropic API."""
        request_data = request.model_dump()
        request_data["stream"] = True

        async with self._client.stream(
            "POST",
            "/v1/messages",
            headers=self._build_headers(),
            json=request_data,
        ) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if line.startswith("data: "):
                    yield line + "\n\n"

    def _build_headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "x-api-key": self.config.api_key,
            "anthropic-version": "2023-06-01",
        }
        return headers
