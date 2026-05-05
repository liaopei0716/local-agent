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


class DeepSeekProvider(BaseProvider):
    """Provider for DeepSeek API (OpenAI-compatible with special reasoning support)."""

    name = "deepseek"

    def __init__(self, config: ProviderConfig) -> None:
        super().__init__(config)
        self._client = httpx.AsyncClient(timeout=config.api_timeout_ms / 1000 if config.api_timeout_ms else 60.0)

    async def chat_completions(self, request: AnthropicRequest) -> AnthropicResponse:
        """Send a chat completion request to DeepSeek API."""
        deepseek_request = self._convert_to_deepseek_format(request)

        response = await self._client.post(
            self.config.api_base_url,
            headers=self._build_headers(),
            json=deepseek_request,
        )
        response.raise_for_status()
        deepseek_response = response.json()

        return self._convert_from_deepseek_format(deepseek_response, request.model)

    async def chat_completions_stream(self, request: AnthropicRequest) -> Any:
        """Send a streaming chat completion request."""
        deepseek_request = self._convert_to_deepseek_format(request)
        deepseek_request["stream"] = True

        async with self._client.stream(
            "POST",
            self.config.api_base_url,
            headers=self._build_headers(),
            json=deepseek_request,
        ) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if line.startswith("data: "):
                    data = line[6:]
                    if data.strip() == "[DONE]":
                        yield "data: [DONE]\n\n"
                    else:
                        import json
                        try:
                            chunk = json.loads(data)
                            sse_event = self._convert_stream_chunk(chunk)
                            yield f"data: {json.dumps(sse_event)}\n\n"
                        except json.JSONDecodeError:
                            continue

    def _build_headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.config.api_key}",
        }
        return headers

    def _convert_to_deepseek_format(self, request: AnthropicRequest) -> dict[str, Any]:
        """Convert Anthropic request to DeepSeek format."""
        messages = []

        # Handle system prompt
        system_prompt = ""
        if request.system:
            if isinstance(request.system, str):
                system_prompt = request.system
            elif isinstance(request.system, list):
                for item in request.system:
                    if isinstance(item, dict) and item.get("type") == "text":
                        system_prompt += item.get("text", "")

        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        # Convert messages
        for msg in request.messages:
            if isinstance(msg.content, str):
                messages.append({"role": msg.role, "content": msg.content})
            elif isinstance(msg.content, list):
                content_parts = []
                for part in msg.content:
                    if part.get("type") == "text":
                        content_parts.append({"type": "text", "text": part.get("text", "")})
                messages.append({"role": msg.role, "content": content_parts})

        # Build request
        deepseek_request = {
            "model": request.model,
            "messages": messages,
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
            "top_p": request.top_p,
        }

        if request.tools:
            deepseek_request["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.input_schema,
                    }
                }
                for tool in request.tools
            ]

        return deepseek_request

    def _convert_from_deepseek_format(self, response: dict[str, Any], model: str) -> AnthropicResponse:
        """Convert DeepSeek response to Anthropic format."""
        choice = response.get("choices", [{}])[0]
        message = choice.get("message", {})

        content_blocks = []
        content_text = message.get("content", "")
        reasoning_content = message.get("reasoning_content", "")

        # Handle reasoning content if present
        if reasoning_content:
            content_blocks.append(
                AnthropicContentBlock(type="text", text=f"[THINKING]{reasoning_content}[/THINKING]\n\n{content_text}")
            )
        elif content_text:
            content_blocks.append(
                AnthropicContentBlock(type="text", text=content_text)
            )

        if message.get("tool_calls"):
            for tool_call in message["tool_calls"]:
                function_data = tool_call.get("function", {})
                import json
                try:
                    tool_input = json.loads(function_data.get("arguments", "{}"))
                except json.JSONDecodeError:
                    tool_input = {}

                content_blocks.append(
                    AnthropicContentBlock(
                        type="tool_use",
                        tool_use=AnthropicToolUse(
                            id=tool_call.get("id", ""),
                            name=function_data.get("name", ""),
                            input=tool_input,
                        ),
                    )
                )

        usage_data = response.get("usage", {})
        usage = AnthropicUsage(
            input_tokens=usage_data.get("prompt_tokens", 0),
            output_tokens=usage_data.get("completion_tokens", 0),
        )

        stop_reason = None
        finish_reason = choice.get("finish_reason")
        if finish_reason == "stop":
            stop_reason = "end_turn"
        elif finish_reason == "tool_calls":
            stop_reason = "tool_use"
        elif finish_reason == "length":
            stop_reason = "max_tokens"

        return AnthropicResponse(
            id=response.get("id", ""),
            model=model,
            content=content_blocks,
            stop_reason=stop_reason,
            usage=usage,
        )

    def _convert_stream_chunk(self, chunk: dict[str, Any]) -> dict[str, Any]:
        """Convert DeepSeek streaming chunk to Anthropic SSE format."""
        choice = chunk.get("choices", [{}])[0]
        delta = choice.get("delta", {})
        finish_reason = choice.get("finish_reason")

        event = {
            "type": "content_block_delta",
            "delta": {"type": "text_delta", "text": delta.get("content", "")},
        }

        if finish_reason:
            event["type"] = "message_delta"
            event["delta"] = {"stop_reason": finish_reason, "stop_sequence": None}

        return event
