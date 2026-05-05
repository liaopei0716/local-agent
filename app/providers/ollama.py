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


class OllamaProvider(BaseProvider):
    """Provider for local Ollama API."""

    name = "ollama"

    def __init__(self, config: ProviderConfig) -> None:
        super().__init__(config)
        # Ollama base URL without /v1/chat/completions suffix
        base_url = config.api_base_url.rstrip("/v1/chat/completions").rstrip("/api/chat")
        self._client = httpx.AsyncClient(
            base_url=base_url,
            timeout=config.api_timeout_ms / 1000 if config.api_timeout_ms else 120.0,
        )

    async def chat_completions(self, request: AnthropicRequest) -> AnthropicResponse:
        """Send a chat completion request to Ollama."""
        ollama_request = self._convert_to_ollama_format(request)

        response = await self._client.post(
            "/api/chat",
            json=ollama_request,
        )
        response.raise_for_status()
        ollama_response = response.json()

        return self._convert_from_ollama_format(ollama_response, request.model)

    async def chat_completions_stream(self, request: AnthropicRequest) -> Any:
        """Send a streaming chat completion request to Ollama."""
        ollama_request = self._convert_to_ollama_format(request)
        ollama_request["stream"] = True

        async with self._client.stream(
            "POST",
            "/api/chat",
            json=ollama_request,
        ) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line:
                    continue
                import json
                try:
                    chunk = json.loads(line)
                    sse_event = self._convert_stream_chunk(chunk)
                    yield f"data: {json.dumps(sse_event)}\n\n"
                    if chunk.get("done", False):
                        yield "data: [DONE]\n\n"
                        break
                except json.JSONDecodeError:
                    continue

    def _convert_to_ollama_format(self, request: AnthropicRequest) -> dict[str, Any]:
        """Convert Anthropic request to Ollama format."""
        messages = []

        # Handle system prompt
        if request.system:
            if isinstance(request.system, str):
                messages.append({"role": "system", "content": request.system})
            elif isinstance(request.system, list):
                system_text = ""
                for item in request.system:
                    if isinstance(item, dict) and item.get("type") == "text":
                        system_text += item.get("text", "")
                if system_text:
                    messages.append({"role": "system", "content": system_text})

        # Convert messages
        for msg in request.messages:
            if isinstance(msg.content, str):
                messages.append({"role": msg.role, "content": msg.content})
            elif isinstance(msg.content, list):
                # Combine all text content
                text_parts = []
                for part in msg.content:
                    if part.get("type") == "text":
                        text_parts.append(part.get("text", ""))
                messages.append({"role": msg.role, "content": "\n".join(text_parts)})

        # Build request
        ollama_request = {
            "model": request.model,
            "messages": messages,
            "options": {
                "temperature": request.temperature,
                "top_p": request.top_p,
                "num_predict": request.max_tokens,
            },
        }

        # Ollama doesn't support tools in the same way, but we can mention them in system prompt
        if request.tools:
            tool_descriptions = "\n".join(
                f"- {tool.name}: {tool.description}" for tool in request.tools
            )
            system_msg = f"Available tools:\n{tool_descriptions}"
            # Prepend to first user message or add as system
            if messages and messages[0]["role"] == "system":
                messages[0]["content"] += "\n\n" + system_msg
            else:
                messages.insert(0, {"role": "system", "content": system_msg})

        if request.stop_sequences:
            ollama_request["options"]["stop"] = request.stop_sequences

        return ollama_request

    def _convert_from_ollama_format(self, response: dict[str, Any], model: str) -> AnthropicResponse:
        """Convert Ollama response to Anthropic format."""
        message = response.get("message", {})
        content_text = message.get("content", "")

        content_blocks = []
        if content_text:
            content_blocks.append(
                AnthropicContentBlock(type="text", text=content_text)
            )

        # Ollama doesn't provide detailed token counts in the same format
        eval_count = response.get("eval_count", 0)
        prompt_eval_count = response.get("prompt_eval_count", 0)
        usage = AnthropicUsage(
            input_tokens=prompt_eval_count,
            output_tokens=eval_count,
        )

        stop_reason = "end_turn"
        if response.get("done", False):
            stop_reason = "end_turn"

        return AnthropicResponse(
            id=f"ollama-{model}",
            model=model,
            content=content_blocks,
            stop_reason=stop_reason,
            usage=usage,
        )

    def _convert_stream_chunk(self, chunk: dict[str, Any]) -> dict[str, Any]:
        """Convert Ollama streaming chunk to Anthropic SSE format."""
        message = chunk.get("message", {})
        content = message.get("content", "")
        done = chunk.get("done", False)

        event = {
            "type": "content_block_delta",
            "delta": {"type": "text_delta", "text": content},
        }

        if done:
            event["type"] = "message_delta"
            event["delta"] = {"stop_reason": "end_turn", "stop_sequence": None}

        return event
