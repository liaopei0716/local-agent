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


class GeminiProvider(BaseProvider):
    """Provider for Google Gemini API."""

    name = "gemini"

    def __init__(self, config: ProviderConfig) -> None:
        super().__init__(config)
        self._client = httpx.AsyncClient(timeout=config.api_timeout_ms / 1000 if config.api_timeout_ms else 60.0)

    async def chat_completions(self, request: AnthropicRequest) -> AnthropicResponse:
        """Send a chat completion request to Gemini API."""
        gemini_request = self._convert_to_gemini_format(request)

        url = f"{self.config.api_base_url}{request.model}:generateContent?key={self.config.api_key}"
        response = await self._client.post(
            url,
            headers={"Content-Type": "application/json"},
            json=gemini_request,
        )
        response.raise_for_status()
        gemini_response = response.json()

        return self._convert_from_gemini_format(gemini_response, request.model)

    async def chat_completions_stream(self, request: AnthropicRequest) -> Any:
        """Send a streaming chat completion request."""
        gemini_request = self._convert_to_gemini_format(request)

        url = f"{self.config.api_base_url}{request.model}:streamGenerateContent?alt=sse&key={self.config.api_key}"
        async with self._client.stream(
            "POST",
            url,
            headers={"Content-Type": "application/json"},
            json=gemini_request,
        ) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if line.startswith("data: "):
                    import json
                    try:
                        chunk = json.loads(line[6:])
                        sse_event = self._convert_stream_chunk(chunk)
                        yield f"data: {json.dumps(sse_event)}\n\n"
                    except json.JSONDecodeError:
                        continue

    def _convert_to_gemini_format(self, request: AnthropicRequest) -> dict[str, Any]:
        """Convert Anthropic request to Gemini format."""
        contents = []

        # Handle system prompt via generation config
        system_instruction = ""
        if request.system:
            if isinstance(request.system, str):
                system_instruction = request.system
            elif isinstance(request.system, list):
                for item in request.system:
                    if isinstance(item, dict) and item.get("type") == "text":
                        system_instruction += item.get("text", "")

        # Convert messages
        for msg in request.messages:
            if msg.role == "system":
                continue  # Already handled above
            if isinstance(msg.content, str):
                contents.append({
                    "role": "model" if msg.role == "assistant" else "user",
                    "parts": [{"text": msg.content}]
                })
            elif isinstance(msg.content, list):
                parts = []
                for part in msg.content:
                    if part.get("type") == "text":
                        parts.append({"text": part.get("text", "")})
                    elif part.get("type") == "image":
                        parts.append({
                            "inline_data": {
                                "mime_type": part.get("source", {}).get("media_type", "image/jpeg"),
                                "data": part.get("source", {}).get("data", "")
                            }
                        })
                contents.append({
                    "role": "model" if msg.role == "assistant" else "user",
                    "parts": parts
                })

        gemini_request = {
            "contents": contents,
            "generationConfig": {
                "maxOutputTokens": request.max_tokens,
                "temperature": request.temperature,
                "topP": request.top_p,
                "stopSequences": request.stop_sequences,
            }
        }

        if system_instruction:
            gemini_request["systemInstruction"] = {"parts": [{"text": system_instruction}]}

        if request.tools:
            gemini_request["tools"] = [{
                "function_declarations": [{
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.input_schema,
                } for tool in request.tools]
            }]

        return gemini_request

    def _convert_from_gemini_format(self, response: dict[str, Any], model: str) -> AnthropicResponse:
        """Convert Gemini response to Anthropic format."""
        candidates = response.get("candidates", [])
        if not candidates:
            return AnthropicResponse(
                id="",
                model=model,
                content=[],
                stop_reason="end_turn",
            )

        candidate = candidates[0]
        content_data = candidate.get("content", {})
        parts = content_data.get("parts", [])

        content_blocks = []
        for part in parts:
            if "text" in part:
                content_blocks.append(
                    AnthropicContentBlock(type="text", text=part["text"])
                )
            elif "functionCall" in part:
                func = part["functionCall"]
                content_blocks.append(
                    AnthropicContentBlock(
                        type="tool_use",
                        tool_use=AnthropicToolUse(
                            id="",
                            name=func.get("name", ""),
                            input=func.get("args", {}),
                        ),
                    )
                )

        usage_metadata = response.get("usageMetadata", {})
        usage = AnthropicUsage(
            input_tokens=usage_metadata.get("promptTokenCount", 0),
            output_tokens=usage_metadata.get("candidatesTokenCount", 0),
        )

        finish_reason = candidate.get("finishReason", "")
        stop_reason_map = {
            "STOP": "end_turn",
            "MAX_TOKENS": "max_tokens",
            "SAFETY": "end_turn",
        }

        return AnthropicResponse(
            id=response.get("id", ""),
            model=model,
            content=content_blocks,
            stop_reason=stop_reason_map.get(finish_reason, "end_turn"),
            usage=usage,
        )

    def _convert_stream_chunk(self, chunk: dict[str, Any]) -> dict[str, Any]:
        """Convert Gemini streaming chunk to Anthropic SSE format."""
        candidates = chunk.get("candidates", [])
        if not candidates:
            return {"type": "ping"}

        candidate = candidates[0]
        content_data = candidate.get("content", {})
        parts = content_data.get("parts", [])
        finish_reason = candidate.get("finishReason")

        text = ""
        for part in parts:
            if "text" in part:
                text += part["text"]

        event = {
            "type": "content_block_delta",
            "delta": {"type": "text_delta", "text": text},
        }

        if finish_reason:
            event["type"] = "message_delta"
            stop_reason_map = {
                "STOP": "end_turn",
                "MAX_TOKENS": "max_tokens",
            }
            event["delta"] = {
                "stop_reason": stop_reason_map.get(finish_reason, "end_turn"),
                "stop_sequence": None
            }

        return event
