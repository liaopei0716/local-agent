from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import httpx

from app.config import settings


class LLMAdapter(ABC):
    @abstractmethod
    async def infer(self, instruction: str, context: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError


class EchoLLMAdapter(LLMAdapter):
    async def infer(self, instruction: str, context: dict[str, Any]) -> dict[str, Any]:
        return {
            "model": "echo-stub",
            "instruction": instruction,
            "context_keys": sorted(context.keys()),
            "output": f"Echo response for: {instruction}",
        }


class HTTPModelAdapter(LLMAdapter):
    def __init__(self, endpoint: str) -> None:
        self.endpoint = endpoint

    async def infer(self, instruction: str, context: dict[str, Any]) -> dict[str, Any]:
        payload = {"instruction": instruction, "context": context}
        async with httpx.AsyncClient(timeout=10) as client:
            response = await client.post(self.endpoint, json=payload)
            response.raise_for_status()
            return response.json()


def build_llm_adapter() -> LLMAdapter:
    if settings.llm_adapter == "http":
        return HTTPModelAdapter(settings.custom_model_url)
    return EchoLLMAdapter()
