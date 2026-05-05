from __future__ import annotations

import json
import logging
import os
from typing import Any, AsyncGenerator

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from app.config_manager import ConfigManager
from app.proxy_models import (
    AnthropicContentBlock,
    AnthropicRequest,
    AnthropicResponse,
    AnthropicStreamEvent,
    AnthropicUsage,
)
from app.providers.anthropic import AnthropicProvider
from app.providers.base import BaseProvider
from app.providers.deepseek import DeepSeekProvider
from app.providers.gemini import GeminiProvider
from app.providers.ollama import OllamaProvider
from app.providers.openai_compatible import OpenAICompatibleProvider
from app.router_engine import RouterEngine
from app.sse_handler import SSESerializerTransform, sse_stream_generator
from app.transformers.base import TransformerContext
from app.transformers.utility_transformers import (
    EnhanceToolTransformer,
    MaxTokenTransformer,
    ReasoningTransformer,
    ToolUseTransformer,
)

logger = logging.getLogger(__name__)

# Provider registry
_PROVIDER_REGISTRY: dict[str, type[BaseProvider]] = {
    "openai": OpenAICompatibleProvider,
    "anthropic": AnthropicProvider,
    "deepseek": DeepSeekProvider,
    "gemini": GeminiProvider,
    "ollama": OllamaProvider,
}

# Transformer registry
_TRANSFORMER_REGISTRY: dict[str, type] = {
    "maxtoken": MaxTokenTransformer,
    "tooluse": ToolUseTransformer,
    "reasoning": ReasoningTransformer,
    "enhancetool": EnhanceToolTransformer,
}


class APIProxy:
    """API Proxy server for routing LLM requests to different providers."""

    def __init__(self, config_path: str | None = None) -> None:
        self.config_manager = ConfigManager(config_path)
        self.router_engine = RouterEngine(self.config_manager)
        self._provider_instances: dict[str, BaseProvider] = {}
        self._transformer_instances: dict[str, Any] = {}

    def _get_or_create_provider(self, provider_name: str) -> BaseProvider:
        """Get or create a provider instance."""
        if provider_name in self._provider_instances:
            return self._provider_instances[provider_name]

        provider_config = self.config_manager.get_provider_by_model(provider_name)
        if not provider_config:
            # Try to find provider by name
            config = self.config_manager.get_config()
            for p in config.providers:
                if p.name == provider_name:
                    provider_config = p.model_dump()
                    break

        if not provider_config:
            raise ValueError(f"Provider '{provider_name}' not found in configuration")

        provider_cls = _PROVIDER_REGISTRY.get(provider_name)
        if not provider_cls:
            raise ValueError(f"Unknown provider: {provider_name}")

        from app.proxy_models import ProviderConfig
        provider = provider_cls(ProviderConfig(**provider_config))
        self._provider_instances[provider_name] = provider
        return provider

    def _get_transformers_for_provider(self, provider_config: dict[str, Any]) -> list:
        """Get transformer instances for a provider."""
        transformer_names = provider_config.get("transformer", {}).get("use", [])
        transformers = []
        for name in transformer_names:
            if isinstance(name, list):
                transformer_name, options = name
            else:
                transformer_name = name
                options = {}

            transformer_cls = _TRANSFORMER_REGISTRY.get(transformer_name)
            if transformer_cls:
                transformer = transformer_cls(**options)
                transformers.append(transformer)

        return transformers

    async def process_request(self, request: AnthropicRequest) -> AnthropicResponse:
        """Process an Anthropic-format request and return response."""
        # Route to appropriate provider/model
        provider_name, model_name = self.router_engine.route(request)

        # Update request model
        request_data = request.model_dump()
        request_data["model"] = model_name
        request = AnthropicRequest(**request_data)

        # Get provider
        provider = self._get_or_create_provider(provider_name)

        # Get transformers
        provider_config = self.config_manager.get_provider_by_model(model_name) or {}
        transformers = self._get_transformers_for_provider(provider_config)

        # Apply transformers to request
        context = TransformerContext()
        context.provider_name = provider_name
        context.model_name = model_name

        transformed_request = request
        for transformer in transformers:
            if hasattr(transformer, "transform_request_in"):
                result = await transformer.transform_request_in(request, context)
                if isinstance(result, dict):
                    transformed_request = AnthropicRequest(**result)

        # Send to provider
        if transformed_request.stream:
            raise ValueError("Streaming requests should use process_stream_request")

        response = await provider.chat_completions(transformed_request)

        # Apply transformers to response
        transformed_response = response
        for transformer in transformers:
            if hasattr(transformer, "transform_response_out"):
                result = await transformer.transform_response_out(response, context)
                if isinstance(result, AnthropicResponse):
                    transformed_response = result

        return transformed_response

    async def process_stream_request(
        self, request: AnthropicRequest
    ) -> AsyncGenerator[str, None]:
        """Process a streaming Anthropic-format request."""
        # Route to appropriate provider/model
        provider_name, model_name = self.router_engine.route(request)

        # Update request model
        request_data = request.model_dump()
        request_data["model"] = model_name
        request = AnthropicRequest(**request_data)

        # Get provider
        provider = self._get_or_create_provider(provider_name)

        # Send streaming request
        async for chunk in provider.chat_completions_stream(request):
            yield chunk


def create_api_proxy_app(config_path: str | None = None) -> FastAPI:
    """Create FastAPI application for the API proxy."""
    app = FastAPI(title="Cloud Agent API Proxy", version="1.0.0")
    proxy = APIProxy(config_path)

    # CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Auth middleware
    @app.middleware("http")
    async def auth_middleware(request: Request, call_next):
        # Skip auth for health check
        if request.url.path == "/health":
            return await call_next(request)

        api_key = proxy.config_manager.get_config().apikey
        if api_key:
            auth_header = request.headers.get("authorization", "")
            x_api_key = request.headers.get("x-api-key", "")

            if auth_header.startswith("Bearer "):
                token = auth_header[7:]
            else:
                token = x_api_key

            if token != api_key:
                return Response(
                    content=json.dumps({"error": "Invalid API key"}),
                    status_code=401,
                    media_type="application/json",
                )

        return await call_next(request)

    # API Routes
    @app.post("/v1/messages")
    async def v1_messages(request: Request) -> Response:
        """Handle Anthropic-compatible chat completions."""
        try:
            body = await request.json()
            anthropic_request = AnthropicRequest(**body)

            if anthropic_request.stream:
                async def stream_generator():
                    async for chunk in proxy.process_stream_request(anthropic_request):
                        yield chunk

                return StreamingResponse(
                    stream_generator(),
                    media_type="text/event-stream",
                    headers={
                        "Cache-Control": "no-cache",
                        "Connection": "keep-alive",
                        "X-Accel-Buffering": "no",
                    },
                )
            else:
                response = await proxy.process_request(anthropic_request)
                return Response(
                    content=response.model_dump_json(),
                    media_type="application/json",
                )
        except Exception as e:
            logger.exception("Error processing request")
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/health")
    async def health_check():
        """Health check endpoint."""
        config = proxy.config_manager.get_config()
        return {
            "status": "healthy",
            "providers": config.get_provider_names(),
            "host": config.host,
        }

    @app.get("/api/config")
    async def get_config():
        """Get current configuration."""
        return proxy.config_manager.get_config().model_dump()

    @app.post("/api/reload")
    async def reload_config():
        """Reload configuration."""
        proxy.config_manager.reload()
        return {"status": "Configuration reloaded"}

    return app
