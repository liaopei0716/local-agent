from __future__ import annotations

import logging
from typing import Any

from app.config_manager import ConfigManager
from app.proxy_models import AnthropicRequest, ProxyConfig, RouterConfig

logger = logging.getLogger(__name__)

# Default scenario routing keys
SCENARIO_KEYS = ["default", "background", "think", "longContext", "webSearch", "image"]


class RouterEngine:
    """Scenario-based routing logic for selecting models."""

    def __init__(self, config_manager: ConfigManager) -> None:
        self.config_manager = config_manager

    def route(self, request: AnthropicRequest) -> tuple[str, str]:
        """Determine provider and model based on request characteristics.
        
        Returns (provider_name, model_name) tuple.
        """
        config = self.config_manager.get_config()
        scenario = self._detect_scenario(request, config)
        route_config = self._get_route_for_scenario(scenario, config.router)
        
        if not route_config:
            logger.warning("No route configured for scenario '%s', falling back to default", scenario)
            route_config = config.router.default
        
        if not route_config:
            raise ValueError("No default route configured")
        
        provider_name, model_name = self._parse_route(route_config)
        logger.info("Routed scenario '%s' to provider '%s', model '%s'", scenario, provider_name, model_name)
        return provider_name, model_name

    def _detect_scenario(self, request: AnthropicRequest, config: ProxyConfig) -> str:
        """Detect which scenario a request belongs to."""
        # Check for thinking/reasoning mode
        if request.metadata.get("thinking") or self._has_thinking_content(request):
            return "think"
        
        # Check for long context
        token_count = self._estimate_token_count(request)
        if token_count > config.router.longContextThreshold:
            return "longContext"
        
        # Check for web search tools
        if self._has_web_search_tool(request):
            return "webSearch"
        
        # Check for background tasks (lightweight models)
        if self._is_background_task(request):
            return "background"
        
        return "default"

    def _get_route_for_scenario(self, scenario: str, router: RouterConfig) -> str:
        """Get the route configuration for a specific scenario."""
        return getattr(router, scenario, "") or router.default

    def _parse_route(self, route: str) -> tuple[str, str]:
        """Parse 'provider,model' route string."""
        parts = route.split(",", 1)
        if len(parts) != 2:
            raise ValueError(f"Invalid route format: '{route}'. Expected 'provider,model'")
        return parts[0].strip(), parts[1].strip()

    @staticmethod
    def _has_thinking_content(request: AnthropicRequest) -> bool:
        """Check if any message contains thinking/reasoning indicators."""
        thinking_keywords = ["think", "reason", "考虑", "推理", "思考"]
        for msg in request.messages:
            content = msg.content if isinstance(msg.content, str) else ""
            if any(kw in content.lower() for kw in thinking_keywords):
                return True
        return False

    @staticmethod
    def _estimate_token_count(request: AnthropicRequest) -> int:
        """Rough estimate of token count (character-based heuristic)."""
        total_chars = 0
        if request.system:
            if isinstance(request.system, str):
                total_chars += len(request.system)
            elif isinstance(request.system, list):
                for item in request.system:
                    if isinstance(item, dict):
                        total_chars += len(str(item.get("text", "")))
        
        for msg in request.messages:
            if isinstance(msg.content, str):
                total_chars += len(msg.content)
            elif isinstance(msg.content, list):
                for part in msg.content:
                    if isinstance(part, dict):
                        total_chars += len(str(part.get("text", "")))
        
        # Rough estimate: 1 token ≈ 4 characters for English, 1-2 for Chinese
        return int(total_chars * 0.3)

    @staticmethod
    def _has_web_search_tool(request: AnthropicRequest) -> bool:
        """Check if request includes web search capabilities."""
        web_search_keywords = ["search", "web", "internet", "在线", "搜索"]
        for tool in request.tools:
            if any(kw in tool.name.lower() or kw in tool.description.lower() for kw in web_search_keywords):
                return True
        return False

    @staticmethod
    def _is_background_task(request: AnthropicRequest) -> bool:
        """Check if this looks like a lightweight background task."""
        background_indicators = [
            "haiku", "background", "simple", "brief",
            "简单", "简短", "后台"
        ]
        for msg in request.messages:
            content = msg.content if isinstance(msg.content, str) else ""
            if any(ind in content.lower() for ind in background_indicators):
                return True
        return False
