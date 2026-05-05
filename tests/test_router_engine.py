from __future__ import annotations

import pytest
from unittest.mock import patch, AsyncMock

from app.proxy_models import AnthropicRequest, AnthropicMessage
from app.router_engine import RouterEngine
from app.config_manager import ConfigManager


def _make_request(content="", system="", tools=None):
    """Helper to create AnthropicRequest for testing."""
    return AnthropicRequest(
        model="claude-3-sonnet-20240229",
        max_tokens=4096,
        messages=[AnthropicMessage(role="user", content=content)],
        system=system,
        tools=tools or [],
    )


class TestRouterEngine:
    """Tests for the RouterEngine scenario-based routing."""

    def setup_method(self):
        """Set up test fixtures."""
        with patch.object(ConfigManager, "_default_config_path", return_value="/nonexistent/config.json"):
            with patch.object(ConfigManager, "load"):
                self.config_manager = ConfigManager()
                # Set up a basic config with providers
                from app.proxy_models import ProxyConfig, ProviderConfig, RouterConfig
                self.config_manager._config = ProxyConfig(
                    host="0.0.0.0",
                    port=8080,
                    apikey="test-key",
                    providers=[
                        ProviderConfig(
                            name="openai",
                            api_base_url="https://api.openai.com/v1/chat/completions",
                            api_key="sk-openai",
                            models=["gpt-4", "gpt-3.5-turbo"],
                        ),
                        ProviderConfig(
                            name="deepseek",
                            api_base_url="https://api.deepseek.com/chat/completions",
                            api_key="sk-deepseek",
                            models=["deepseek-chat", "deepseek-reasoner"],
                        ),
                        ProviderConfig(
                            name="ollama",
                            api_base_url="http://localhost:11434/api/chat",
                            api_key="ollama",
                            models=["qwen2.5-coder:latest"],
                        ),
                    ],
                    router=RouterConfig(
                        default="openai,gpt-4",
                        background="ollama,qwen2.5-coder:latest",
                        think="deepseek,deepseek-reasoner",
                        longContext="openai,gpt-4",
                        longContextThreshold=60000,
                    ),
                )
                self.router = RouterEngine(self.config_manager)

    def test_default_routing(self):
        """Test that normal requests use default route."""
        request = _make_request("Hello, how are you?")
        provider, model = self.router.route(request)
        assert provider == "openai"
        assert model == "gpt-4"

    def test_thinking_scenario_detection(self):
        """Test detection of thinking/reasoning scenarios."""
        request = _make_request("Please think carefully about this problem and reason step by step")
        scenario = self.router._detect_scenario(request, self.config_manager._config)
        assert scenario == "think"

    def test_thinking_scenario_with_chinese(self):
        """Test thinking detection with Chinese keywords."""
        request = _make_request("请推理一下这个问题的答案")
        scenario = self.router._detect_scenario(request, self.config_manager._config)
        assert scenario == "think"

    def test_thinking_scenario_metadata(self):
        """Test thinking detection via metadata."""
        request = _make_request("Some content")
        request.metadata["thinking"] = True
        scenario = self.router._detect_scenario(request, self.config_manager._config)
        assert scenario == "think"

    def test_long_context_detection(self):
        """Test detection of long context scenarios."""
        # Generate a long message that exceeds threshold
        # 0.3 ratio means we need > 200,000 chars to exceed 60,000 tokens
        long_content = "x" * 250000
        request = _make_request(long_content)
        scenario = self.router._detect_scenario(request, self.config_manager._config)
        assert scenario == "longContext"

    def test_web_search_detection(self):
        """Test detection of web search scenarios."""
        from app.proxy_models import AnthropicTool
        request = _make_request(
            "Search the web for information",
            tools=[AnthropicTool(
                name="web_search",
                description="Search the internet for current information",
                input_schema={"type": "object", "properties": {"query": {"type": "string"}}},
            )]
        )
        scenario = self.router._detect_scenario(request, self.config_manager._config)
        assert scenario == "webSearch"

    def test_background_task_detection(self):
        """Test detection of background tasks."""
        request = _make_request("This is a simple haiku background task")
        scenario = self.router._detect_scenario(request, self.config_manager._config)
        assert scenario == "background"

    def test_route_parsing(self):
        """Test route string parsing."""
        provider, model = self.router._parse_route("openai,gpt-4")
        assert provider == "openai"
        assert model == "gpt-4"

    def test_invalid_route_format(self):
        """Test invalid route format handling."""
        with pytest.raises(ValueError, match="Invalid route format"):
            self.router._parse_route("invalid-route")

    def test_thinking_route_selection(self):
        """Test that thinking scenarios select the right route."""
        request = _make_request("Please think about this")
        scenario = self.router._detect_scenario(request, self.config_manager._config)
        route = self.router._get_route_for_scenario(scenario, self.config_manager._config.router)
        assert route == "deepseek,deepseek-reasoner"

    def test_background_route_selection(self):
        """Test that background scenarios select the right route."""
        request = _make_request("Simple haiku task")
        scenario = self.router._detect_scenario(request, self.config_manager._config)
        route = self.router._get_route_for_scenario(scenario, self.config_manager._config.router)
        assert route == "ollama,qwen2.5-coder:latest"
