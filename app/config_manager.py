from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Any

import json5

from app.proxy_models import ProxyConfig

logger = logging.getLogger(__name__)


class ConfigManager:
    """Manages proxy configuration with JSON5 support and env var interpolation."""

    def __init__(self, config_path: str | None = None) -> None:
        self.config_path = config_path or self._default_config_path()
        self._config: ProxyConfig | None = None
        self._last_modified: float = 0

    @staticmethod
    def _default_config_path() -> str:
        """Return the default configuration file path."""
        home = Path.home()
        return str(home / ".cloud-agent" / "config.json")

    @staticmethod
    def _interpolate_env_vars(data: Any) -> Any:
        """Recursively replace $VAR and ${VAR} with environment variable values."""
        if isinstance(data, str):
            pattern = r"\$\{([^}]+)\}|\$([A-Za-z_][A-Za-z0-9_]*)"

            def replacer(match: re.Match) -> str:
                var_name = match.group(1) or match.group(2)
                return os.environ.get(var_name, match.group(0))

            return re.sub(pattern, replacer, data)
        if isinstance(data, dict):
            return {k: ConfigManager._interpolate_env_vars(v) for k, v in data.items()}
        if isinstance(data, list):
            return [ConfigManager._interpolate_env_vars(item) for item in data]
        return data

    def load(self) -> ProxyConfig:
        """Load and parse the configuration file."""
        config_file = Path(self.config_path)
        if not config_file.exists():
            logger.info("No config file found at %s, using defaults", self.config_path)
            self._config = ProxyConfig()
            return self._config

        self._last_modified = config_file.stat().st_mtime

        with open(config_file, "r") as f:
            raw_config = json5.load(f)

        interpolated = self._interpolate_env_vars(raw_config)

        # Ensure APIKEY security: if providers are configured but no APIKEY, warn
        providers = interpolated.get("providers", [])
        apikey = interpolated.get("apikey", "")
        if providers and not apikey:
            logger.warning("Providers are configured but no APIKEY is set. Host will be restricted to 127.0.0.1.")
            interpolated["host"] = "127.0.0.1"
        elif apikey and not interpolated.get("host"):
            interpolated["host"] = "0.0.0.0"

        self._config = ProxyConfig(**interpolated)
        logger.info("Configuration loaded from %s", self.config_path)
        return self._config

    def get_config(self) -> ProxyConfig:
        """Get the current configuration, reloading if the file has changed."""
        if self._config is None:
            return self.load()

        config_file = Path(self.config_path)
        if config_file.exists():
            current_mtime = config_file.stat().st_mtime
            if current_mtime > self._last_modified:
                logger.info("Config file modified, reloading...")
                return self.load()

        return self._config

    def reload(self) -> ProxyConfig:
        """Force reload the configuration."""
        self._last_modified = 0
        self._config = None
        return self.load()

    def get_provider_by_model(self, model_name: str) -> dict[str, Any] | None:
        """Find the provider configuration that includes a specific model."""
        config = self.get_config()
        for provider in config.providers:
            if model_name in provider.models:
                return provider.model_dump()
        return None

    def get_provider_names(self) -> list[str]:
        """Return a list of all configured provider names."""
        config = self.get_config()
        return [p.name for p in config.providers]
