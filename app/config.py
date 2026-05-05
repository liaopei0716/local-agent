from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(slots=True)
class Settings:
    llm_adapter: str = os.getenv("LLM_ADAPTER", "echo")
    custom_model_url: str = os.getenv("CUSTOM_MODEL_URL", "http://localhost:9000/infer")
    worker_count: int = int(os.getenv("WORKER_COUNT", "1"))
    callback_timeout_seconds: float = float(os.getenv("CALLBACK_TIMEOUT_SECONDS", "5"))


settings = Settings()
