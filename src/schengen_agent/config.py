"""Runtime configuration: switching providers does not change the agent loop."""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    provider: str = "mock"
    model: str = "demo"
    max_steps: int = 6
    timeout_sec: float = 10.0
    data_dir: Path = ROOT / "data"
    request_timeout_sec: float = 30.0
    max_output_tokens: int = 384
    max_context_bytes: int = 48000

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv()
        provider = os.getenv("AGENT_PROVIDER", "mock").strip().lower()
        if provider not in {"mock", "openai", "gigachat"}:
            raise ValueError("AGENT_PROVIDER must be mock, openai or gigachat")
        default_model = {"mock": "demo", "openai": "gpt-4o-mini", "gigachat": "GigaChat-2"}
        max_steps = int(os.getenv("AGENT_MAX_STEPS", "6"))
        timeout_sec = float(os.getenv("AGENT_TIMEOUT_SEC", "10"))
        request_timeout = float(os.getenv("AGENT_REQUEST_TIMEOUT_SEC", "30"))
        max_output = int(os.getenv("AGENT_MAX_OUTPUT_TOKENS", "384"))
        max_context = int(os.getenv("AGENT_MAX_CONTEXT_BYTES", "48000"))
        if not 1 <= max_steps <= 20:
            raise ValueError("AGENT_MAX_STEPS must be between 1 and 20")
        if not math.isfinite(timeout_sec) or timeout_sec <= 0:
            raise ValueError("AGENT_TIMEOUT_SEC must be finite and positive")
        if not math.isfinite(request_timeout) or request_timeout <= 0:
            raise ValueError("AGENT_REQUEST_TIMEOUT_SEC must be finite and positive")
        if max_output < 1 or max_context < 1:
            raise ValueError("Context and output limits must be positive")
        return cls(
            provider=provider,
            model=os.getenv("AGENT_MODEL", default_model[provider]),
            max_steps=max_steps,
            timeout_sec=timeout_sec,
            data_dir=Path(os.getenv("AGENT_DATA_DIR", str(ROOT / "data"))),
            request_timeout_sec=request_timeout,
            max_output_tokens=max_output,
            max_context_bytes=max_context,
        )
