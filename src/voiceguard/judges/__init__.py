"""Judge factory. Provider comes from config, overridable by env:

  JUDGE_PROVIDER = mock (default) | claude | gemini | none
  JUDGE_MODEL    = optional model id override
"""
from __future__ import annotations

import os
from typing import Any

from .base import Judge, JudgeError, JudgeRequest, JudgeResponse, build_request
from .mock import MockJudge

__all__ = ["Judge", "JudgeError", "JudgeRequest", "JudgeResponse", "build_request", "make_judge"]


def make_judge(cfg: dict[str, Any]) -> Judge | None:
    jc = cfg.get("judge", {})
    provider = os.environ.get("JUDGE_PROVIDER", jc.get("provider", "mock")).lower()
    model = os.environ.get("JUDGE_MODEL") or jc.get("model")
    if provider == "none":
        return None
    if provider == "mock":
        return MockJudge(latency_ms_median=float(jc.get("mock_latency_ms", 0.0)))
    from .llm import ClaudeJudge, GeminiJudge
    common = {"model": model, "timeout_s": float(jc.get("timeout_s", 30)),
              "max_retries": int(jc.get("max_retries", 3))}
    if provider == "claude":
        return ClaudeJudge(effort=jc.get("effort", "low"), **common)
    if provider == "gemini":
        return GeminiJudge(**common)
    raise JudgeError(f"unknown JUDGE_PROVIDER {provider!r} (mock|claude|gemini|none)")
