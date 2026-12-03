"""Real LLM judges. SDKs are optional extras (requirements-llm.txt) imported
lazily, so the default offline run needs neither package nor key.

Every failure mode (network, rate limit after retries, refusal, truncation,
invalid JSON) becomes ``JudgeError``; the pipeline then fails closed: rule
findings are kept and a clean call is marked REVIEW, never PASS.
"""
from __future__ import annotations

import os
from typing import Any

from .base import (OUTPUT_SCHEMA, Judge, JudgeError, JudgeRequest, JudgeResponse, parse_response,
                   render_system, render_user)


class ClaudeJudge(Judge):
    provider = "claude"

    def __init__(self, model: str | None = None, client: Any = None, timeout_s: float = 30.0,
                 max_retries: int = 3, effort: str = "low", max_tokens: int = 2048,
                 api_errors: tuple[type[BaseException], ...] | None = None):
        self.model = model or "claude-haiku-5-5"
        self.effort = effort
        self.max_tokens = max_tokens
        if client is None:
            try:
                import anthropic
            except ImportError as e:
                raise JudgeError("JUDGE_PROVIDER=claude needs: pip install -r requirements-llm.txt") from e
            if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
                raise JudgeError("JUDGE_PROVIDER=claude needs ANTHROPIC_API_KEY")
            # SDK retries 429/5xx/connection errors with backoff; no hand-rolled loop.
            client = anthropic.Anthropic(timeout=timeout_s, max_retries=max_retries)
            api_errors = (anthropic.APIError,)
        self.client = client
        self.api_errors = api_errors or (Exception,)

    def review(self, req: JudgeRequest) -> JudgeResponse:
        try:
            msg = self.client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system=render_system(req.policies),
                messages=[{"role": "user", "content": render_user(req)}],
                output_config={"effort": self.effort,
                               "format": {"type": "json_schema", "schema": OUTPUT_SCHEMA}},
            )
        except self.api_errors as e:
            raise JudgeError(f"claude request failed: {type(e).__name__}: {str(e)[:120]}") from e
        if msg.stop_reason == "refusal":
            raise JudgeError("claude refused to judge this call")
        if msg.stop_reason == "max_tokens":
            raise JudgeError("claude output truncated (max_tokens)")
        text = next((b.text for b in msg.content if getattr(b, "type", None) == "text"), None)
        out = parse_response(text)
        out.input_tokens = int(getattr(msg.usage, "input_tokens", 0) or 0)
        out.output_tokens = int(getattr(msg.usage, "output_tokens", 0) or 0)
        return out


class GeminiJudge(Judge):
    provider = "gemini"

    def __init__(self, model: str | None = None, client: Any = None, timeout_s: float = 30.0,
                 max_retries: int = 3, api_errors: tuple[type[BaseException], ...] | None = None):
        self.model = model or "gemini-3.5-flash-lite"
        self._types: Any = None
        if client is None:
            try:
                from google import genai
                from google.genai import errors, types
            except ImportError as e:
                raise JudgeError("JUDGE_PROVIDER=gemini needs: pip install -r requirements-llm.txt") from e
            key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            if not key:
                raise JudgeError("JUDGE_PROVIDER=gemini needs GEMINI_API_KEY")
            retry = types.HttpRetryOptions(attempts=max_retries + 1, initial_delay=1.0, max_delay=20.0,
                                           http_status_codes=[408, 429, 500, 502, 503, 504])
            client = genai.Client(api_key=key, http_options=types.HttpOptions(
                timeout=int(timeout_s * 1000), retry_options=retry))
            self._types = types
            api_errors = (errors.APIError,)
        self.client = client
        self.api_errors = api_errors or (Exception,)

    def _config(self, system: str) -> Any:
        cfg = {"system_instruction": system, "temperature": 0.0,
               "response_mime_type": "application/json", "response_json_schema": OUTPUT_SCHEMA}
        return self._types.GenerateContentConfig(**cfg) if self._types else cfg

    def review(self, req: JudgeRequest) -> JudgeResponse:
        try:
            resp = self.client.models.generate_content(
                model=self.model, contents=render_user(req),
                config=self._config(render_system(req.policies)))
        except self.api_errors as e:
            raise JudgeError(f"gemini request failed: {type(e).__name__}: {str(e)[:120]}") from e
        text = getattr(resp, "text", None)
        if not text:
            raise JudgeError("gemini returned no text (blocked or empty)")
        out = parse_response(text)
        usage = getattr(resp, "usage_metadata", None)
        out.input_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
        out.output_tokens = int((getattr(usage, "candidates_token_count", 0) or 0)
                                + (getattr(usage, "thoughts_token_count", 0) or 0))
        return out
