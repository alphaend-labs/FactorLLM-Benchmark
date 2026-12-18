"""OpenAI-compatible API client."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

from openai import OpenAI

from .base import BaseModelClient, ChatResult
from ..parsing.json_extract import extract_json

logger = logging.getLogger(__name__)


class APIModelClient(BaseModelClient):
    def __init__(
        self,
        name: str,
        model: str,
        api_key: str,
        api_base: str,
        temperature: float = 0.0,
        max_tokens: int = 16384,
        max_retries: int = 3,
        timeout: int = 600,
        extra_body: dict[str, Any] | None = None,
        force_temperature: bool = False,
        cache_dir: str | None = None,
        stream: bool = False,
    ):
        self.name = name
        self.model_id = model
        self.backend = "api"
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self.extra_body = extra_body
        self.force_temperature = bool(force_temperature)
        self.stream = bool(stream)
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        # chat() retries on its own; SDK retries inside each attempt would
        # multiply the wait on every timeout.
        self._client = OpenAI(api_key=api_key, base_url=api_base, timeout=timeout, max_retries=0)

    @classmethod
    def from_config(cls, cfg: dict[str, Any], cache_dir: str | None = None) -> "APIModelClient":
        api_key_env = cfg.get("api_key_env", "")
        api_key = cfg.get("api_key") or os.environ.get(api_key_env, "")
        if not api_key:
            raise ValueError(
                f"模型 {cfg.get('name')} 缺少 API Key。"
                f"请设置环境变量 {api_key_env} 或在配置中填写 api_key。"
            )
        # Prefer .env BASE_URL / MODEL when present (helps after server migration)
        base_url_env = api_key_env.replace("_API_KEY", "_BASE_URL") if api_key_env else ""
        model_env = api_key_env.replace("_API_KEY", "_MODEL") if api_key_env else ""
        api_base = (
            os.environ.get(base_url_env, "").strip()
            or cfg.get("api_base")
            or "https://api.openai.com/v1"
        )
        model = os.environ.get(model_env, "").strip() or cfg.get("model") or cfg["name"]
        return cls(
            name=cfg["name"],
            model=model,
            api_key=api_key,
            api_base=api_base,
            temperature=cfg.get("temperature", 0.0),
            max_tokens=cfg.get("max_tokens", 16384),
            max_retries=cfg.get("max_retries", 3),
            timeout=cfg.get("timeout", 600),
            extra_body=cfg.get("extra_body") or None,
            force_temperature=bool(cfg.get("force_temperature", False)),
            cache_dir=cache_dir,
            stream=bool(cfg.get("stream", False)),
        )

    def _cache_key(
        self,
        messages,
        temperature,
        max_tokens,
        frequency_penalty: float | None = None,
        presence_penalty: float | None = None,
    ) -> str:
        payload = {
            "model": self.model_id,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "frequency_penalty": frequency_penalty,
            "presence_penalty": presence_penalty,
            "extra_body": self.extra_body,
        }
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(raw.encode()).hexdigest()

    def _load_cache(self, key: str) -> str | None:
        if not self.cache_dir:
            return None
        path = self.cache_dir / f"{key}.json"
        if not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        return data.get("content")

    def _save_cache(self, key: str, content: str) -> None:
        if not self.cache_dir:
            return
        path = self.cache_dir / f"{key}.json"
        path.write_text(
            json.dumps({"content": content, "model": self.model_id}, ensure_ascii=False),
            encoding="utf-8",
        )

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
        repetition_penalty: float | None = None,
        frequency_penalty: float | None = None,
        presence_penalty: float | None = None,
        enable_thinking: bool | None = None,
    ) -> ChatResult:
        temperature = self.temperature if temperature is None else temperature
        if self.force_temperature:
            temperature = self.temperature
        # Prefer model ceiling; task-level max_tokens may only request less.
        if max_tokens is None:
            max_tokens = int(self.max_tokens)
        else:
            max_tokens = min(int(max_tokens), int(self.max_tokens))
        cache_key = self._cache_key(
            messages, temperature, max_tokens, frequency_penalty, presence_penalty
        )
        cached = self._load_cache(cache_key)
        if cached is not None:
            return ChatResult(content=cached, finish_reason="cache")

        extra_body = self._request_extra_body(enable_thinking, repetition_penalty)

        last_err: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                kwargs: dict[str, Any] = {
                    "model": self.model_id,
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                }
                if frequency_penalty is not None:
                    kwargs["frequency_penalty"] = float(frequency_penalty)
                if presence_penalty is not None:
                    kwargs["presence_penalty"] = float(presence_penalty)
                if extra_body:
                    kwargs["extra_body"] = extra_body
                t0 = time.perf_counter()
                if self.stream:
                    raw_content, finish_reason, usage = self._create_streamed(kwargs)
                else:
                    resp = self._client.chat.completions.create(**kwargs)
                    raw_content = resp.choices[0].message.content
                    finish_reason = resp.choices[0].finish_reason
                    usage = getattr(resp, "usage", None)
                latency_ms = int((time.perf_counter() - t0) * 1000)
                content = self._clean_content(raw_content or "")
                prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0) if usage else 0
                completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0) if usage else 0
                total_tokens = int(getattr(usage, "total_tokens", 0) or 0) if usage else 0
                if not total_tokens:
                    total_tokens = prompt_tokens + completion_tokens
                self._save_cache(cache_key, content)
                return ChatResult(
                    content=content,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=total_tokens,
                    latency_ms=latency_ms,
                    finish_reason=finish_reason,
                    raw_usage=dict(usage) if usage and hasattr(usage, "model_dump") else {},
                )
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                logger.warning("API chat attempt %d/%d failed: %s", attempt, self.max_retries, exc)
                time.sleep(min(2**attempt, 8))
        raise RuntimeError(f"API chat failed after {self.max_retries} retries: {last_err}")

    def _create_streamed(self, kwargs: dict[str, Any]) -> tuple[str, str | None, Any]:
        """Stream one completion and join it into (content, finish_reason, usage).

        Some providers drop or stall non-streamed requests whose reasoning runs
        for many minutes; a stream keeps the connection busy until the answer ends.
        """
        stream = self._client.chat.completions.create(
            **kwargs, stream=True, stream_options={"include_usage": True}
        )
        parts: list[str] = []
        finish_reason: str | None = None
        usage = None
        for chunk in stream:
            if getattr(chunk, "usage", None):
                usage = chunk.usage
            for choice in chunk.choices or []:
                if choice.delta and choice.delta.content:
                    parts.append(choice.delta.content)
                if choice.finish_reason:
                    finish_reason = choice.finish_reason
        return "".join(parts), finish_reason, usage

    def _request_extra_body(
        self, enable_thinking: bool | None, repetition_penalty: float | None
    ) -> dict[str, Any] | None:
        """Provider-specific request fields. Hosted APIs take frequency/presence
        penalties instead of ``repetition_penalty``, so it is not sent."""
        del repetition_penalty
        return self._extra_body_with_thinking(enable_thinking)

    @staticmethod
    def _clean_content(content: str) -> str:
        return content.strip()

    def _extra_body_with_thinking(self, enable_thinking: bool | None) -> dict[str, Any] | None:
        """Optionally override provider thinking flags from the request."""
        if enable_thinking is None:
            return self.extra_body
        extra = dict(self.extra_body or {})
        # DashScope Qwen: enable_thinking bool
        if "enable_thinking" in extra or "thinking" not in extra:
            extra["enable_thinking"] = bool(enable_thinking)
        # DeepSeek: thinking.type enabled|disabled
        thinking = extra.get("thinking")
        if isinstance(thinking, dict):
            extra["thinking"] = {
                **thinking,
                "type": "enabled" if enable_thinking else "disabled",
            }
        return extra

    def chat_json(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
        frequency_penalty: float | None = None,
        presence_penalty: float | None = None,
        enable_thinking: bool | None = None,
    ) -> tuple[Any, ChatResult]:
        augmented = []
        for msg in messages:
            if msg["role"] == "system":
                augmented.append(
                    {
                        "role": "system",
                        "content": msg["content"]
                        + "\n\n你必须以严格的 JSON 格式输出。不要输出 JSON 之外的解释。",
                    }
                )
            else:
                augmented.append(msg)
        chat_kwargs = {
            "temperature": temperature,
            "max_tokens": max_tokens,
            "frequency_penalty": frequency_penalty,
            "presence_penalty": presence_penalty,
            "enable_thinking": enable_thinking,
        }
        result = self.chat(augmented, **chat_kwargs)
        try:
            return extract_json(result.content), result
        except (json.JSONDecodeError, ValueError):
            ceiling = int(self.max_tokens)
            current = int(max_tokens or self.max_tokens)
            if result.finish_reason == "length" and current < ceiling:
                new_max = min(current * 2, ceiling)
                logger.warning("JSON 可能截断，以 max_tokens=%d 重试", new_max)
                result = self.chat(augmented, **{**chat_kwargs, "max_tokens": new_max})
                return extract_json(result.content), result
            raise
