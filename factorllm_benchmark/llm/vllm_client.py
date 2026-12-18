"""Local model aliases served by vLLM (OpenAI-compatible endpoint).

When ``FACTORLLM_VLLM_BASE_URL`` is set, ``backend: local`` aliases are sent to
that server instead of being loaded in-process with transformers. Start the
server with ``scripts/serve_vllm.py --model <alias>``: it serves the weights
under the alias name, so a request for one alias cannot be answered by another
model. See docs/vllm.md.

Requests carry the same sampling as the transformers path: temperature, top_p,
top_k and ``repetition_penalty`` from the model block and the pipeline
defaults; no frequency / presence penalty. Thinking is switched through the
chat template, as ``apply_chat_template(enable_thinking=...)`` does locally.
"""

from __future__ import annotations

import os
from typing import Any

from .api_client import APIModelClient
from .base import ChatResult

VLLM_BASE_URL_ENV = "FACTORLLM_VLLM_BASE_URL"
VLLM_API_KEY_ENV = "FACTORLLM_VLLM_API_KEY"


def vllm_base_url() -> str:
    return os.environ.get(VLLM_BASE_URL_ENV, "").strip()


class VLLMModelClient(APIModelClient):
    @classmethod
    def from_local_config(
        cls, cfg: dict[str, Any], base_url: str, cache_dir: str | None = None
    ) -> "VLLMModelClient":
        extra: dict[str, Any] = {}
        if cfg.get("top_p") is not None:
            extra["top_p"] = float(cfg["top_p"])
        if cfg.get("top_k") is not None:
            extra["top_k"] = int(cfg["top_k"])
        client = cls(
            name=cfg["name"],
            model=cfg["name"],
            api_key=os.environ.get(VLLM_API_KEY_ENV, "").strip() or "EMPTY",
            api_base=base_url,
            temperature=cfg.get("temperature", 0.0),
            max_tokens=int(cfg.get("max_new_tokens", cfg.get("max_tokens", 16384))),
            max_retries=int(cfg.get("max_retries", 3)),
            # A 16k-token reply at ~40 tok/s under load takes several minutes.
            timeout=int(cfg.get("vllm_timeout", 3600)),
            extra_body=extra or None,
            cache_dir=cache_dir,
        )
        client.backend = "vllm"
        client.enable_thinking = bool(cfg.get("enable_thinking", True))
        return client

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
        del frequency_penalty, presence_penalty  # not used by the local sampling
        # Per-model enable_thinking=false wins, as in the transformers client.
        requested = self.enable_thinking if enable_thinking is None else bool(enable_thinking)
        return super().chat(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            repetition_penalty=repetition_penalty,
            enable_thinking=self.enable_thinking and requested,
        )

    def _request_extra_body(
        self, enable_thinking: bool | None, repetition_penalty: float | None
    ) -> dict[str, Any] | None:
        extra = dict(self.extra_body or {})
        if repetition_penalty is not None and repetition_penalty > 1.0:
            extra["repetition_penalty"] = float(repetition_penalty)
        if enable_thinking is not None:
            extra["chat_template_kwargs"] = {"enable_thinking": bool(enable_thinking)}
        return extra or None

    @staticmethod
    def _clean_content(content: str) -> str:
        # With --reasoning-parser the reasoning is already split off; without
        # it, drop the <think> block as the transformers client does.
        from ..parsing.json_extract import strip_think_blocks

        return strip_think_blocks(content).strip()
