"""Local transformers client for Qwen3.8 checkpoints."""

from __future__ import annotations

import copy
import logging
import time
from typing import Any

from .base import BaseModelClient, ChatResult

logger = logging.getLogger(__name__)


def prompt_opens_think(prompt_text: str) -> bool:
    """Whether the rendered prompt ends inside an open ``<think>`` block."""
    return prompt_text.rstrip().endswith("<think>")


class LocalModelClient(BaseModelClient):
    # One in-process model: generate() calls must not overlap.
    supports_concurrency = False

    def __init__(
        self,
        name: str,
        model_path: str,
        temperature: float = 0.0,
        max_new_tokens: int = 16384,
        enable_thinking: bool = True,
        device_map: str = "auto",
        top_p: float | None = None,
        top_k: int | None = None,
    ):
        self.name = name
        self.model_id = model_path
        self.backend = "local"
        self.model_path = model_path
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self.enable_thinking = enable_thinking
        self.device_map = device_map
        self.top_p = top_p
        self.top_k = top_k
        self._tokenizer = None
        self._model = None

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "LocalModelClient":
        return cls(
            name=cfg["name"],
            model_path=cfg["model_path"],
            temperature=cfg.get("temperature", 0.0),
            max_new_tokens=cfg.get("max_new_tokens", cfg.get("max_tokens", 16384)),
            enable_thinking=bool(cfg.get("enable_thinking", True)),
            device_map=cfg.get("device_map", "auto"),
            top_p=cfg.get("top_p"),
            top_k=cfg.get("top_k"),
        )

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModelForCausalLM, AutoTokenizer

        logger.info("加载本地模型 %s: %s", self.name, self.model_path)
        kwargs = {"trust_remote_code": True, "use_fast": False}
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_path, **kwargs)
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            dtype="auto",
            device_map=self.device_map,
            trust_remote_code=True,
            low_cpu_mem_usage=True,
        ).eval()

    def _build_generation_config(
        self,
        temperature: float,
        max_new_tokens: int,
        repetition_penalty: float | None = None,
    ):
        """Build a single GenerationConfig so we don't mix it with generate kwargs."""
        from transformers import GenerationConfig

        base = getattr(self._model, "generation_config", None) if self._model is not None else None

        gen_cfg = copy.deepcopy(base) if base is not None else GenerationConfig()
        gen_cfg.max_new_tokens = int(max_new_tokens)
        # Prefer max_new_tokens; clear max_length to avoid dual-limit warnings.
        if hasattr(gen_cfg, "max_length"):
            gen_cfg.max_length = None
        if repetition_penalty is not None and repetition_penalty > 1.0:
            gen_cfg.repetition_penalty = float(repetition_penalty)
        if temperature and temperature > 0:
            gen_cfg.do_sample = True
            gen_cfg.temperature = float(temperature)
            if self.top_p is not None:
                gen_cfg.top_p = float(self.top_p)
            if self.top_k is not None:
                gen_cfg.top_k = int(self.top_k)
        else:
            gen_cfg.do_sample = False
            if hasattr(gen_cfg, "temperature"):
                gen_cfg.temperature = None
        return gen_cfg

    @staticmethod
    def _resolve_input_device(model) -> "Any":
        """Pick a real device for inputs; never return meta (CPU-offload placeholder)."""
        import torch

        device_map = getattr(model, "hf_device_map", None) or {}
        for dev in device_map.values():
            if isinstance(dev, int):
                return torch.device(f"cuda:{dev}")
            text = str(dev)
            if text not in {"cpu", "disk", "meta"} and not text.startswith("meta"):
                return torch.device(text)

        for param in model.parameters():
            if param.device.type != "meta":
                return param.device

        if torch.cuda.is_available():
            return torch.device("cuda:0")
        return torch.device("cpu")

    @classmethod
    def reply_text(cls, prompt_text: str, generated: str) -> str:
        """The answer part of a generation, without the reasoning.

        Qwen3.8 chat templates open the reasoning block in the prompt
        (``<|im_start|>assistant\n<think>\n``), so the generated text starts
        inside it and carries only ``</think>``. Put the opening tag back before
        stripping; otherwise the reasoning would be scored as the answer, and a
        reply cut off while still reasoning would not come out empty.
        """
        if prompt_opens_think(prompt_text):
            generated = "<think>" + generated
        return cls._strip_think_blocks(generated)

    @staticmethod
    def _strip_think_blocks(text: str) -> str:
        """Drop chain-of-thought; keep only post-</think> / final answer text."""
        from ..parsing.json_extract import strip_think_blocks

        return strip_think_blocks(text)

    def _model_context_limit(self) -> int | None:
        """Return max_position_embeddings (or equivalent) when available."""
        model = self._model
        cfg = getattr(model, "config", None) if model is not None else None
        if cfg is None:
            return None
        for obj in (cfg, getattr(cfg, "text_config", None)):
            if obj is None:
                continue
            for key in (
                "max_position_embeddings",
                "model_max_length",
                "n_positions",
                "max_sequence_length",
            ):
                val = getattr(obj, key, None)
                if isinstance(val, int) and val > 0:
                    return val
        return None

    def _clamp_max_new_tokens(self, requested: int, prompt_tokens: int) -> int:
        """Cap by configured max and remaining context window."""
        capped = max(1, min(int(requested), int(self.max_new_tokens)))
        ctx = self._model_context_limit()
        if ctx is not None:
            remaining = max(1, int(ctx) - int(prompt_tokens) - 8)
            if remaining < capped:
                logger.info(
                    "max_new_tokens 按上下文上限裁剪: requested=%d -> %d (ctx=%d, prompt=%d)",
                    capped,
                    remaining,
                    ctx,
                    prompt_tokens,
                )
                capped = remaining
        return capped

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
        del frequency_penalty, presence_penalty
        self._ensure_loaded()
        temperature = self.temperature if temperature is None else temperature
        # Prefer model ceiling; task-level max_tokens may only request less.
        if max_tokens is None:
            max_new_tokens = int(self.max_new_tokens)
        else:
            max_new_tokens = min(int(max_tokens), int(self.max_new_tokens))
        # Per-model enable_thinking=false is a hard kill-switch.
        # Callers may pass True; model config still wins when False.
        requested = self.enable_thinking if enable_thinking is None else bool(enable_thinking)
        use_thinking = bool(self.enable_thinking) and requested
        t0 = time.perf_counter()

        template_kwargs = {
            "tokenize": False,
            "add_generation_prompt": True,
        }
        try:
            text = self._tokenizer.apply_chat_template(
                messages,
                enable_thinking=use_thinking,
                **template_kwargs,
            )
        except TypeError:
            text = self._tokenizer.apply_chat_template(messages, **template_kwargs)

        inputs = self._tokenizer([text], return_tensors="pt")
        inputs = inputs.to(self._resolve_input_device(self._model))
        input_len = int(inputs["input_ids"].shape[1])
        max_new_tokens = self._clamp_max_new_tokens(max_new_tokens, input_len)
        gen_cfg = self._build_generation_config(
            temperature, max_new_tokens, repetition_penalty=repetition_penalty
        )

        import torch

        with torch.no_grad():
            output_ids = self._model.generate(
                **inputs,
                generation_config=gen_cfg,
            )

        gen_tokens = output_ids[0][input_len:]
        # Preserve think markers first; skip_special_tokens=True can erase </think>.
        raw_keep = self._tokenizer.decode(gen_tokens, skip_special_tokens=False)
        content = self.reply_text(text, raw_keep)
        if not content and not prompt_opens_think(text):
            # Fallback: maybe model emitted plain text without think tags.
            content = self._strip_think_blocks(
                self._tokenizer.decode(gen_tokens, skip_special_tokens=True)
            )
        latency_ms = int((time.perf_counter() - t0) * 1000)
        prompt_tokens = int(input_len)
        completion_tokens = int(gen_tokens.shape[0])
        finish_reason = "length" if completion_tokens >= int(max_new_tokens) else "stop"
        return ChatResult(
            content=content.strip(),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            latency_ms=latency_ms,
            finish_reason=finish_reason,
        )
