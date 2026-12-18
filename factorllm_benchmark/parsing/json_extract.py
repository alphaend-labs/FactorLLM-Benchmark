"""JSON extraction helpers for LLM outputs."""

from __future__ import annotations

import json
import re
from typing import Any

# Complete <think>...</think> blocks (DOTALL so inner newlines are included).
_THINK_BLOCK_RE = re.compile(
    r"<think\b[^>]*>.*?</think\s*>",
    re.DOTALL | re.IGNORECASE,
)
# Remaining open tag when the model truncated mid-thought.
_THINK_OPEN_RE = re.compile(r"<think\b[^>]*>", re.IGNORECASE)
_THINK_CLOSE_RE = re.compile(r"</think\s*>", re.IGNORECASE)

_CHAT_MARKERS = (
    "<|im_end|>",
    "<|endoftext|>",
    "<|im_start|>",
)


def strip_think_blocks(text: str) -> str:
    """Remove model thinking spans before JSON / answer matching.

    - Drop every complete ``<think>...</think>`` block (including inner text).
    - If an opening ``<think>`` remains without a close tag (truncated output),
      discard from that open tag through the end of the string so candidate
      JSON inside unfinished reasoning cannot be matched.
    - Drop orphan closing tags and common chat end markers.
    """
    if not text:
        return text

    cleaned = _THINK_BLOCK_RE.sub("", text)
    open_match = _THINK_OPEN_RE.search(cleaned)
    if open_match:
        cleaned = cleaned[: open_match.start()]
    cleaned = _THINK_CLOSE_RE.sub("", cleaned)
    for marker in _CHAT_MARKERS:
        cleaned = cleaned.replace(marker, "")
    return cleaned.strip()


def fix_latex_escapes(text: str) -> str:
    return re.sub(r'\\+(?!["\\/bfnrtu0-9])', r"\\\\", text)


def extract_json(text: str) -> Any:
    if not text:
        raise ValueError("空响应，无法解析 JSON")
    text = strip_think_blocks(text)
    if not text:
        raise ValueError("空响应（思考内容已剥离），无法解析 JSON")
    text = text.strip()

    fence = re.compile(r"```(?:json)?\s*\n?(.*?)```", re.DOTALL | re.IGNORECASE)
    for match in fence.findall(text):
        try:
            return json.loads(fix_latex_escapes(match.strip()))
        except json.JSONDecodeError:
            continue

    cleaned = re.sub(r"```(?:json)?\s*", "", text).strip()
    first_bracket = cleaned.find("[")
    first_brace = cleaned.find("{")
    if first_bracket != -1 and (first_brace == -1 or first_bracket < first_brace):
        last = cleaned.rfind("]")
        if last > first_bracket:
            return json.loads(fix_latex_escapes(cleaned[first_bracket : last + 1]))
    if first_brace != -1:
        last = cleaned.rfind("}")
        if last > first_brace:
            return json.loads(fix_latex_escapes(cleaned[first_brace : last + 1]))

    return json.loads(fix_latex_escapes(text))
