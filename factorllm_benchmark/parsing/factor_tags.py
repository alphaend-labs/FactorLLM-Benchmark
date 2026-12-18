"""Extract ``<factor>...</factor>`` payloads from free-text model answers."""

from __future__ import annotations

import re

# A payload never contains another opening tag. Answers that reason in the open
# (no <think> block) often mention "<factor>" without a closing tag; without this
# rule the match would run from that mention over the real tag to its </factor>.
_FACTOR_TAG_RE = re.compile(
    r"<factor\b[^>]*>((?:(?!<factor\b).)*?)</factor\s*>",
    re.DOTALL | re.IGNORECASE,
)


def extract_factor_expressions(text: str) -> list[str]:
    if not text:
        return []
    found: list[str] = []
    for raw in _FACTOR_TAG_RE.findall(text):
        expr = _clean_factor_payload(raw)
        if expr:
            found.append(expr)
    return found


def extract_factor_expression(text: str) -> str | None:
    """Return the last non-empty ``<factor>`` payload, if any."""
    found = extract_factor_expressions(text)
    return found[-1] if found else None


def _clean_factor_payload(raw: str) -> str:
    expr = (raw or "").strip()
    if expr.startswith("```"):
        lines = expr.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        expr = "\n".join(lines).strip()
    expr = expr.strip("`").strip()
    expr = expr.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
    return expr
