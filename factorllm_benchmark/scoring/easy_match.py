# -*- coding: utf-8 -*-
"""Formula extraction, normalization, and Easy/Medium Match scoring."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from ..parsing.factor_tags import extract_factor_expressions
from ..parsing.json_extract import strip_think_blocks

OPERATOR_ALIASES = {
    "delta": "ts_delta",
    "delay": "ts_delay",
    "std": "ts_std_dev",
    "std_dev": "ts_std_dev",
    "corr": "ts_corr",
    "cov": "ts_covariance",
    "mean": "ts_mean",
}

# Binary Qlib functions ↔ infix operators (case-insensitive on function name).
_BINARY_CALL_OPS = {
    "add": "+",
    "sub": "-",
    "mul": "*",
    "div": "/",
}

_COMPARISON_CALL_OPS = {
    "gt": ">",
    "ge": ">=",
    "lt": "<",
    "le": "<=",
    "eq": "==",
}

_LOGICAL_CALL_OPS = {
    "and": "&&",
    "or": "||",
}

_POWER_CALL_NAMES = frozenset({"power", "pow"})

# Ref/Delay are lag aliases in Qlib-style Easy references; do not merge with rolling Max/Min.
_REF_CALL_ALIASES = frozenset({"ref", "delay", "ts_delay"})


@dataclass
class ParseResult:
    ok: bool
    formula: str | None = None
    explanation: str | None = None
    raw_json: str | None = None
    error: str | None = None
    candidates: list[str] = field(default_factory=list)


@dataclass
class MatchResult:
    score: int
    reason: str
    matched_formula: str | None = None
    candidates: list[str] = field(default_factory=list)


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Extract a JSON object after stripping ``<think>...</think>`` spans."""
    if not text:
        return None
    from ..parsing.json_extract import extract_json

    try:
        obj = extract_json(text)
    except (ValueError, json.JSONDecodeError):
        return None
    return obj if isinstance(obj, dict) else None


def parse_model_output(text: str) -> ParseResult:
    """Best-effort formula parse from free text (JSON is optional)."""
    cleaned = strip_think_blocks(text or "")
    candidates = extract_formula_candidates(cleaned)
    formula = candidates[0] if candidates else None
    obj = extract_json_object(text)
    explanation = None
    raw_json = None
    if obj:
        raw_json = json.dumps(obj, ensure_ascii=False)
        json_formula = obj.get("formula") or obj.get("expression") or obj.get("answer")
        if isinstance(json_formula, str) and json_formula.strip():
            formula = json_formula.strip()
            if formula not in candidates:
                candidates.insert(0, formula)
        expl = obj.get("explanation")
        if expl is not None:
            explanation = str(expl)
    if formula:
        return ParseResult(
            ok=True,
            formula=formula,
            explanation=explanation,
            raw_json=raw_json,
            candidates=candidates,
        )
    return ParseResult(ok=False, error="无法从输出中解析因子表达式", candidates=candidates)


def extract_formula_candidates(text: str) -> list[str]:
    """Collect likely Qlib expressions from a free-text answer."""
    if not text:
        return []
    cleaned = strip_think_blocks(text)
    found: list[str] = []

    def _add(raw: str) -> None:
        expr = (raw or "").strip().strip("`").strip()
        expr = expr.replace("<|im_end|>", "").strip()
        if not expr or _looks_like_prose(expr):
            return
        if expr not in found:
            found.append(expr)

    for tagged in extract_factor_expressions(cleaned):
        _add(tagged)

    for fence in re.findall(r"```(?:[a-zA-Z0-9_+-]+)?\s*\n?(.*?)```", cleaned, re.DOTALL):
        for line in fence.splitlines():
            _add(line)

    for tick in re.findall(r"`([^`]+)`", cleaned):
        _add(tick)

    for line in cleaned.splitlines():
        stripped = line.strip().lstrip("-*").strip()
        if "$" in stripped or re.search(r"[A-Za-z_][A-Za-z0-9_]*\s*\(", stripped):
            _add(stripped)

    for start in _candidate_start_indexes(cleaned):
        parsed = parse_expression_prefix(cleaned[start:])
        if parsed:
            _add(parsed)

    return found


def _looks_like_prose(expr: str) -> bool:
    if len(expr) > 500:
        return True
    if re.search(r"[\u4e00-\u9fff]", expr) and "$" not in expr and "(" not in expr:
        return True
    if " " in expr and "$" not in expr and "(" not in expr:
        return True
    return False


def _candidate_start_indexes(text: str) -> list[int]:
    starts: list[int] = []
    for match in re.finditer(r"\$[A-Za-z_]|[A-Za-z_][A-Za-z0-9_]*\s*\(", text):
        starts.append(match.start())
    return starts


def normalize_formula(formula: str) -> str:
    """Apply canonical normalization for string comparison."""
    s = formula.strip()
    s = s.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
    s = re.sub(r"\s+", "", s)

    s = re.sub(r"(?<![\w\d)$])-(?=[\w($])", "(-1)*", s)

    for alias, official in OPERATOR_ALIASES.items():
        s = re.sub(rf"\b{alias}\(", f"{official}(", s, flags=re.IGNORECASE)

    s = _normalize_comparisons(s)

    while True:
        if s.startswith("(") and s.endswith(")"):
            inner = s[1:-1]
            if _balanced_parens(inner):
                s = inner
                continue
        break
    return s


def _balanced_parens(s: str) -> bool:
    depth = 0
    in_str: str | None = None
    for ch in s:
        if in_str:
            if ch == in_str:
                in_str = None
            continue
        if ch in ('"', "'"):
            in_str = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def _normalize_comparisons(s: str) -> str:
    """Flip > comparisons to canonical < form when possible."""
    # Exclude commas so we do not rewrite comparisons inside multi-arg calls (e.g. If).
    pattern = re.compile(r"\(([^(),]+?)>([^(),]+?)\)")
    prev = None
    while prev != s:
        prev = s
        s = pattern.sub(lambda m: f"({m.group(2).strip()}<{m.group(1).strip()})", s)
    return s


@dataclass(frozen=True)
class ASTNode:
    kind: str
    value: str | None = None
    children: tuple["ASTNode", ...] = ()

    def canonical(self) -> str:
        if self.kind == "num":
            return f"n:{self.value}"
        if self.kind == "str":
            return f"s:{self.value}"
        if self.kind == "var":
            return f"v:{self.value}"
        if self.kind == "unary":
            return f"u:{self.value}:{self.children[0].canonical()}"
        if self.kind == "binop":
            left, right = self.children
            op = self.value or ""
            if op in ("+", "*") and left.kind == "binop" and right.kind == "binop":
                parts = sorted([left.canonical(), right.canonical()])
                return f"b:{op}:{'|'.join(parts)}"
            if op in ("+", "*") and left.kind != "binop" and right.kind != "binop":
                parts = sorted([left.canonical(), right.canonical()])
                return f"b:{op}:{'|'.join(parts)}"
            return f"b:{op}:{left.canonical()}:{right.canonical()}"
        if self.kind == "call":
            args = ",".join(c.canonical() for c in self.children)
            name = (self.value or "").lower()
            return f"c:{name}({args})"
        if self.kind == "compare":
            left, right = self.children
            op = self.value or "<"
            if op == ">":
                return f"cmp:<:{right.canonical()}:{left.canonical()}"
            return f"cmp:{op}:{left.canonical()}:{right.canonical()}"
        if self.kind == "power":
            base, exp = self.children
            return f"p:{base.canonical()}:{exp.canonical()}"
        return f"?:{self.value}"


def desugar_ast(node: ASTNode) -> ASTNode:
    """Normalize function-form arithmetic/comparisons to infix-style AST nodes."""
    if node.kind in ("num", "str", "var"):
        return node
    if node.kind == "unary":
        return ASTNode("unary", node.value, (desugar_ast(node.children[0]),))
    if node.kind == "binop":
        left, right = node.children
        return ASTNode("binop", node.value, (desugar_ast(left), desugar_ast(right)))
    if node.kind == "compare":
        left, right = node.children
        return ASTNode("compare", node.value, (desugar_ast(left), desugar_ast(right)))
    if node.kind == "power":
        base, exp = node.children
        return ASTNode("power", "^", (desugar_ast(base), desugar_ast(exp)))
    if node.kind == "call":
        name = (node.value or "").lower()
        args = tuple(desugar_ast(child) for child in node.children)
        if name in _REF_CALL_ALIASES and len(args) == 2:
            return ASTNode("call", "Ref", args)
        if name in _BINARY_CALL_OPS and len(args) == 2:
            return ASTNode("binop", _BINARY_CALL_OPS[name], args)
        if name in _COMPARISON_CALL_OPS and len(args) == 2:
            return ASTNode("compare", _COMPARISON_CALL_OPS[name], args)
        if name in _POWER_CALL_NAMES and len(args) == 2:
            return ASTNode("power", "^", args)
        if name in _LOGICAL_CALL_OPS and len(args) == 2:
            return ASTNode("binop", _LOGICAL_CALL_OPS[name], args)
        return ASTNode("call", node.value, args)
    return node


class _Tokenizer:
    def __init__(self, src: str):
        self.src = src
        self.i = 0

    def _peek(self) -> str | None:
        return self.src[self.i] if self.i < len(self.src) else None

    def _advance(self) -> str | None:
        ch = self._peek()
        if ch is not None:
            self.i += 1
        return ch

    def _read_number(self) -> str:
        start = self.i
        while self._peek() and (self._peek().isdigit() or self._peek() == "."):
            self._advance()
        if self._peek() and self._peek() in "eE":
            self._advance()
            if self._peek() and self._peek() in "+-":
                self._advance()
            while self._peek() and self._peek().isdigit():
                self._advance()
        return self.src[start : self.i]

    def _read_ident(self) -> str:
        start = self.i
        while self._peek() and (self._peek().isalnum() or self._peek() == "_"):
            self._advance()
        return self.src[start : self.i]

    def _read_string(self, quote: str) -> str:
        self._advance()
        start = self.i
        while self._peek() and self._peek() != quote:
            if self._peek() == "\\" and self.i + 1 < len(self.src):
                self._advance()
            self._advance()
        val = self.src[start : self.i]
        if self._peek() == quote:
            self._advance()
        return val

    def next_token(self) -> tuple[str, str] | None:
        while self._peek() and self._peek().isspace():
            self._advance()
        ch = self._peek()
        if ch is None:
            return None
        if ch in ('"', "'"):
            return ("STR", self._read_string(ch))
        if ch == "$":
            self._advance()
            ident = self._read_ident()
            if ident:
                return ("IDENT", "$" + ident)
            return ("OP", "$")
        if ch.isdigit() or (
            ch == "." and self.i + 1 < len(self.src) and self.src[self.i + 1].isdigit()
        ):
            return ("NUM", self._read_number())
        if ch.isalpha() or ch == "_":
            return ("IDENT", self._read_ident())
        if ch == "*":
            self._advance()
            if self._peek() == "*":
                self._advance()
                return ("OP", "**")
            return ("OP", "*")
        self._advance()
        two = self.src[self.i - 1 : self.i + 1]
        if two in ("<=", ">=", "==", "&&", "||"):
            self._advance()
            return ("OP", two)
        if ch in "+-/(),<>=^":
            return ("OP", ch)
        return ("OP", ch)


class _Parser:
    def __init__(self, src: str):
        self.tok = _Tokenizer(src)
        self.cur = self.tok.next_token()

    def _eat(self, kind: str | None = None, val: str | None = None) -> tuple[str, str]:
        if self.cur is None:
            raise ValueError("unexpected end")
        tk, tv = self.cur
        if kind and tk != kind:
            raise ValueError(f"expected {kind}, got {tk}")
        if val and tv != val:
            raise ValueError(f"expected {val}, got {tv}")
        self.cur = self.tok.next_token()
        return tk, tv

    def parse(self) -> ASTNode:
        node = self._parse_expr()
        if self.cur is not None:
            raise ValueError("trailing tokens")
        return node

    def parse_prefix(self) -> tuple[ASTNode, int]:
        node = self._parse_expr()
        return node, self.tok.i

    def _parse_expr(self) -> ASTNode:
        return self._parse_compare()

    def _parse_compare(self) -> ASTNode:
        left = self._parse_or()
        if self.cur and self.cur[0] == "OP" and self.cur[1] in ("<", ">", "<=", ">=", "=="):
            op = self.cur[1]
            self._eat("OP", op)
            right = self._parse_or()
            return ASTNode("compare", op, (left, right))
        return left

    def _parse_or(self) -> ASTNode:
        left = self._parse_and()
        while self.cur and self.cur[0] == "OP" and self.cur[1] == "||":
            self._eat("OP", "||")
            right = self._parse_and()
            left = ASTNode("binop", "||", (left, right))
        return left

    def _parse_and(self) -> ASTNode:
        left = self._parse_add()
        while self.cur and self.cur[0] == "OP" and self.cur[1] == "&&":
            self._eat("OP", "&&")
            right = self._parse_add()
            left = ASTNode("binop", "&&", (left, right))
        return left

    def _parse_add(self) -> ASTNode:
        left = self._parse_mul()
        while self.cur and self.cur[0] == "OP" and self.cur[1] in ("+", "-"):
            op = self.cur[1]
            self._eat("OP", op)
            right = self._parse_mul()
            left = ASTNode("binop", op, (left, right))
        return left

    def _parse_mul(self) -> ASTNode:
        left = self._parse_power()
        while self.cur and self.cur[0] == "OP" and self.cur[1] in ("*", "/"):
            op = self.cur[1]
            self._eat("OP", op)
            right = self._parse_power()
            left = ASTNode("binop", op, (left, right))
        return left

    def _parse_power(self) -> ASTNode:
        left = self._parse_unary()
        if self.cur and self.cur[0] == "OP" and self.cur[1] in ("^", "**"):
            self._eat("OP", self.cur[1])
            right = self._parse_power()
            return ASTNode("power", "^", (left, right))
        return left

    def _parse_unary(self) -> ASTNode:
        if self.cur and self.cur[0] == "OP" and self.cur[1] == "-":
            self._eat("OP", "-")
            child = self._parse_unary()
            return ASTNode("unary", "-", (child,))
        return self._parse_atom()

    def _parse_atom(self) -> ASTNode:
        if self.cur is None:
            raise ValueError("unexpected end in atom")
        tk, tv = self.cur
        if tk == "NUM":
            self._eat("NUM")
            return ASTNode("num", tv)
        if tk == "STR":
            self._eat("STR")
            return ASTNode("str", tv)
        if tk == "IDENT":
            self._eat("IDENT")
            if self.cur and self.cur[0] == "OP" and self.cur[1] == "(":
                self._eat("OP", "(")
                args: list[ASTNode] = []
                if not (self.cur and self.cur[0] == "OP" and self.cur[1] == ")"):
                    args.append(self._parse_expr())
                    while self.cur and self.cur[0] == "OP" and self.cur[1] == ",":
                        self._eat("OP", ",")
                        args.append(self._parse_expr())
                self._eat("OP", ")")
                name = OPERATOR_ALIASES.get(tv.lower(), tv)
                return ASTNode("call", name, tuple(args))
            return ASTNode("var", tv)
        if tk == "OP" and tv == "(":
            self._eat("OP", "(")
            node = self._parse_expr()
            self._eat("OP", ")")
            return node
        raise ValueError(f"unexpected token {tk}:{tv}")


def ast_canonical(formula: str) -> str | None:
    try:
        node = desugar_ast(_Parser(formula).parse())
        return node.canonical()
    except (ValueError, IndexError):
        return None


def parse_expression_prefix(text: str) -> str | None:
    if not text:
        return None
    try:
        parser = _Parser(text)
        _node, end = parser.parse_prefix()
        snippet = text[:end].strip()
        return snippet or None
    except (ValueError, IndexError):
        return None


def easy_match(reference: str, predicted: str) -> tuple[int, str]:
    """
    Return (score, reason) where score is 0 or 100.
    """
    ref_norm = normalize_formula(reference)
    pred_norm = normalize_formula(predicted)

    if ref_norm == pred_norm:
        return 100, "string_match"

    ref_ast = ast_canonical(ref_norm)
    pred_ast = ast_canonical(pred_norm)
    if ref_ast and pred_ast and ref_ast == pred_ast:
        return 100, "ast_match"

    return 0, "mismatch"


def score_free_text(reference: str, text: str) -> MatchResult:
    """Score a free-text answer: 100 if any candidate matches reference."""
    cleaned = strip_think_blocks(text or "")
    candidates = extract_formula_candidates(cleaned)
    ref_norm = normalize_formula(reference)
    compact = re.sub(r"\s+", "", cleaned)
    if ref_norm and ref_norm in compact:
        matched = next((c for c in candidates if normalize_formula(c) == ref_norm), reference)
        return MatchResult(100, "string_match", matched_formula=matched, candidates=candidates)

    for cand in candidates:
        score, reason = easy_match(reference, cand)
        if score == 100:
            return MatchResult(score, reason, matched_formula=cand, candidates=candidates)
    return MatchResult(0, "mismatch", matched_formula=None, candidates=candidates)
