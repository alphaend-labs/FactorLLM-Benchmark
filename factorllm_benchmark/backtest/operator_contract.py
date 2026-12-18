"""Operator list for the Hard stage1 prompt, derived from alpha-kernel.

The rules match the operator contract of AlphaEnd's factor-mining pipeline, so
the benchmark asks models for what production asks of them:

- operators the kernel can execute under this project's run contract
  (``provider_extended_window`` history, pandas backend, Qlib available);
- minus operators that need something the backtest does not supply, such as
  an industry field;
- minus ``VOCABULARY_EXCLUSIONS``: aliases and compatibility variants that
  would only show the same mathematics under a second name.

The prompt itself uses the rendered text frozen in
``factorllm_benchmark/prompts/hard_operators.py``, because the prompt is part of
the benchmark and must not change with the installed kernel.
``scripts/render_hard_operators.py`` rewrites that file, and a test fails
when it no longer matches the pinned kernel.
"""

from __future__ import annotations

from typing import Any, Dict, List

# Shared with the factor-mining pipeline's operator contract, reasons included.
VOCABULARY_EXCLUSIONS: Dict[str, str] = {
    # --- aliases of advertised names ---
    "MEAN": "rolling alias of TS_MEAN",
    "STD": "rolling alias of TS_STD",
    "SUM": "rolling alias of TS_SUM",
    "VAR": "rolling alias of TS_VAR",
    "DECAY_LINEAR": "canonical spelling of the advertised DECAYLINEAR",
    "HIGH_DAY": "canonical spelling of the advertised HIGHDAY",
    "LOW_DAY": "canonical spelling of the advertised LOWDAY",
    "REGRESSION_BETA": "canonical spelling of the advertised REGBETA",
    "REGRESSION_BETA_SEQUENCE": "dead sequence_length argument; same as TS_SLOPE",
    "REGRESSION_RESIDUAL_SEQUENCE": "dead sequence_length argument; same as TS_RESI",
    # --- function_lib compatibility variants ---
    "TS_MAD_MEDIAN": "function_lib variant of TS_MAD",
    "TS_PCTCHANGE_ZERO_FILL": "function_lib variant of TS_PCTCHANGE",
    "WMA_EXP_DECAY_0P9": "function_lib variant of WMA (fixed decay)",
    "SMA_EWM_ADJUSTED": "function_lib variant of SMA",
    "RSI_EMA_SPAN": "function_lib variant of RSI",
    "KURT_BIASED": "function_lib variant of KURT",
    "SKEW_BIASED": "function_lib variant of SKEW",
    "TS_KURT_BIASED": "function_lib variant of TS_KURT",
    "TS_SKEW_BIASED": "function_lib variant of TS_SKEW",
    # --- sample/population duplicates of an advertised default ---
    "CS_STD_SAMPLE": "same definition as the advertised CS_STD",
    "CS_STD_POPULATION": "population variant of CS_STD",
    "ZSCORE_SAMPLE": "same definition as the advertised ZSCORE",
    "ZSCORE_POPULATION": "population variant of ZSCORE",
}

# The backtest evaluates through Qlib, so this condition is always met.
_MET_CONDITIONS = {"requires_qlib_expression_engine"}

_SCOPE_SECTIONS = [
    ("cross_sectional", "Cross-sectional Functions"),
    ("time_series", "Time-Series Functions"),
    ("elementwise", "Element-wise Mathematical Functions"),
    ("mixed", "Cross-sectional / Time-Series Functions"),
    ("logical", "Conditional and Logical Functions"),
]

_SERIES_ARG_NAMES = ("A", "B", "C")
_SCALAR_ARG_SYMBOLS = {
    "window": "n",
    "lag": "p",
    "quantile": "q",
    "number": "n",
    "span": "n",
    "series_or_number": "B",
    "condition": "C1",
    "positive_integer": "p",
    "sequence_length": "m",
    "smoothing_numerator": "m",
    "decay": "d",
}

_SYNTAX_NOTES = """\
### Conditional and Logical Expressions
- **(C1)&&(C2)**: Logical operation "and". Both C1 and C2 are logical expressions, such as A > B.
- **(C1)||(C2)**: Logical operation "or". Both C1 and C2 are logical expressions, such as A > B.
- **(C1)?(A):(B)**: Logical operation "If condition C1 holds, then A, otherwise B". C1 is a \
logical expression, such as A > B."""


def contract_operators() -> List[Dict[str, Any]]:
    """Registry rows of the operators offered to the model, in registry order."""
    import factor_kernel.api as fk

    from .kernel_factors import run_spec_from_config

    caps = fk.get_kernel_capabilities(run_spec=run_spec_from_config({}), include_environment=False)
    allowed = set()
    for op in caps["operators"]:
        verdict = op["backends"]["pandas"]
        unmet = {c["code"] for c in verdict["conditions"]} - _MET_CONDITIONS
        if verdict["executable"] and not unmet and op["name"] not in VOCABULARY_EXCLUSIONS:
            allowed.add(op["name"])
    registry = {name: spec.to_dict() for name, spec in fk.DEFAULT_OPERATOR_REGISTRY.items()}
    return [op for name, op in registry.items() if name in allowed]


def _render_signature(op: Dict[str, Any]) -> str:
    args = []
    series_seen = 0
    for kind in op.get("argument_kinds") or ["series"]:
        if kind == "series":
            args.append(_SERIES_ARG_NAMES[series_seen])
            series_seen += 1
        else:
            args.append(_SCALAR_ARG_SYMBOLS.get(kind, kind))
    return f"{op['name']}({', '.join(args)})"


def render_operator_reference() -> str:
    """Markdown operator reference, grouped by scope like the factor-mining pipeline's prompt."""
    by_scope: Dict[str, List[Dict[str, Any]]] = {}
    for op in contract_operators():
        by_scope.setdefault(op["scope"], []).append(op)

    lines = []
    for scope, title in _SCOPE_SECTIONS:
        ops = by_scope.pop(scope, [])
        if not ops:
            continue
        lines.append(f"### {title}")
        for op in ops:
            desc = str(op.get("description") or "").strip()
            if op.get("min_window") is not None:
                desc = f"{desc} Requires n >= {op['min_window']}.".strip()
            lines.append(f"- **{_render_signature(op)}**: {desc}")
        lines.append("")
    if by_scope:
        raise ValueError(f"Unrendered operator scopes: {sorted(by_scope)}")
    lines.append(_SYNTAX_NOTES)
    return "\n".join(lines)
