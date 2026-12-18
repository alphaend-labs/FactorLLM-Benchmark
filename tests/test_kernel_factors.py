"""alpha-kernel integration: expression checks that need no market data."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

pytest.importorskip("factor_kernel", reason="needs the [backtest] extra")

from factorllm_benchmark.backtest.custom_factor_calculator import CustomFactorCalculator
from factorllm_benchmark.backtest.kernel_factors import check_expression, to_kernel_expression


def test_return_field_is_expanded():
    assert to_kernel_expression("Mean($return, 5)") == "Mean(($close / Ref($close, 1) - 1), 5)"
    assert to_kernel_expression("$returns") == "$returns"


def test_every_hard_reference_expression_plans():
    rows = [json.loads(line) for line in (ROOT / "data" / "hard.jsonl").open(encoding="utf-8")]
    failures = {
        f"{row['segment_id']}/{column}": reason
        for row in rows
        for column in ("expression_i_qlib", "expression_j_qlib")
        if (reason := check_expression(row[column]))
    }
    assert not failures, failures


@pytest.mark.parametrize(
    "expression",
    [
        "Ref($close, 1) / Corr($close, $volume, 10)",
        "Div(Sub($close, $open), $open)",
        "IdxMax($high, 20) - IdxMin($low, 20)",
        "Rank(Std($close, 20), 10) + RANK($volume)",
        "TS_MEAN($return, 5) - DELAY($close, 1)",
    ],
)
def test_qlib_and_canonical_spellings_plan(expression):
    assert check_expression(expression) is None


@pytest.mark.parametrize(
    "expression, reason",
    [
        ("TS_DELTA($close, 3)", "unknown_operator"),
        ("Rank($close)", "invalid_operator_arity"),
        ("Mean($close,", "parse_error"),
    ],
)
def test_unknown_or_malformed_expressions_are_rejected(expression, reason):
    assert check_expression(expression).startswith(reason)


def test_cache_key_depends_on_kernel_version(tmp_path):
    calculator = CustomFactorCalculator(cache_dir=tmp_path, config={"data": {"market": "csi300"}})
    expr = "Mean($close, 5)"
    key = calculator._get_cache_key(expr)
    # A key from the expression alone would reuse values computed by the old
    # function library.
    assert key != hashlib.md5(expr.encode()).hexdigest()
    other = CustomFactorCalculator(cache_dir=tmp_path, config={"data": {"market": "csi500"}})
    assert other._get_cache_key(expr) != key


def test_cache_key_depends_on_kernel_commit(tmp_path, monkeypatch):
    from factorllm_benchmark.backtest import kernel_factors

    assert "+g" in kernel_factors.kernel_build()  # installed from a pinned git commit
    calculator = CustomFactorCalculator(cache_dir=tmp_path, config={"data": {"market": "csi300"}})
    key = calculator._get_cache_key("Mean($close, 5)")
    # A kernel fix that leaves the registry untouched must still miss the cache.
    monkeypatch.setattr(kernel_factors, "kernel_build", lambda: "0.1.0+gother")
    rebuilt = CustomFactorCalculator(cache_dir=tmp_path, config={"data": {"market": "csi300"}})
    assert rebuilt._get_cache_key("Mean($close, 5)") != key


def test_hard_operator_reference_matches_pinned_kernel():
    from factorllm_benchmark.backtest.operator_contract import render_operator_reference
    from factorllm_benchmark.prompts.hard_operators import OPERATOR_REFERENCE

    # On failure: run scripts/render_hard_operators.py and review the prompt change.
    assert render_operator_reference() == OPERATOR_REFERENCE


def test_every_listed_operator_plans_under_the_profile():
    import factor_kernel.api as fk

    from factorllm_benchmark.backtest.kernel_factors import run_spec_from_config
    from factorllm_benchmark.backtest.operator_contract import contract_operators

    caps = fk.get_kernel_capabilities(run_spec=run_spec_from_config({}), include_environment=False)
    probes = {op["name"]: op["probe_expression"] for op in caps["operators"]}
    failures = {
        op["name"]: reason
        for op in contract_operators()
        if (reason := check_expression(probes[op["name"]]))
    }
    assert not failures, failures


def test_hard_prompt_fields_and_example_plan():
    import re

    from factorllm_benchmark.parsing.factor_tags import extract_factor_expression
    from factorllm_benchmark.prompts.hard_stage1 import SYSTEM_PROMPT

    fields_section = SYSTEM_PROMPT.split("## 可用字段")[1].split("## 可用算子")[0]
    fields = set(re.findall(r"\$[a-z]+", fields_section))
    assert {"$close", "$volume", "$return", "$amount"} <= fields
    for name in fields:
        assert check_expression(name) is None, name
    example = extract_factor_expression(SYSTEM_PROMPT)
    assert example and check_expression(example) is None
