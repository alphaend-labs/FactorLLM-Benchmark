"""Offline unit tests for the three-tier benchmark."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from factorllm_benchmark.data.easy import load_easy_benchmark
from factorllm_benchmark.data.hard import load_hard_benchmark
from factorllm_benchmark.data.medium import load_medium_benchmark
from factorllm_benchmark.parsing.factor_tags import (
    extract_factor_expression,
    extract_factor_expressions,
)
from factorllm_benchmark.prompts.easy import SYSTEM_PROMPT
from factorllm_benchmark.prompts.hard_completeness import COMPLETENESS_JUDGE_SYSTEM_PROMPT
from factorllm_benchmark.runners.hard_profitability import HardProfitabilityRunner
from factorllm_benchmark.runners.hard_completeness import _normalise_completeness_result
from factorllm_benchmark.runners.unified import _merge_run_results
from factorllm_benchmark.scoring.easy_match import ast_canonical, easy_match, score_free_text
from factorllm_benchmark.utils.config import get_runtime_generation, load_config


def test_loaders_read_correct_sheets():
    easy = load_easy_benchmark(ROOT / "data" / "easy.jsonl")
    medium = load_medium_benchmark(ROOT / "data" / "medium.jsonl")
    hard = load_hard_benchmark(ROOT / "data" / "hard.jsonl")
    assert len(easy) == 100
    assert "query" in easy.columns and "reference_expression" in easy.columns
    assert str(easy.iloc[0]["sample_id"]).startswith("easy_")
    assert "$" in str(easy.iloc[0]["reference_expression"])
    assert len(medium) == 100
    assert "query" in medium.columns and "reference_expression" in medium.columns
    assert len(hard) == 50
    assert "query" in hard.columns and "key_point_of_answer" in hard.columns
    assert "expression_j_qlib" in hard.columns


def test_dollar_field_ast_match():
    score, reason = easy_match("$close+$open", "$open + $close")
    assert score == 100
    assert reason in {"string_match", "ast_match"}
    canon_a = ast_canonical("$low/$close")
    canon_b = ast_canonical("($low)/($close)")
    assert canon_a and canon_b and canon_a == canon_b


def test_ast_desugar_infix_function_synonyms():
    pairs = [
        ("$low/$close", "Div($low, $close)"),
        ("$close+$open", "Add($close, $open)"),
        ("$close-$open", "Sub($close, $open)"),
        ("2*$close", "Mul(2, $close)"),
        ("$close>$open", "Gt($close, $open)"),
        ("$close>=$open", "Ge($close, $open)"),
        ("$close<$open", "Lt($close, $open)"),
        ("If($close>$open,1,0)", "If(Gt($close,$open),1,0)"),
        ("Ref($close,5)", "Delay($close,5)"),
        ("$close**2", "Power($close,2)"),
        ("And($a,$b)", "$a&&$b"),
    ]
    for ref, pred in pairs:
        score, reason = easy_match(ref, pred)
        assert score == 100, f"{ref} vs {pred} -> {score} {reason}"


def test_ast_desugar_does_not_merge_distinct_operators():
    assert easy_match("Greater($close, $open)", "Gt($close, $open)")[0] == 0
    assert easy_match("Max($close, 5)", "Greater($close, 5)")[0] == 0


def test_free_text_formula_extraction():
    reference = "$low/$close"
    text = "可以这样构造因子：\n```\n$low / $close\n```\n解释：最低价相对收盘价。"
    matched = score_free_text(reference, text)
    assert matched.score == 100
    assert matched.matched_formula


def test_easy_prompt_uses_system_qlib_guidebook():
    query = "取收盘价滞后5期再除以当前收盘价"
    assert "资深金融量化因子分析师" in SYSTEM_PROMPT
    assert "Qlib" in SYSTEM_PROMPT
    assert "Ref(x, n)" in SYSTEM_PROMPT
    assert "Mean(x, n)" in SYSTEM_PROMPT
    assert "If(cond, x, y)" in SYSTEM_PROMPT
    assert "$factor" in SYSTEM_PROMPT
    assert "出现滞后" not in SYSTEM_PROMPT
    assert "出现「滞后" not in SYSTEM_PROMPT
    assert query not in SYSTEM_PROMPT
    assert "请使用 Ref" not in SYSTEM_PROMPT


def test_completeness_judge_uses_json_contract():
    result = {
        "completeness_score": "82",
        "completeness_short_analysis": "回答覆盖主要构造逻辑，但风险说明不完整。",
    }
    score, analysis = _normalise_completeness_result(result)
    assert score == 82
    assert "风险说明" in analysis
    assert "严格输出格式" in COMPLETENESS_JUDGE_SYSTEM_PROMPT


def test_medium_string_and_quoted_args():
    reference = 'PartialRatio($volume,240,"sum",210,240)*$s_dq_freeturnover'
    text = '最终表达式：PartialRatio($volume, 240, "sum", 210, 240) * $s_dq_freeturnover'
    matched = score_free_text(reference, text)
    assert matched.score == 100


def test_factor_tag_parse():
    text = "说明如下\n<factor>\nTS_SUM($return, 21)\n</factor>\n结束"
    assert extract_factor_expression(text) == "TS_SUM($return, 21)"
    assert extract_factor_expression("没有标签") is None


def test_factor_tag_parse_skips_unclosed_mentions():
    # Reasoning written in the open mentions the tag without closing it.
    text = (
        "The expression goes inside <factor> tags. Good.\n"
        "Check the window: 20 days.\n\n"
        "最终因子：\n<factor>\nTS_STD($high / Ref($close, 1) - 1, 20)\n</factor>"
    )
    assert extract_factor_expression(text) == "TS_STD($high / Ref($close, 1) - 1, 20)"
    assert extract_factor_expressions("<factor>A</factor> then <factor> x <factor>B</factor>") == [
        "A",
        "B",
    ]


def test_profitability_does_not_fallback_to_reference():
    extracted = HardProfitabilityRunner._extract_from_answer("只有文字，没有标签")
    assert extracted["expression"] == "NO_EXPRESSION_FOUND"


def test_ground_truth_backtests_every_reference_expression(tmp_path, monkeypatch):
    import factorllm_benchmark.runners.hard_profitability as hp

    captured = {}

    class FakeAdapter:
        def __init__(self, **kwargs):
            pass

        def run_full_library(self, expressions, model):
            captured[model] = expressions
            return {"IC": 0.0}

    monkeypatch.setattr(hp, "BacktestAdapter", FakeAdapter)
    config = {
        "paths": {
            "output_dir": str(tmp_path),
            "hard_data": str(ROOT / "data" / "hard.jsonl"),
            "backtest_config": "unused.yaml",
        }
    }
    runner = HardProfitabilityRunner(
        config, models=[], usage_logger=None, mode="full_library", ground_truth=True
    )
    runner.run()
    expressions = captured["expression_j_qlib"]
    assert len(expressions) == 50
    assert expressions[0]["sample_id"].startswith("seg_")


def test_precomputed_segments_select_their_dates():
    import pandas as pd
    import pytest

    from factorllm_benchmark.backtest.runner import select_dates

    index = pd.MultiIndex.from_product(
        [pd.to_datetime(["2020-12-31", "2021-01-04", "2022-01-04"]), ["SH600000"]],
        names=["datetime", "instrument"],
    )
    frame = pd.DataFrame({"x": [1.0, 2.0, 3.0]}, index=index)
    # backtest.yaml segments load as lists; they must filter like tuples and slices.
    for selector in (
        ["2021-01-01", "2021-12-31"],
        ("2021-01-01", "2021-12-31"),
        slice("2021-01-01", "2021-12-31"),
    ):
        assert select_dates(frame, selector)["x"].tolist() == [2.0]
    assert select_dates(frame, slice(None, "2021-01-04"))["x"].tolist() == [1.0, 2.0]
    with pytest.raises(TypeError):
        select_dates(frame, "test")


def test_runtime_generation_uses_model_temperature():
    config = load_config(ROOT / "configs" / "default.yaml")
    qwen = get_runtime_generation(config, "qwen3.8-27b")
    ds = get_runtime_generation(config, "deepseek-v4-pro")
    kimi = get_runtime_generation(config, "kimi-k3")
    assert qwen["temperature"] == 1.0
    assert ds["temperature"] == 1.0
    assert kimi["temperature"] == 0.6
    assert qwen["enable_thinking"] is True


def test_merge_preserves_medium():
    previous = {"task": "all", "models": ["a"], "parts": {"medium": {"ok": 1}, "easy": {"ok": 1}}}
    current = {"task": "hard", "models": ["a"], "parts": {"hard": {"stage1": {}}}}
    merged = _merge_run_results(previous, current)
    assert merged["parts"]["medium"]["ok"] == 1
    assert merged["parts"]["easy"]["ok"] == 1
    assert merged["task"] == "all"


def test_cli_accepts_medium():
    from factorllm_benchmark.cli import build_parser

    args = build_parser().parse_args(["--task", "medium", "--models", "qwen3.8-27b", "--dry-run"])
    assert args.task == "medium"


if __name__ == "__main__":
    tests = [
        test_loaders_read_correct_sheets,
        test_dollar_field_ast_match,
        test_ast_desugar_infix_function_synonyms,
        test_ast_desugar_does_not_merge_distinct_operators,
        test_free_text_formula_extraction,
        test_easy_prompt_uses_system_qlib_guidebook,
        test_completeness_judge_uses_json_contract,
        test_medium_string_and_quoted_args,
        test_factor_tag_parse,
        test_profitability_does_not_fallback_to_reference,
        test_runtime_generation_uses_model_temperature,
        test_merge_preserves_medium,
        test_cli_accepts_medium,
    ]
    for fn in tests:
        fn()
        print("OK", fn.__name__)
    print("all offline tests passed")


def test_failed_calls_are_retried_and_not_scored():
    import pandas as pd

    from factorllm_benchmark.data.hard import hard_answer_done
    from factorllm_benchmark.runners.formula_runner import accuracy_summary, output_col, score_col
    from factorllm_benchmark.scoring.hard_metrics import judge_score_summary

    answers = pd.DataFrame({"answer_of_m": ["<factor>$close</factor>", "[ERROR] timeout", None]})
    assert hard_answer_done(answers, 0, "m")
    assert not hard_answer_done(answers, 1, "m")

    answers["s"] = [80, None, None]
    totals = judge_score_summary(answers, "s", "answer_of_m")
    assert (totals["scored"], totals["avg_score"], totals["answer_errors"]) == (1, 80.0, 1)

    easy = pd.DataFrame(
        {
            output_col("m"): ['{"formula": "x"}', '{"error": "timeout"}', '{"formula": "y"}'],
            score_col("m"): [100, None, 0],
        }
    )
    totals = accuracy_summary(easy, "m")
    assert (totals["evaluated"], totals["errors"], totals["accuracy"]) == (2, 1, 50.0)


def test_merge_keeps_models_from_earlier_invocations():
    previous = {
        "parts": {
            "easy": {"models": {"a": {"accuracy": 50.0}, "b": {"accuracy": 70.0}}},
            "hard": {
                "profitability": {
                    "models": {"a": {"valid_factors": 3}},
                    "backtest_summary": {"a": {"IC": 0.01}},
                    "backtest_rows": {"full_library": [{"model": "a", "IC": 0.01}]},
                }
            },
        }
    }
    current = {
        "parts": {
            "easy": {"models": {"a": {"accuracy": 60.0}}},
            "hard": {
                "profitability": {
                    "models": {"b": {"valid_factors": 4}},
                    "backtest_summary": {},
                    "backtest_rows": {"full_library": []},
                }
            },
        }
    }
    parts = _merge_run_results(previous, current)["parts"]
    assert parts["easy"]["models"] == {"a": {"accuracy": 60.0}, "b": {"accuracy": 70.0}}
    prof = parts["hard"]["profitability"]
    assert set(prof["models"]) == {"a", "b"}
    assert prof["backtest_summary"] == {"a": {"IC": 0.01}}
    assert prof["backtest_rows"]["full_library"] == [{"model": "a", "IC": 0.01}]
