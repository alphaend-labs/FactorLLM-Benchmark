#!/usr/bin/env python3
"""Hard smoke test: 3 questions, qwen3.8-27b + judge deepseek-v4-pro."""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from tests.smoke_common import (  # noqa: E402
    EVAL_MODEL,
    JUDGE_MODEL,
    SmokeFailure,
    cleanup_tmp,
    make_temp_experiment,
    preflight,
    run_phase,
)

HARD_START = 1
HARD_END = 3


def _ensure_backtest_pipeline(config: dict, experiment_root: Path) -> None:
    bt_json = experiment_root / "hard" / "stage2_profitability" / "backtest_metrics.json"
    if bt_json.exists():
        try:
            payload = json.loads(bt_json.read_text(encoding="utf-8"))
            full_rows = payload.get("full_library") or []
            if full_rows and any(row.get("IC") is not None for row in full_rows):
                return
        except (json.JSONDecodeError, OSError):
            pass

    print("[smoke-hard] 模型未产出可回测 <factor>，改用 1 条标准表达式验证回测链路")
    from factorllm_benchmark.backtest.adapter import BacktestAdapter
    from factorllm_benchmark.data.hard import load_hard_benchmark

    df = load_hard_benchmark(config["paths"]["hard_data"])
    col = "expression_j_qlib"
    expr = str(df.at[0, col]).strip()
    if not expr:
        raise SmokeFailure("Hard 第一题缺少 expression_j_qlib")
    adapter = BacktestAdapter(
        backtest_config_path=config["paths"]["backtest_config"],
        output_dir=str(
            experiment_root / "hard" / "stage2_profitability" / "smoke_pipeline_backtest"
        ),
    )
    metrics = adapter.run_full_library(
        [{"name": "smoke_pipeline_factor", "expression": expr}],
        f"{EVAL_MODEL}_smoke_pipeline",
    )
    if metrics.get("IC") is None:
        raise SmokeFailure(f"回测链路未返回 IC: {metrics}")
    print(f"[smoke-hard] pipeline backtest OK: IC={metrics.get('IC')}")


def _validate(results: dict, experiment_root: Path) -> None:
    hard = (results.get("parts") or {}).get("hard") or {}
    stage1 = hard.get("stage1") or {}
    s1 = stage1.get("models", {}).get(EVAL_MODEL, {})
    done = int(s1.get("new", 0) or 0) + int(s1.get("skipped", 0) or 0)
    if int(s1.get("errors", 0) or 0) > 0:
        raise SmokeFailure(f"Hard stage1 推理错误 errors={s1.get('errors')}")
    if done < (HARD_END - HARD_START + 1):
        raise SmokeFailure(f"Hard stage1 未覆盖 3 题 (new+skipped={done})")
    for key in ("completeness", "explainability", "profitability"):
        if key not in hard:
            raise SmokeFailure(f"缺少 Hard {key}")
    answers = experiment_root / "hard" / "stage1" / "answers.json"
    extracted = experiment_root / "hard" / "stage2_profitability" / "extracted.json"
    if not answers.exists():
        raise SmokeFailure(f"未生成 stage1 answers: {answers}")
    if not extracted.exists():
        raise SmokeFailure(f"未生成 factor 提取结果: {extracted}")


def run_smoke(*, keep_tmpdir: bool = False) -> None:
    from factorllm_benchmark.utils.config import ensure_offroot_runtime_caches, load_config
    from factorllm_benchmark.utils.logging_setup import setup_logging

    cache_root = ensure_offroot_runtime_caches()
    setup_logging("INFO")
    print(f"[smoke-hard] runtime caches -> {cache_root}")
    print(f"[smoke-hard] eval={EVAL_MODEL} judge={JUDGE_MODEL} questions={HARD_START}-{HARD_END}")
    config = load_config(_ROOT / "configs" / "default.yaml")
    preflight(config, need_judge=True, need_qlib=True)
    smoke_cfg, experiment, tmp_root = make_temp_experiment(config, task="hard")
    print(f"[smoke-hard] experiment: {experiment.root}")
    try:
        results = run_phase(
            config=smoke_cfg,
            experiment=experiment,
            task="hard",
            hard_stage="all",
            start=HARD_START,
            end=HARD_END,
            backtest_mode="full_library",
            skip_backtest=False,
        )
        _validate(results, experiment.root)
        _ensure_backtest_pipeline(smoke_cfg, experiment.root)
    finally:
        cleanup_tmp(tmp_root, keep_tmpdir)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Hard smoke test")
    parser.add_argument("--keep-tmpdir", action="store_true")
    args = parser.parse_args(argv)
    try:
        run_smoke(keep_tmpdir=args.keep_tmpdir)
    except SmokeFailure as exc:
        print(f"SMOKE FAILED: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001
        print(f"SMOKE FAILED (unexpected): {type(exc).__name__}: {exc}", file=sys.stderr)
        traceback.print_exc()
        return 1
    print("SMOKE PASSED: Hard(3)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
