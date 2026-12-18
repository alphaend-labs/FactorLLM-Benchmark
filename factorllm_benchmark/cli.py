#!/usr/bin/env python3
"""FactorLLM-Benchmark CLI.

Examples:
  factorllm-benchmark --task all --models deepseek-v4-pro,qwen-3.8-max
  factorllm-benchmark --task easy --models qwen-3.8-max --start 1 --end 5 --dry-run
  factorllm-benchmark --task hard --hard-stage stage1 --models factorllm-1.0-qwen3.8-27b-report
  factorllm-benchmark --task hard --hard-stage stage2-profitability --skip-backtest
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="FactorLLM-Benchmark：评测 Easy / Medium / Hard",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--task",
        choices=["easy", "medium", "hard", "all"],
        default="all",
        help="评测任务：easy / medium / hard / all（默认 all）",
    )
    p.add_argument(
        "--hard-stage",
        choices=[
            "all",
            "stage1",
            "stage2-completeness",
            "stage2-explainability",
            "stage2-profitability",
        ],
        default="all",
        help="Hard 子阶段（仅 --task hard/all 时生效）",
    )
    p.add_argument(
        "--models",
        default=None,
        help="被评测模型，逗号分隔。默认读取 config.models",
    )
    p.add_argument("--judge-model", default=None, help="Hard Judge 模型")
    p.add_argument("--config", default="configs/default.yaml", help="配置文件路径")
    p.add_argument("--start", type=int, default=1, help="起始题号（1-based）")
    p.add_argument("--end", type=int, default=0, help="结束题号（1-based，0=全部）")
    p.add_argument("--resume", action="store_true", default=True, help="断点续跑（默认开启）")
    p.add_argument("--no-resume", action="store_true", help="禁用断点续跑")
    p.add_argument("--overwrite", action="store_true", help="覆盖已有结果")
    p.add_argument("--dry-run", action="store_true", help="只走流程，不调用模型")
    p.add_argument(
        "--concurrency",
        type=int,
        default=None,
        help="同时进行的模型调用数（API / vLLM 后端；默认读 generation.concurrency）",
    )
    p.add_argument(
        "--mode",
        choices=["all", "full_library", "incremental", "single_factor"],
        default="all",
        help="Hard 回测模式",
    )
    p.add_argument(
        "--backtest-workers",
        type=int,
        default=None,
        help="Hard profitability：同时回测的模型数（各占一个进程；默认 1，即逐个模型）",
    )
    p.add_argument(
        "--skip-backtest",
        action="store_true",
        help="Hard profitability：仅提取表达式，不跑 Qlib 回测",
    )
    p.add_argument("--ground-truth", action="store_true", help="回测 Hard 题库中的参考表达式")
    p.add_argument(
        "--ground-truth-column",
        default="expression_j_qlib",
        help="ground-truth 表达式列名",
    )
    p.add_argument("--user", default=None, help="用量日志操作人")
    p.add_argument(
        "--resume-dir",
        default=None,
        help="续跑指定实验目录（outputs/<run_id>/）；未指定则每次新建实验目录",
    )
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    from factorllm_benchmark.runners.unified import UnifiedBenchmarkRunner
    from factorllm_benchmark.utils.config import load_config
    from factorllm_benchmark.utils.experiment import ExperimentSession
    from factorllm_benchmark.utils.logging_setup import attach_experiment_console_log, setup_logging
    from factorllm_benchmark.utils.usage import UsageLogger

    setup_logging(args.log_level)
    config = load_config(args.config)
    if args.concurrency is not None:
        config.setdefault("generation", {})["concurrency"] = max(1, args.concurrency)
    if args.backtest_workers is not None:
        config["backtest_workers"] = max(1, args.backtest_workers)
    outputs_root = Path(config["paths"]["output_dir"])

    models = (
        [m.strip() for m in args.models.split(",") if m.strip()]
        if args.models
        else list(config.get("models", []))
    )
    if not models:
        print("未指定模型。请通过 --models 或 config.models 配置。", file=sys.stderr)
        return 1

    for model in models:
        if model not in config.get("llm", {}) or not isinstance(config["llm"].get(model), dict):
            print(f"配置中未找到模型定义: {model}", file=sys.stderr)
            return 1

    resume = False if args.no_resume or args.overwrite else True

    if args.resume_dir:
        experiment = ExperimentSession.resume(args.resume_dir)
        experiment.meta.models = list(models)
        experiment.meta.task = args.task
        experiment.meta.hard_stage = args.hard_stage
        experiment.root.joinpath(ExperimentSession.MANIFEST).write_text(
            json.dumps(experiment.meta.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"续跑实验目录: {experiment.root}")
    else:
        experiment = ExperimentSession.create(
            outputs_root,
            task=args.task,
            hard_stage=args.hard_stage,
            models=models,
            judge_model=args.judge_model,
            user=args.user,
            dry_run=args.dry_run,
            skip_backtest=args.skip_backtest,
        )
        print(f"新建实验目录: {experiment.root}")

    # Capture this invocation's terminal output under the experiment dir
    attach_experiment_console_log(
        experiment.root,
        task=args.task,
        hard_stage=args.hard_stage,
        models=models,
        level=args.log_level,
        argv=sys.argv,
    )

    config["paths"]["output_dir"] = str(experiment.root)
    usage_logger = UsageLogger(experiment.logs_dir, user=args.user, session_tag="run")

    runner = UnifiedBenchmarkRunner(
        config=config,
        models=models,
        usage_logger=usage_logger,
        experiment=experiment,
        task=args.task,
        hard_stage=args.hard_stage,
        judge_model=args.judge_model,
        resume=resume,
        overwrite=args.overwrite,
        dry_run=args.dry_run,
        start=args.start,
        end=args.end,
        backtest_mode=args.mode,
        skip_backtest=args.skip_backtest,
        ground_truth=args.ground_truth,
        ground_truth_column=args.ground_truth_column,
    )
    runner.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
