"""Unified Easy + Hard orchestration."""

from __future__ import annotations

import json
import logging
from typing import Any

from ..utils.experiment import ExperimentSession
from ..reporting.usage_aggregate import (
    build_experiment_usage_report,
    usage_rows_for_excel,
    write_api_usage_totals,
)
from ..reporting.summary_excel import write_experiment_summary, write_summary_md
from ..utils.usage import UsageLogger
from .easy_runner import EasyBenchmarkRunner
from .hard_completeness import HardCompletenessRunner
from .hard_explainability import HardExplainabilityRunner
from .hard_profitability import HardProfitabilityRunner
from .hard_stage1 import HardStage1Runner
from .medium_runner import MediumBenchmarkRunner

logger = logging.getLogger(__name__)


def _merge_stage(previous: Any, current: Any) -> Any:
    """One stage of the run summary: this run's models replace their old entries.

    Models evaluated only in an earlier invocation keep their results, so a
    run over a subset of models does not drop the others from the summary.
    Profitability backtest metrics and rows are merged the same way.
    """
    if current is None:
        return previous
    if not isinstance(previous, dict) or not isinstance(current, dict):
        return current
    merged = dict(current)
    for key in ("models", "backtest_summary"):
        if isinstance(previous.get(key), dict) and isinstance(current.get(key), dict):
            merged[key] = {**previous[key], **current[key]}
    prev_rows, cur_rows = previous.get("backtest_rows"), current.get("backtest_rows")
    if isinstance(prev_rows, dict) and isinstance(cur_rows, dict):
        rows = {}
        for mode in prev_rows.keys() | cur_rows.keys():
            new = cur_rows.get(mode) or []
            fresh = {r.get("model") for r in new}
            rows[mode] = [r for r in prev_rows.get(mode) or [] if r.get("model") not in fresh] + new
        merged["backtest_rows"] = rows
    return merged


def _merge_run_results(previous: dict[str, Any] | None, current: dict[str, Any]) -> dict[str, Any]:
    """Merge prior experiment summary parts into a partial re-run.

    When resuming with e.g. ``--task hard --hard-stage stage2-profitability``,
    only profitability is recomputed; Easy / other Hard stages from the existing
    ``run_summary.json`` must be preserved.
    """
    if not previous:
        return current

    prev_parts = previous.get("parts") or {}
    cur_parts = current.setdefault("parts", {})

    for part in ("easy", "medium"):
        if part in prev_parts:
            cur_parts[part] = _merge_stage(prev_parts[part], cur_parts.get(part))

    prev_hard = prev_parts.get("hard") or {}
    if isinstance(prev_hard, dict):
        cur_hard = cur_parts.get("hard")
        if not isinstance(cur_hard, dict):
            cur_hard = {}
            cur_parts["hard"] = cur_hard
        for key, value in prev_hard.items():
            cur_hard[key] = _merge_stage(value, cur_hard.get(key))

    # Prefer the broader historical task label for display (e.g. keep "all")
    prev_task = previous.get("task")
    cur_task = current.get("task")
    if prev_task == "all":
        current["task"] = "all"
    elif prev_task and cur_task and prev_task != cur_task:
        known = {"easy", "medium", "hard"}
        if {prev_task, cur_task} <= known or prev_task in known:
            current["task"] = "all"

    prev_models = previous.get("models") or []
    cur_models = current.get("models") or []
    current["models"] = list(dict.fromkeys([*prev_models, *cur_models]))
    return current


class UnifiedBenchmarkRunner:
    def __init__(
        self,
        config: dict[str, Any],
        models: list[str],
        usage_logger: UsageLogger,
        experiment: ExperimentSession,
        task: str = "all",
        hard_stage: str = "all",
        judge_model: str | None = None,
        resume: bool = True,
        overwrite: bool = False,
        dry_run: bool = False,
        start: int = 1,
        end: int = 0,
        backtest_mode: str = "all",
        skip_backtest: bool = False,
        ground_truth: bool = False,
        ground_truth_column: str = "expression_j_qlib",
    ):
        self.config = config
        self.models = models
        self.usage_logger = usage_logger
        self.experiment = experiment
        self.task = task
        self.hard_stage = hard_stage
        self.judge_model = judge_model
        self.resume = resume
        self.overwrite = overwrite
        self.dry_run = dry_run
        self.start = start
        self.end = end
        self.backtest_mode = backtest_mode
        self.skip_backtest = skip_backtest
        self.ground_truth = ground_truth
        self.ground_truth_column = ground_truth_column

    def run(self) -> dict[str, Any]:
        results: dict[str, Any] = {"models": self.models, "task": self.task, "parts": {}}

        if self.task in ("easy", "all"):
            easy = EasyBenchmarkRunner(
                config=self.config,
                models=self.models,
                usage_logger=self.usage_logger,
                resume=self.resume,
                overwrite=self.overwrite,
                dry_run=self.dry_run,
                start=self.start,
                end=self.end,
            )
            results["parts"]["easy"] = easy.run()

        if self.task in ("medium", "all"):
            medium = MediumBenchmarkRunner(
                config=self.config,
                models=self.models,
                usage_logger=self.usage_logger,
                resume=self.resume,
                overwrite=self.overwrite,
                dry_run=self.dry_run,
                start=self.start,
                end=self.end,
            )
            results["parts"]["medium"] = medium.run()

        if self.task in ("hard", "all"):
            results["parts"]["hard"] = self._run_hard()

        self._write_final_summary(results)
        return results

    def _run_hard(self) -> dict[str, Any]:
        hard_results: dict[str, Any] = {}
        stages = self.hard_stage
        run_all = stages == "all"

        if run_all or stages == "stage1":
            hard_results["stage1"] = HardStage1Runner(
                config=self.config,
                models=self.models,
                usage_logger=self.usage_logger,
                resume=self.resume,
                overwrite=self.overwrite,
                dry_run=self.dry_run,
                start=self.start,
                end=self.end,
            ).run()

        if run_all or stages == "stage2-completeness":
            hard_results["completeness"] = HardCompletenessRunner(
                config=self.config,
                models=self.models,
                usage_logger=self.usage_logger,
                judge_model=self.judge_model,
                resume=self.resume,
                overwrite=self.overwrite,
                dry_run=self.dry_run,
            ).run()

        if run_all or stages == "stage2-explainability":
            hard_results["explainability"] = HardExplainabilityRunner(
                config=self.config,
                models=self.models,
                usage_logger=self.usage_logger,
                judge_model=self.judge_model,
                resume=self.resume,
                overwrite=self.overwrite,
                dry_run=self.dry_run,
            ).run()

        if run_all or stages == "stage2-profitability":
            hard_results["profitability"] = HardProfitabilityRunner(
                config=self.config,
                models=self.models,
                usage_logger=self.usage_logger,
                judge_model=self.judge_model,
                mode=self.backtest_mode,
                skip_backtest=self.skip_backtest,
                ground_truth=self.ground_truth,
                ground_truth_column=self.ground_truth_column,
                resume=self.resume,
                overwrite=self.overwrite,
                dry_run=self.dry_run,
            ).run()

        return hard_results

    def _load_previous_results(self) -> dict[str, Any] | None:
        path = self.experiment.root / ExperimentSession.SUMMARY_JSON
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("无法读取既有 run_summary.json，跳过合并: %s", exc)
            return None
        prev = data.get("results")
        return prev if isinstance(prev, dict) else None

    def _summary_meta(self, results: dict[str, Any]) -> dict[str, Any]:
        meta = self.experiment.meta.to_dict()
        if results.get("task"):
            meta["task"] = results["task"]
        if results.get("models"):
            meta["models"] = list(results["models"])
        return meta

    def _write_final_summary(self, results: dict[str, Any]) -> None:
        previous = self._load_previous_results()
        if previous:
            results = _merge_run_results(previous, results)
            logger.info(
                "已合并既有实验汇总 parts=%s",
                sorted((results.get("parts") or {}).keys()),
            )

        usage_report = build_experiment_usage_report(self.experiment.logs_dir)
        results["usage"] = usage_report
        usage_rows = usage_rows_for_excel(usage_report)
        summary_models = list(results.get("models") or self.models)
        summary_meta = self._summary_meta(results)

        json_path = self.experiment.write_run_summary(results)
        write_api_usage_totals(
            self.experiment.path(ExperimentSession.API_USAGE_TOTALS_JSON),
            usage_report,
        )
        self.experiment.meta.task = summary_meta.get("task", self.experiment.meta.task)
        self.experiment.meta.models = list(
            summary_meta.get("models") or self.experiment.meta.models
        )
        self.experiment._write_manifest()

        md_path = write_summary_md(
            self.experiment.path(ExperimentSession.SUMMARY_MD),
            meta=summary_meta,
            run_results=results,
            usage_report=usage_report,
        )
        xlsx_path = write_experiment_summary(
            self.experiment.path(ExperimentSession.SUMMARY_XLSX),
            models=summary_models,
            run_results=results,
            usage_report=usage_report,
            usage_rows=usage_rows,
        )

        logger.info("总汇总已写入: %s", json_path)
        print("\n==============================")
        print("FactorLLM-Benchmark 完成")
        print(f"实验目录: {self.experiment.root}")
        print(f"任务: {summary_meta.get('task', self.task)}")
        print(f"模型: {', '.join(summary_models)}")
        print(f"汇总 (Excel): {xlsx_path}")
        print(f"汇总 (MD):    {md_path}")
        print(f"汇总 (JSON):  {json_path}")
        billing_path = self.experiment.path(ExperimentSession.API_USAGE_TOTALS_JSON)
        print(f"用量/费用:    {billing_path}")
        t = usage_report.get("totals") or {}
        if t.get("total_tokens"):
            print(f"用量合计:     {t.get('total_tokens', 0):,} tokens")
        if t.get("cost_cny_est") is not None:
            print(f"估算费用:     ≈ {t.get('cost_cny_est')} CNY（见 api_usage_totals.json）")
        print("==============================")
        self.usage_logger.write_summary(
            meta={
                "task": summary_meta.get("task", self.task),
                "models": ",".join(summary_models),
                "run_id": self.experiment.meta.run_id,
            }
        )
        self.usage_logger.print_summary()
