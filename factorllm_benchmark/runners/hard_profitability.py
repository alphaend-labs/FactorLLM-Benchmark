"""Hard stage2-C: ``<factor>`` extraction + profitability backtest."""

from __future__ import annotations

import logging
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd

from ..backtest.adapter import BacktestAdapter
from ..data.hard import (
    answer_col,
    ensure_hard_question_index,
    is_error_answer,
    load_hard_benchmark,
)
from ..parsing.factor_tags import extract_factor_expression
from ..parsing.json_extract import strip_think_blocks
from ..utils.detail_io import filter_columns, load_records_json, save_csv, save_records_json
from ..utils.io import is_filled
from ..utils.usage import UsageLogger

logger = logging.getLogger(__name__)

NO_EXPRESSION = "NO_EXPRESSION_FOUND"

# Per-answer outcome written to extraction_status_of_<model>. Besides these,
# an expression alpha-kernel cannot compute gets the kernel's reason code
# (unknown_operator, invalid_operator_arity, parse_error, ...).
STATUS_OK = "ok"  # the kernel can compute the expression
STATUS_EXTRACTED = "extracted"  # tag found; not checked (alpha-kernel not installed)
STATUS_MISSING_TAG = "missing_tag"
STATUS_ANSWER_ERROR = "answer_error"  # stage1 call failed; resume stage1 first
BACKTESTABLE = (STATUS_OK, STATUS_EXTRACTED)


def _kernel_checker():
    """``check_expression`` from the backtest extra, or None without it."""
    try:
        from ..backtest.kernel_factors import check_expression
    except ImportError:
        return None
    return check_expression


def _init_backtest_worker() -> None:
    """Undo the spawn start method a spawned worker inherits.

    A spawned child re-sets its parent's start method, so Qlib's own process
    pools inside the worker would spawn too and re-import everything for each
    data load. Back on the platform default they behave as in a sequential run.
    """
    multiprocessing.set_start_method(None, force=True)


def _backtest_model(
    backtest_config: str | None,
    output_dir: str,
    mode: str,
    expressions: list[dict[str, Any]],
    model: str,
) -> tuple[dict | None, list | None, list | None]:
    """All backtests of one model: (full library, incremental, single factor).

    Top level so a worker process can run it; each model's backtests are
    independent of the others'.
    """
    if not logging.getLogger().handlers:  # a fresh worker process
        logging.basicConfig(
            level=logging.INFO, format=f"%(asctime)s | %(levelname)-7s | [{model}] %(message)s"
        )
    adapter = BacktestAdapter(backtest_config_path=backtest_config, output_dir=output_dir)
    full = inc = single = None
    if mode in ("all", "full_library"):
        metrics = adapter.run_full_library(expressions, model)
        full = {"metrics": metrics, "num_factors": len(expressions)}
    if mode in ("all", "incremental"):
        inc = adapter.run_incremental(expressions, model)
    if mode in ("all", "single_factor"):
        single = adapter.run_single_factor(expressions, model)
    return full, inc, single


class HardProfitabilityRunner:
    def __init__(
        self,
        config: dict[str, Any],
        models: list[str],
        usage_logger: UsageLogger,
        judge_model: str | None = None,
        mode: str = "all",
        skip_backtest: bool = False,
        ground_truth: bool = False,
        ground_truth_column: str = "expression_j_qlib",
        resume: bool = True,
        overwrite: bool = False,
        dry_run: bool = False,
    ):
        self.config = config
        self.models = models
        self.usage_logger = usage_logger
        self.judge_model = judge_model or config.get("judge_model", "deepseek-v4-pro")
        self.mode = mode
        self.skip_backtest = skip_backtest
        self.ground_truth = ground_truth
        self.ground_truth_column = ground_truth_column
        self.resume = resume and not overwrite
        self.overwrite = overwrite
        self.dry_run = dry_run
        paths = config["paths"]
        exp_root = Path(paths["output_dir"])
        self.input_path = exp_root / "hard" / "stage1" / "answers.json"
        self.hard_data = Path(paths["hard_data"])
        self.output_dir = exp_root / "hard" / "stage2_profitability"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.extracted_path = self.output_dir / "extracted.json"
        self.backtest_json_path = self.output_dir / "backtest_metrics.json"
        self.backtest_csv_dir = self.output_dir / "backtest_csv"
        self.backtest_csv_dir.mkdir(parents=True, exist_ok=True)
        self.backtest_config = paths.get("backtest_config")
        self.backtest_workers = max(1, int(config.get("backtest_workers", 1) or 1))
        self._backtest_summary: dict[str, dict] = {}
        self._backtest_rows: dict[str, list] = {
            "full_library": [],
            "incremental": [],
            "single_factor": [],
        }

    @staticmethod
    def _extract_from_answer(answer: str) -> dict[str, str]:
        cleaned = strip_think_blocks(answer or "")
        expr = extract_factor_expression(cleaned)
        if expr:
            return {
                "expression": expr,
                "factor_name": "",
                "confidence": "high",
                "extraction_note": "parsed <factor> tag",
            }
        return {
            "expression": NO_EXPRESSION,
            "factor_name": "",
            "confidence": "low",
            "extraction_note": "missing <factor> tag",
        }

    def run(self) -> dict[str, Any]:
        logger.info("=" * 60)
        logger.info(
            "Hard stage 2-C: profitability (mode=%s, skip_backtest=%s)",
            self.mode,
            self.skip_backtest,
        )
        logger.info("=" * 60)

        if self.ground_truth:
            # The Hard loader adds sample_id (from segment_id) and the question index.
            df = load_hard_benchmark(self.hard_data)
            logger.info("Ground truth 模式，列=%s，共 %d 行", self.ground_truth_column, len(df))
            if self.ground_truth_column not in df.columns:
                raise ValueError(f"缺少列 {self.ground_truth_column}")
            extracted = df.copy()
            model_name = self.ground_truth_column
            extracted[f"extracted_expression_of_{model_name}"] = extracted[self.ground_truth_column]
            extracted[f"extracted_factor_name_of_{model_name}"] = [
                f"gt_factor_{i}" for i in range(len(extracted))
            ]
            extracted = ensure_hard_question_index(extracted)
            save_records_json(extracted, self.extracted_path)
            if not self.skip_backtest and not self.dry_run:
                self._run_backtests(extracted, [model_name])
            return {"task": "hard_profitability", "mode": "ground_truth", "n": len(extracted)}

        if not self.input_path.exists():
            if self.dry_run:
                logger.warning("dry-run: stage1 结果不存在，改用 hard benchmark 骨架")
                input_df = load_hard_benchmark(self.config["paths"]["hard_data"])
                for model in self.models:
                    acol = answer_col(model)
                    if acol not in input_df.columns:
                        input_df[acol] = "[dry-run placeholder]"
            else:
                raise FileNotFoundError(f"请先运行 Hard stage1: {self.input_path}")
        else:
            input_df = load_records_json(self.input_path)
            if input_df is None:
                raise FileNotFoundError(f"请先运行 Hard stage1: {self.input_path}")
        if self.extracted_path.exists() and self.resume:
            loaded = load_records_json(self.extracted_path)
            extracted = loaded if loaded is not None else input_df.copy()
            if len(input_df) > len(extracted):
                extracted = input_df.copy()
        else:
            extracted = input_df.copy()

        extracted = ensure_hard_question_index(extracted)
        stats: dict[str, dict[str, Any]] = {}
        total = len(input_df)
        check = None if self.dry_run else _kernel_checker()
        if check is None and not self.dry_run:
            logger.warning("未安装 alpha-kernel（[backtest] extra），不检查表达式能否计算")

        for model in self.models:
            acol = answer_col(model)
            if acol not in input_df.columns:
                logger.warning("缺少答案列 %s", acol)
                continue
            cols = self._extraction_cols(model)
            for col in cols.values():
                if col not in extracted.columns:
                    extracted[col] = None
            # Extraction is cheap and deterministic, so it is redone from the
            # current stage1 answers every run: a resumed stage1 may have
            # replaced a failed call with a real reply.
            extracted[acol] = input_df[acol]
            for idx in range(total):
                answer = input_df.at[idx, acol]
                if not is_filled(answer):
                    for col in cols.values():
                        extracted.at[idx, col] = None
                    continue
                if self.dry_run:
                    continue
                if is_error_answer(answer):
                    result = {
                        "expression": "",
                        "factor_name": "",
                        "confidence": "",
                        "extraction_note": "stage1 call failed",
                    }
                    status, detail = STATUS_ANSWER_ERROR, str(answer)
                else:
                    result = self._extract_from_answer(str(answer))
                    if result["expression"] == NO_EXPRESSION:
                        status, detail = STATUS_MISSING_TAG, ""
                    elif check is None:
                        status, detail = STATUS_EXTRACTED, ""
                    else:
                        reason = check(result["expression"])
                        status = reason.split(":", 1)[0] if reason else STATUS_OK
                        detail = reason or ""
                extracted.at[idx, cols["expression"]] = result["expression"]
                extracted.at[idx, cols["name"]] = result["factor_name"]
                extracted.at[idx, cols["note"]] = result["extraction_note"]
                extracted.at[idx, cols["confidence"]] = result["confidence"]
                extracted.at[idx, cols["status"]] = status
                extracted.at[idx, cols["detail"]] = detail

            stats[model] = self._status_summary(extracted, model)
            if not self.dry_run:
                self._save_extracted(extracted)

        if not self.skip_backtest and not self.dry_run:
            self._run_backtests(extracted, self.models)
        elif self.skip_backtest:
            logger.info("已跳过回测 (--skip-backtest)")

        print("\n=== Hard Profitability 汇总 ===")
        for model, s in stats.items():
            failed = ", ".join(
                f"{k} {v}" for k, v in s["by_status"].items() if k not in BACKTESTABLE
            )
            print(
                f"  {model}: 可回测 {s['valid_factors']}/{s['answered']}"
                + (f"（{failed}）" if failed else "")
            )
        print(f"提取结果: {self.extracted_path}")
        if not self.skip_backtest:
            print(f"回测结果: {self.backtest_json_path}")
        return {
            "task": "hard_profitability",
            "models": stats,
            "backtest_summary": self._backtest_summary,
            "backtest_rows": self._backtest_rows,
        }

    @staticmethod
    def _extraction_cols(model: str) -> dict[str, str]:
        return {
            "expression": f"extracted_expression_of_{model}",
            "name": f"extracted_factor_name_of_{model}",
            "note": f"extraction_note_of_{model}",
            "confidence": f"extraction_confidence_of_{model}",
            "status": f"extraction_status_of_{model}",
            "detail": f"extraction_error_of_{model}",
        }

    def _status_summary(self, extracted: pd.DataFrame, model: str) -> dict[str, Any]:
        """Counts over every answered question: why an answer has no backtestable factor."""
        status = extracted[self._extraction_cols(model)["status"]]
        by_status = {
            str(k): int(v) for k, v in status[status.map(is_filled)].value_counts().items()
        }
        return {
            "answered": int(status.map(is_filled).sum()),
            "valid_factors": sum(by_status.get(k, 0) for k in BACKTESTABLE),
            "by_status": dict(sorted(by_status.items())),
        }

    def _save_extracted(self, extracted_df: pd.DataFrame) -> None:
        base = [
            "hard_question_index",
            "sample_id",
            "expression_i_qlib",
            "expression_j_qlib",
        ]

        def per_model(m: str) -> list[str]:
            return [answer_col(m), *self._extraction_cols(m).values()]

        out = filter_columns(extracted_df, self.models, base, per_model)
        save_records_json(out, self.extracted_path)

    def _backtest_expressions(self, extracted_df: pd.DataFrame, model: str) -> list[dict]:
        """The factors of ``model`` to backtest: answered, extracted and computable."""
        expr_col = f"extracted_expression_of_{model}"
        name_col = f"extracted_factor_name_of_{model}"
        expressions = []
        used_names: set[str] = set()
        acol = answer_col(model)
        for idx in range(len(extracted_df)):
            # Skip questions the model did not answer. Ground-truth runs have
            # no answer column: every reference expression is backtested.
            if acol in extracted_df.columns and not is_filled(extracted_df.at[idx, acol]):
                continue

            original_expr = (
                extracted_df.at[idx, expr_col] if expr_col in extracted_df.columns else ""
            )
            original_expr_str = str(original_expr).strip() if is_filled(original_expr) else ""
            status_col = self._extraction_cols(model)["status"]
            status = (
                extracted_df.at[idx, status_col] if status_col in extracted_df.columns else None
            )
            question_index = int(extracted_df.at[idx, "hard_question_index"])
            if (
                not original_expr_str
                or original_expr_str == NO_EXPRESSION
                or (is_filled(status) and status not in BACKTESTABLE)
            ):
                logger.warning(
                    "[%s] Hard 题 %d 跳过回测：%s",
                    model,
                    question_index,
                    status if is_filled(status) else "无表达式",
                )
                continue

            factor_name = (
                str(extracted_df.at[idx, name_col]).strip()
                if name_col in extracted_df.columns and is_filled(extracted_df.at[idx, name_col])
                else f"factor_{question_index}"
            )
            unique_name = factor_name or f"factor_{question_index}"
            if unique_name in used_names:
                unique_name = f"{unique_name}__q{question_index}"
            used_names.add(unique_name)
            expressions.append(
                {
                    "name": unique_name,
                    "expression": original_expr_str,
                    "model_expression": original_expr_str,
                    "fallback_expression": "",
                    "expression_source": "model_factor_tag",
                    "fallback_reason": "",
                    "hard_question_index": question_index,
                    "sample_id": str(extracted_df.at[idx, "sample_id"]),
                }
            )

        logger.info("[%s] 有效表达式 %d/%d", model, len(expressions), len(extracted_df))
        return expressions

    def _run_backtests(self, extracted_df: pd.DataFrame, models: list[str]) -> None:
        full_library_results: dict = {}
        incremental_results: dict = {}
        single_factor_results: dict = {}
        output_dir = str(self.output_dir / "backtest_artifacts")
        jobs = {}
        for model in models:
            expressions = self._backtest_expressions(extracted_df, model)
            if expressions:
                jobs[model] = expressions

        def record(model: str, result: tuple) -> None:
            full, inc, single = result
            if full is not None:
                full_library_results[model] = full
            if inc is not None:
                incremental_results[model] = inc
            if single is not None:
                single_factor_results[model] = single
            # Rows are written in ``models`` order whatever order models finish in.
            self._save_backtest_results(
                full_library_results, incremental_results, single_factor_results, models
            )

        workers = min(self.backtest_workers, len(jobs))
        if workers <= 1:
            for model, expressions in jobs.items():
                record(
                    model,
                    _backtest_model(
                        self.backtest_config, output_dir, self.mode, expressions, model
                    ),
                )
            return

        logger.info("并行回测: %d 个模型，%d 个进程", len(jobs), workers)
        # spawn: Qlib and LightGBM threads do not survive fork safely.
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=ctx, initializer=_init_backtest_worker
        ) as pool:
            futures = {
                pool.submit(
                    _backtest_model, self.backtest_config, output_dir, self.mode, expressions, model
                ): model
                for model, expressions in jobs.items()
            }
            for future in as_completed(futures):
                model = futures[future]
                record(model, future.result())
                logger.info("[%s] 回测完成", model)

    def _save_backtest_results(self, full_library, incremental, single_factor, models) -> None:
        import json

        full_rows = []
        for model in models:
            if model in full_library:
                row = {
                    "model": model,
                    "hard_question_index": "all",
                    "sample_id": "all_valid_factors",
                    "num_factors": full_library[model].get("num_factors", 0),
                }
                metrics = full_library[model].get("metrics", {})
                row.update(metrics)
                full_rows.append(row)
                self._backtest_summary[model] = metrics
        inc_rows = []
        for model in models:
            for item in incremental.get(model, []):
                row = {
                    "model": model,
                    "hard_question_index": item.get("hard_question_index"),
                    "sample_id": item.get("sample_id", ""),
                    "factor_name": item.get("factor_name", ""),
                    "expression": item.get("expression", ""),
                    "model_expression": item.get("model_expression", ""),
                    "expression_source": item.get("expression_source", ""),
                    "fallback_reason": item.get("fallback_reason", ""),
                }
                row.update(item.get("metrics", {}))
                inc_rows.append(row)
        sf_rows = []
        for model in models:
            for item in single_factor.get(model, []):
                row = {
                    "model": model,
                    "hard_question_index": item.get("hard_question_index"),
                    "sample_id": item.get("sample_id", ""),
                    "factor_name": item.get("factor_name", ""),
                    "expression": item.get("expression", ""),
                    "model_expression": item.get("model_expression", ""),
                    "expression_source": item.get("expression_source", ""),
                    "fallback_reason": item.get("fallback_reason", ""),
                }
                row.update(item.get("metrics", {}))
                sf_rows.append(row)

        self._backtest_rows["full_library"] = full_rows
        self._backtest_rows["incremental"] = inc_rows
        self._backtest_rows["single_factor"] = sf_rows

        payload = {
            "full_library": full_rows,
            "incremental": inc_rows,
            "single_factor": sf_rows,
        }
        self.backtest_json_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        if full_rows:
            save_csv(pd.DataFrame(full_rows), self.backtest_csv_dir / "full_library.csv")
        if inc_rows:
            save_csv(pd.DataFrame(inc_rows), self.backtest_csv_dir / "incremental.csv")
        if sf_rows:
            save_csv(pd.DataFrame(sf_rows), self.backtest_csv_dir / "single_factor.csv")
        logger.info("回测结果已保存: %s", self.backtest_json_path)
