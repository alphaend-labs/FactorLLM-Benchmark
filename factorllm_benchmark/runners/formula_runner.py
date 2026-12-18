"""Shared Easy / Medium free-text formula evaluation runner."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from ..llm.factory import create_client
from ..scoring.easy_match import score_free_text
from ..utils.config import get_generation_cfg, get_model_cfg, get_runtime_generation
from ..utils.detail_io import filter_columns, load_records_json, save_records_json
from ..utils.io import is_filled
from ..utils.usage import UsageLogger, UsageRecord
from .concurrency import effective_concurrency, map_calls

logger = logging.getLogger(__name__)

COL_SAMPLE_ID = "sample_id"
COL_QUERY = "query"
COL_REFERENCE = "reference_expression"
NO_FORMULA_FOUND = "NO_MATCHING_FORMULA"


def output_col(model_name: str) -> str:
    return f"{model_name}_测试结果字段"


def score_col(model_name: str) -> str:
    return f"{model_name}_本题测试分数"


def token_col(model_name: str) -> str:
    return f"{model_name}_total_tokens"


def is_error_output(value: Any) -> bool:
    """A result cell that records a failed model call (``{"error": ...}``)."""
    if not is_filled(value):
        return False
    try:
        record = json.loads(str(value))
    except ValueError:
        return False
    return isinstance(record, dict) and "error" in record


def accuracy_summary(df: pd.DataFrame, model_name: str) -> dict[str, Any]:
    """Accuracy over every answered question in the result file.

    Failed model calls are counted in ``errors`` but not scored; resuming the
    run asks the model again.
    """
    ocol, scol = output_col(model_name), score_col(model_name)
    if ocol not in df.columns:
        return {"evaluated": 0, "errors": 0, "score_sum": 0, "accuracy": 0.0}
    filled = df[ocol].map(is_filled)
    errors = df[ocol].map(is_error_output)
    answered = filled & ~errors
    scores = pd.to_numeric(df.loc[answered, scol], errors="coerce").fillna(0)
    evaluated = int(answered.sum())
    score_sum = float(scores.sum())
    return {
        "evaluated": evaluated,
        "errors": int(errors.sum()),
        "score_sum": score_sum,
        "accuracy": score_sum / evaluated if evaluated else 0.0,
    }


class FormulaBenchmarkRunner:
    def __init__(
        self,
        *,
        config: dict[str, Any],
        models: list[str],
        usage_logger: UsageLogger,
        task: str,
        data_path: str | Path,
        load_fn: Callable[[str | Path], pd.DataFrame],
        prompt_fn: Callable[[str], str],
        system_prompt: str,
        resume: bool = True,
        overwrite: bool = False,
        dry_run: bool = False,
        start: int = 1,
        end: int = 0,
        delay: float = 0.0,
        cache_subdir: str | None = None,
    ):
        self.config = config
        self.models = models
        self.usage_logger = usage_logger
        self.task = task
        self.resume = resume and not overwrite
        self.overwrite = overwrite
        self.dry_run = dry_run
        self.start = start
        self.end = end
        self.delay = delay
        self.cache_subdir = cache_subdir or task
        self.load_fn = load_fn
        self.prompt_fn = prompt_fn
        self.system_prompt = system_prompt
        gen = get_generation_cfg(config)
        self.save_interval = int(gen["save_interval"])
        self.input_path = Path(data_path)
        exp_root = Path(config["paths"]["output_dir"])
        self.output_dir = exp_root / task
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.output_path = self.output_dir / "details.json"

    def _row_done(self, df: pd.DataFrame, idx: int, model_name: str) -> bool:
        """Failed calls are not done: a resumed run asks the model again."""
        col = output_col(model_name)
        if col not in df.columns or not is_filled(df.at[idx, col]):
            return False
        return not is_error_output(df.at[idx, col])

    def _ensure_result_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for model in self.models:
            for col in (output_col(model), score_col(model), token_col(model)):
                if col not in out.columns:
                    out[col] = None
        return out

    def run(self) -> dict[str, Any]:
        logger.info("=" * 60)
        logger.info("%s Benchmark 评测", self.task.capitalize())
        logger.info("数据: %s", self.input_path)
        logger.info("模型: %s", self.models)
        logger.info("输出: %s", self.output_path)
        logger.info("=" * 60)

        source = self.load_fn(self.input_path)
        if self.output_path.exists() and self.resume:
            loaded = load_records_json(self.output_path)
            df = loaded if loaded is not None else source
            if COL_SAMPLE_ID in df.columns and len(source) > len(df):
                logger.info("检测到 %s 数据扩展，合并新增行", self.task)
                existing_ids = set(df[COL_SAMPLE_ID].astype(str))
                extra = source[~source[COL_SAMPLE_ID].astype(str).isin(existing_ids)]
                df = pd.concat([df, extra], ignore_index=True)
        else:
            df = source

        df = self._ensure_result_columns(df)
        total = len(df)
        end = self.end if self.end > 0 else total
        start_idx = max(self.start - 1, 0)
        end_idx = min(end, total)
        selected = list(range(start_idx, end_idx))
        logger.info("共 %d 题，本次评测第 %d–%d 题", total, start_idx + 1, end_idx)

        clients = {}
        if not self.dry_run:
            for model in self.models:
                clients[model] = create_client(self.config, model, cache_subdir=self.cache_subdir)

        stats = {m: {"new": 0, "skipped": 0, "errors": 0} for m in self.models}
        concurrency = int(get_generation_cfg(self.config)["concurrency"])
        label = self.task.capitalize()

        for model in self.models:
            pending = []
            for pos, idx in enumerate(selected, start=1):
                if self.resume and not self.overwrite and self._row_done(df, idx, model):
                    stats[model]["skipped"] += 1
                    continue
                if self.dry_run:
                    prompt = self.prompt_fn(str(df.at[idx, COL_QUERY]))
                    logger.info(
                        "[%s %d/%d] %s: [dry-run] prompt_len=%d",
                        label,
                        start_idx + pos,
                        end_idx,
                        model,
                        len(prompt),
                    )
                    continue
                pending.append(idx)
            if stats[model]["skipped"]:
                logger.info("%s: 跳过 %d 题（已有结果）", model, stats[model]["skipped"])
            if not pending:
                continue

            client = clients[model]
            runtime = get_runtime_generation(self.config, model)
            model_cfg = get_model_cfg(self.config, model)
            model_thinking = bool(model_cfg.get("enable_thinking", True))
            use_thinking = bool(runtime["enable_thinking"]) and model_thinking
            use_max_tokens = int(runtime["max_tokens"])
            workers = effective_concurrency(client, concurrency)
            logger.info("%s: 待评测 %d 题，并发 %d", model, len(pending), workers)

            def call(
                idx: int,
                client=client,
                runtime=runtime,
                use_thinking=use_thinking,
                use_max_tokens=use_max_tokens,
            ):
                return client.chat_text(
                    self.prompt_fn(str(df.at[idx, COL_QUERY])),
                    system=self.system_prompt,
                    temperature=runtime["temperature"],
                    max_tokens=use_max_tokens,
                    repetition_penalty=runtime.get("repetition_penalty_local"),
                    frequency_penalty=runtime.get("frequency_penalty"),
                    presence_penalty=runtime.get("presence_penalty"),
                    enable_thinking=use_thinking,
                )

            processed_since_save = 0
            for idx, chat, exc in map_calls(pending, call, workers, delay=self.delay):
                sample_id = str(df.at[idx, COL_SAMPLE_ID])
                logger.info("\n[%s %d/%d] %s", label, idx + 1, end_idx, sample_id)
                if exc is None:
                    reference = str(df.at[idx, COL_REFERENCE])
                    matched = score_free_text(reference, chat.content)
                    score = matched.score
                    reason = matched.reason
                    if chat.finish_reason == "length" and score == 0:
                        reason = f"{reason} (output truncated; finish_reason=length)"
                    output_record = {
                        "formula": matched.matched_formula or NO_FORMULA_FOUND,
                        "candidates": matched.candidates[:12],
                        "match_reason": reason,
                        "raw_response": chat.content,
                    }
                    df.at[idx, output_col(model)] = json.dumps(output_record, ensure_ascii=False)
                    df.at[idx, score_col(model)] = score
                    df.at[idx, token_col(model)] = chat.total_tokens
                    stats[model]["new"] += 1
                    self.usage_logger.log(
                        UsageRecord(
                            timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
                            user=self.usage_logger.user,
                            stage=self.task,
                            model_name=model,
                            model_id=client.model_id,
                            sample_id=sample_id,
                            question_index=idx + 1,
                            prompt_tokens=chat.prompt_tokens,
                            completion_tokens=chat.completion_tokens,
                            total_tokens=chat.total_tokens,
                            latency_ms=chat.latency_ms,
                            success=True,
                            backend=client.backend,
                        )
                    )
                    logger.info(
                        "  %s: score=%s (%s), tokens=%s (in=%s, out=%s)",
                        model,
                        score,
                        reason,
                        chat.total_tokens,
                        chat.prompt_tokens,
                        chat.completion_tokens,
                    )
                else:
                    stats[model]["errors"] += 1
                    df.at[idx, output_col(model)] = json.dumps(
                        {"error": str(exc)}, ensure_ascii=False
                    )
                    df.at[idx, score_col(model)] = None
                    df.at[idx, token_col(model)] = 0
                    self.usage_logger.log(
                        UsageRecord(
                            timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
                            user=self.usage_logger.user,
                            stage=self.task,
                            model_name=model,
                            model_id=getattr(client, "model_id", model),
                            sample_id=sample_id,
                            question_index=idx + 1,
                            prompt_tokens=0,
                            completion_tokens=0,
                            total_tokens=0,
                            latency_ms=0,
                            success=False,
                            backend=getattr(client, "backend", "api"),
                            error=str(exc),
                        )
                    )
                    logger.error("  %s: ERROR -> %s", model, exc)

                processed_since_save += 1
                if processed_since_save >= self.save_interval:
                    self._save(df)
                    processed_since_save = 0

        if not self.dry_run:
            self._save(df)

        summary = {"task": self.task, "models": {}}
        print(f"\n=== {self.task.capitalize()} 汇总 ===")
        for model in self.models:
            s = stats[model]
            # Accuracy covers every answered question in the result file, not
            # just this run; failed calls are reported, not scored.
            totals = accuracy_summary(df, model)
            summary["models"][model] = {
                "new": s["new"],
                "skipped": s["skipped"],
                "run_errors": s["errors"],
                **totals,
            }
            note = f"，出错 {totals['errors']} 题未计分（续跑会重跑）" if totals["errors"] else ""
            print(
                f"  {model}: 本次新评测 {s['new']} 题, 跳过 {s['skipped']} 题, "
                f"准确率 {totals['accuracy']:.1f}%（{totals['evaluated']} 题）{note}"
            )
        print(f"结果: {self.output_path}")
        return summary

    def _save(self, df: pd.DataFrame) -> None:
        from ..data.schema import COL_FACTOR_ID, COL_FACTOR_LIBRARY, COL_ORIGINAL

        base = [
            COL_SAMPLE_ID,
            COL_QUERY,
            COL_REFERENCE,
            COL_ORIGINAL,
            COL_FACTOR_LIBRARY,
            COL_FACTOR_ID,
        ]
        if "_row_id" in df.columns:
            base.append("_row_id")
        extra_keep = [
            c
            for c in ("relation_type", "source_expressions", "transformation_instruction")
            if c in df.columns
        ]
        base.extend(extra_keep)

        def per_model(m: str) -> list[str]:
            return [output_col(m), score_col(m), token_col(m)]

        out = filter_columns(df, self.models, [c for c in base if c in df.columns], per_model)
        save_records_json(out, self.output_path)
