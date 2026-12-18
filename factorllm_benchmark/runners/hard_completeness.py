"""Hard stage2-A: completeness judging."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import pandas as pd

from ..data.hard import COL_QUERY, answer_col, ensure_hard_question_index, has_answer
from ..llm.api_client import APIModelClient
from ..llm.factory import create_client
from ..prompts.hard_completeness import (
    COMPLETENESS_JUDGE_SYSTEM_PROMPT,
    build_completeness_user_prompt,
)
from ..utils.config import get_generation_cfg, get_runtime_generation
from ..utils.detail_io import filter_columns, load_records_json, save_records_json
from ..scoring.hard_metrics import (
    COMPLETENESS_MAX_SCORE,
    completeness_to_pct,
    judge_score_summary,
    unscored_note,
)
from ..utils.io import is_filled
from ..utils.usage import UsageLogger, UsageRecord
from .concurrency import effective_concurrency, map_calls

logger = logging.getLogger(__name__)


def _normalise_completeness_result(result: Any) -> tuple[int, str]:
    """Read the compact judge JSON contract and clamp its score to 0–100."""
    if not isinstance(result, dict):
        return 0, ""

    raw_score = result.get("completeness_score", 0)
    try:
        score = round(float(raw_score))
    except (TypeError, ValueError):
        score = 0
    score = max(0, min(100, int(score)))

    analysis = result.get("completeness_short_analysis", "")
    if analysis is None:
        analysis = ""
    elif not isinstance(analysis, str):
        analysis = str(analysis)
    return score, analysis.strip()


class HardCompletenessRunner:
    def __init__(
        self,
        config: dict[str, Any],
        models: list[str],
        usage_logger: UsageLogger,
        judge_model: str | None = None,
        resume: bool = True,
        overwrite: bool = False,
        dry_run: bool = False,
    ):
        self.config = config
        self.models = models
        self.usage_logger = usage_logger
        self.judge_model = judge_model or config.get("judge_model", "deepseek-v4-pro")
        self.resume = resume and not overwrite
        self.overwrite = overwrite
        self.dry_run = dry_run
        gen = get_generation_cfg(config)
        runtime = get_runtime_generation(config, self.judge_model)
        self.save_interval = int(gen["save_interval"])
        self.concurrency = int(gen["concurrency"])
        self.temperature = float(runtime["temperature"])
        self.max_tokens = int(runtime["max_tokens"])
        self.enable_thinking = bool(runtime["enable_thinking"])
        self.repetition_penalty = runtime.get("repetition_penalty_local")
        self.frequency_penalty = runtime.get("frequency_penalty")
        paths = config["paths"]
        exp_root = Path(paths["output_dir"])
        self.input_path = exp_root / "hard" / "stage1" / "answers.json"
        self.output_dir = exp_root / "hard" / "stage2_completeness"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.output_path = self.output_dir / "scores.json"

    def _score_cols(self, model: str) -> list[str]:
        return [
            f"{model}_completeness_score",
            f"{model}_completeness_short_analysis",
        ]

    def _row_done(self, df: pd.DataFrame, idx: int, model: str) -> bool:
        col = f"{model}_completeness_score"
        if col not in df.columns:
            return False
        val = df.at[idx, col]
        return is_filled(val) and str(val) != "-1"

    def run(self) -> dict[str, Any]:
        logger.info("=" * 60)
        logger.info("Hard 阶段二-A：完整性评估")
        logger.info("Judge: %s", self.judge_model)
        logger.info("输入: %s", self.input_path)
        logger.info("=" * 60)

        if not self.input_path.exists():
            if self.dry_run:
                from ..data.hard import load_hard_benchmark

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
        if self.output_path.exists() and self.resume:
            loaded = load_records_json(self.output_path)
            df = loaded if loaded is not None else input_df.copy()
            if len(input_df) > len(df):
                logger.info("Hard 数据扩展，重建输出表结构")
                df = input_df.copy()
        else:
            df = input_df.copy()

        df = ensure_hard_question_index(df)
        for model in self.models:
            for col in self._score_cols(model):
                if col not in df.columns:
                    df[col] = None

        judge = (
            None
            if self.dry_run
            else create_client(self.config, self.judge_model, cache_subdir="hard_completeness")
        )
        stats = {m: {"new": 0, "skipped": 0, "errors": 0} for m in self.models}
        total = len(df)

        for model in self.models:
            acol = answer_col(model)
            if acol not in input_df.columns:
                logger.warning("缺少答案列 %s，跳过模型 %s", acol, model)
                continue
            # Judge the current stage1 answers: a resumed stage1 may have
            # replaced a failed call with a real reply.
            df[acol] = input_df[acol]

            pending = []
            for idx in range(total):
                answer = input_df.at[idx, acol]
                if not has_answer(answer):
                    # No reply to judge; drop a score left from an earlier answer.
                    for col in self._score_cols(model):
                        df.at[idx, col] = None
                    continue
                if self.resume and not self.overwrite and self._row_done(df, idx, model):
                    stats[model]["skipped"] += 1
                    continue
                if self.dry_run:
                    logger.info("[%s completeness] %d/%d [dry-run]", model, idx + 1, total)
                    continue
                pending.append(idx)

            def judge_one(idx: int, model=model, acol=acol):
                assert judge is not None
                query = (
                    input_df.at[idx, COL_QUERY]
                    if COL_QUERY in input_df.columns
                    else df.at[idx, COL_QUERY]
                )
                user_prompt = build_completeness_user_prompt(
                    int(df.at[idx, "hard_question_index"]),
                    str(query),
                    str(input_df.at[idx, acol]),
                )
                messages = [
                    {"role": "system", "content": COMPLETENESS_JUDGE_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ]
                if isinstance(judge, APIModelClient):
                    scores, chat = judge.chat_json(
                        messages,
                        temperature=self.temperature,
                        max_tokens=self.max_tokens,
                        frequency_penalty=self.frequency_penalty,
                        enable_thinking=self.enable_thinking,
                    )
                else:
                    chat = judge.chat(
                        messages,
                        temperature=self.temperature,
                        max_tokens=self.max_tokens,
                        repetition_penalty=self.repetition_penalty,
                        frequency_penalty=self.frequency_penalty,
                        enable_thinking=self.enable_thinking,
                    )
                    from ..parsing.json_extract import extract_json

                    scores = extract_json(chat.content)
                score, analysis = _normalise_completeness_result(scores)
                return score, analysis, chat

            workers = effective_concurrency(judge, self.concurrency) if pending else 1
            processed = 0
            for idx, result, exc in map_calls(pending, judge_one, workers):
                sample_id = (
                    str(df.at[idx, "sample_id"]) if "sample_id" in df.columns else f"hard_{idx + 1}"
                )
                logger.info("[%s completeness] %d/%d %s", model, idx + 1, total, sample_id)
                if exc is None:
                    score, analysis, chat = result
                    df.at[idx, f"{model}_completeness_score"] = score
                    df.at[idx, f"{model}_completeness_short_analysis"] = analysis
                    stats[model]["new"] += 1
                    processed += 1
                    self.usage_logger.log(
                        UsageRecord(
                            timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
                            user=self.usage_logger.user,
                            stage="hard_completeness",
                            model_name=self.judge_model,
                            model_id=judge.model_id,
                            sample_id=sample_id,
                            question_index=idx + 1,
                            prompt_tokens=chat.prompt_tokens,
                            completion_tokens=chat.completion_tokens,
                            total_tokens=chat.total_tokens,
                            latency_ms=chat.latency_ms,
                            success=True,
                            backend=judge.backend,
                            extra={"evaluated_model": model, "completeness_score": score},
                        )
                    )
                    logger.info(
                        "  completeness=%d/%d",
                        score,
                        COMPLETENESS_MAX_SCORE,
                    )
                else:
                    stats[model]["errors"] += 1
                    df.at[idx, f"{model}_completeness_score"] = -1
                    df.at[idx, f"{model}_completeness_short_analysis"] = f"[ERROR] {exc}"
                    logger.error("  ERROR: %s", exc)

                if processed > 0 and processed % self.save_interval == 0:
                    self._save(df)

            if not self.dry_run:
                self._save(df)

        summary = {"task": "hard_completeness", "models": {}}
        print("\n=== Hard Completeness 汇总 ===")
        for model, s in stats.items():
            # Averages cover every judged row in the result file, not just this run.
            totals = judge_score_summary(df, f"{model}_completeness_score", answer_col(model))
            avg_pct = completeness_to_pct(totals["avg_score"], max_score=COMPLETENESS_MAX_SCORE)
            summary["models"][model] = {**s, **totals, "avg_pct": round(avg_pct, 2)}
            print(
                f"  {model}: 新增 {s['new']}, 跳过 {s['skipped']}, 错误 {s['errors']}, "
                f"完整性 {avg_pct:.2f}%（{totals['scored']} 题）" + unscored_note(totals)
            )
        print(f"结果: {self.output_path}")
        return summary

    def _save(self, df: pd.DataFrame) -> None:
        base = ["hard_question_index", COL_QUERY, "sample_id"]

        def per_model(m: str) -> list[str]:
            return self._score_cols(m) + [answer_col(m)]

        out = filter_columns(df, self.models, base, per_model)
        save_records_json(out, self.output_path)
