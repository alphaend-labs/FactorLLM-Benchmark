"""Hard stage2-B: explainability judging."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import pandas as pd

from ..data.hard import COL_KEY_POINTS, answer_col, ensure_hard_question_index, has_answer
from ..llm.api_client import APIModelClient
from ..llm.factory import create_client
from ..prompts.hard_explainability import (
    EXPLAINABILITY_JUDGE_SYSTEM_PROMPT,
    build_explainability_user_prompt,
)
from ..utils.config import get_generation_cfg, get_runtime_generation
from ..scoring.hard_metrics import judge_score_summary, unscored_note
from ..utils.detail_io import filter_columns, load_records_json, save_records_json
from ..utils.io import is_filled
from ..utils.usage import UsageLogger, UsageRecord
from .concurrency import effective_concurrency, map_calls

logger = logging.getLogger(__name__)


def _normalise_explainability_result(result: Any) -> tuple[int, str]:
    """Read the compact judge contract and clamp its score to 0–100."""
    if not isinstance(result, dict):
        return 0, ""

    raw_score = result.get("explainability_score", 0)
    try:
        score = int(float(raw_score))
    except (TypeError, ValueError):
        score = 0
    score = max(0, min(100, score))

    analysis = result.get("explainability_short_analysis", "")
    if analysis is None:
        analysis = ""
    elif not isinstance(analysis, str):
        analysis = str(analysis)
    return score, analysis.strip()


class HardExplainabilityRunner:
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
        self.output_dir = exp_root / "hard" / "stage2_explainability"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.output_path = self.output_dir / "scores.json"

    def run(self) -> dict[str, Any]:
        logger.info("=" * 60)
        logger.info("Hard 阶段二-B：可解释性评估")
        logger.info("Judge: %s", self.judge_model)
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
        if COL_KEY_POINTS not in input_df.columns:
            raise ValueError(f"Hard 数据缺少列: {COL_KEY_POINTS}")

        if self.output_path.exists() and self.resume:
            loaded = load_records_json(self.output_path)
            df = loaded if loaded is not None else input_df.copy()
            if len(input_df) > len(df):
                df = input_df.copy()
        else:
            df = input_df.copy()

        df = ensure_hard_question_index(df)
        for model in self.models:
            for col in (
                f"{model}_explainability_score",
                f"{model}_explainability_short_analysis",
            ):
                if col not in df.columns:
                    df[col] = None

        judge = (
            None
            if self.dry_run
            else create_client(self.config, self.judge_model, cache_subdir="hard_explainability")
        )
        stats = {m: {"new": 0, "skipped": 0, "errors": 0} for m in self.models}
        total = len(df)

        for model in self.models:
            acol = answer_col(model)
            if acol not in input_df.columns:
                logger.warning("缺少答案列 %s，跳过", acol)
                continue
            # Judge the current stage1 answers: a resumed stage1 may have
            # replaced a failed call with a real reply.
            df[acol] = input_df[acol]

            score_col = f"{model}_explainability_score"
            analysis_col = f"{model}_explainability_short_analysis"
            pending = []
            for idx in range(total):
                answer = input_df.at[idx, acol]
                key_points = input_df.at[idx, COL_KEY_POINTS]
                if not has_answer(answer):
                    # A failed stage1 call is not an answer: never send it to the
                    # judge, and drop a score left from an earlier answer.
                    df.at[idx, score_col] = None
                    df.at[idx, analysis_col] = None
                    continue
                if not is_filled(key_points):
                    continue
                existing = df.at[idx, score_col]
                if (
                    self.resume
                    and not self.overwrite
                    and is_filled(existing)
                    and str(existing) != "-1"
                ):
                    stats[model]["skipped"] += 1
                    continue
                if self.dry_run:
                    logger.info("[%s explainability] %d/%d [dry-run]", model, idx + 1, total)
                    continue
                pending.append(idx)

            def judge_one(idx: int, acol=acol):
                messages = [
                    {"role": "system", "content": EXPLAINABILITY_JUDGE_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": build_explainability_user_prompt(
                            int(df.at[idx, "hard_question_index"]),
                            str(input_df.at[idx, acol]),
                            str(input_df.at[idx, COL_KEY_POINTS]),
                        ),
                    },
                ]
                if isinstance(judge, APIModelClient):
                    result, chat = judge.chat_json(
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

                    result = extract_json(chat.content)
                score, analysis = _normalise_explainability_result(result)
                return score, analysis, chat

            workers = effective_concurrency(judge, self.concurrency) if pending else 1
            processed = 0
            for idx, result, exc in map_calls(pending, judge_one, workers):
                sample_id = (
                    str(df.at[idx, "sample_id"]) if "sample_id" in df.columns else f"hard_{idx + 1}"
                )
                logger.info("[%s explainability] %d/%d %s", model, idx + 1, total, sample_id)
                if exc is None:
                    score, analysis, chat = result
                    df.at[idx, score_col] = score
                    df.at[idx, analysis_col] = analysis
                    stats[model]["new"] += 1
                    processed += 1
                    self.usage_logger.log(
                        UsageRecord(
                            timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
                            user=self.usage_logger.user,
                            stage="hard_explainability",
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
                            extra={"evaluated_model": model, "total_score": score},
                        )
                    )
                    logger.info("  score=%d/100", score)
                else:
                    stats[model]["errors"] += 1
                    df.at[idx, score_col] = -1
                    df.at[idx, analysis_col] = f"[ERROR] {exc}"
                    logger.error("  ERROR: %s", exc)

                if processed > 0 and processed % self.save_interval == 0:
                    self._save(df)

            if not self.dry_run:
                self._save(df)

        summary = {"task": "hard_explainability", "models": {}}
        print("\n=== Hard Explainability 汇总 ===")
        for model, s in stats.items():
            # Averages cover every judged row in the result file, not just this run.
            totals = judge_score_summary(df, f"{model}_explainability_score", answer_col(model))
            summary["models"][model] = {**s, **totals}
            print(
                f"  {model}: 新增 {s['new']}, 跳过 {s['skipped']}, 错误 {s['errors']}, "
                f"均分 {totals['avg_score']:.2f}/100（{totals['scored']} 题）"
                + unscored_note(totals)
            )
        print(f"结果: {self.output_path}")
        return summary

    def _save(self, df: pd.DataFrame) -> None:
        base = ["hard_question_index", "sample_id", COL_KEY_POINTS]

        def per_model(m: str) -> list[str]:
            return [
                f"{m}_explainability_score",
                f"{m}_explainability_short_analysis",
                answer_col(m),
            ]

        out = filter_columns(df, self.models, base, per_model)
        save_records_json(out, self.output_path)
