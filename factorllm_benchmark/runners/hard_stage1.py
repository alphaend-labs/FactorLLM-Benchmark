"""Hard stage1: answer collection."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

from ..data.hard import (
    COL_KEY_POINTS,
    ERROR_PREFIX,
    COL_QUERY,
    answer_col,
    ensure_hard_answer_columns,
    ensure_hard_question_index,
    hard_answer_done,
    load_hard_benchmark,
)
from ..llm.factory import create_client
from ..prompts.hard_stage1 import SYSTEM_PROMPT
from ..utils.config import get_generation_cfg, get_model_cfg, get_runtime_generation
from ..utils.detail_io import filter_columns, load_records_json, save_records_json
from ..utils.usage import UsageLogger, UsageRecord
from .concurrency import effective_concurrency, map_calls

logger = logging.getLogger(__name__)


class HardStage1Runner:
    def __init__(
        self,
        config: dict[str, Any],
        models: list[str],
        usage_logger: UsageLogger,
        resume: bool = True,
        overwrite: bool = False,
        dry_run: bool = False,
        start: int = 1,
        end: int = 0,
    ):
        self.config = config
        self.models = models
        self.usage_logger = usage_logger
        self.resume = resume and not overwrite
        self.overwrite = overwrite
        self.dry_run = dry_run
        self.start = start
        self.end = end
        gen = get_generation_cfg(config)
        self.save_interval = int(gen["save_interval"])
        self.concurrency = int(gen["concurrency"])
        self.presence_penalty = None
        paths = config["paths"]
        self.input_path = Path(paths["hard_data"])
        exp_root = Path(paths["output_dir"])
        self.output_dir = exp_root / "hard" / "stage1"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.output_path = self.output_dir / "answers.json"

    def run(self) -> dict[str, Any]:
        logger.info("=" * 60)
        logger.info("Hard 阶段一：Answer 收集")
        logger.info("Benchmark: %s", self.input_path)
        logger.info("模型: %s", self.models)
        logger.info("输出: %s", self.output_path)
        logger.info("=" * 60)

        source = load_hard_benchmark(self.input_path)
        if self.output_path.exists() and self.resume:
            loaded = load_records_json(self.output_path)
            df = loaded if loaded is not None else source
            if len(source) > len(df):
                logger.info("检测到 Hard 数据扩展: %d -> %d，合并新增行", len(df), len(source))
                # append missing rows by position / sample_id
                if "sample_id" in df.columns and "sample_id" in source.columns:
                    existing = set(df["sample_id"].astype(str))
                    extra = source[~source["sample_id"].astype(str).isin(existing)]
                    import pandas as pd

                    df = pd.concat([df, extra], ignore_index=True)
                else:
                    df = source
        else:
            df = source

        df = ensure_hard_question_index(df)
        df = ensure_hard_answer_columns(df, self.models)
        total = len(df)
        end = self.end if self.end > 0 else total
        selected = list(range(max(self.start - 1, 0), min(end, total)))
        logger.info(
            "共 %d 题（随题库文件变化），本次 %d–%d",
            total,
            selected[0] + 1 if selected else 0,
            selected[-1] + 1 if selected else 0,
        )

        clients = {}
        if not self.dry_run:
            for model in self.models:
                clients[model] = create_client(self.config, model, cache_subdir="hard_stage1")

        stats = {m: {"new": 0, "skipped": 0, "errors": 0} for m in self.models}

        for model in self.models:
            logger.info("\n--- 模型 %s ---", model)
            runtime = get_runtime_generation(self.config, model)
            model_cfg = get_model_cfg(self.config, model)
            model_thinking = bool(model_cfg.get("enable_thinking", True))
            if not self.dry_run:
                model_thinking = model_thinking and bool(
                    getattr(clients[model], "enable_thinking", True)
                )
            effective_thinking = bool(runtime["enable_thinking"]) and model_thinking
            use_max_tokens = int(runtime["max_tokens"])
            logger.info(
                "generation: thinking=%s temp=%.2f max_tokens=%d",
                "开启" if effective_thinking else "关闭",
                runtime["temperature"],
                use_max_tokens,
            )
            pending = []
            for idx in selected:
                if self.resume and not self.overwrite and hard_answer_done(df, idx, model):
                    stats[model]["skipped"] += 1
                    continue
                if self.dry_run:
                    query = str(df.at[idx, COL_QUERY]).strip()
                    logger.info(
                        "[%s] %d/%d [dry-run] query_len=%d", model, idx + 1, total, len(query)
                    )
                    continue
                pending.append(idx)
            if not pending:
                self._save(df)
                continue

            client = clients[model]
            workers = effective_concurrency(client, self.concurrency)
            logger.info("待作答 %d 题，并发 %d", len(pending), workers)

            def call(
                idx: int,
                client=client,
                runtime=runtime,
                use_thinking=effective_thinking,
                use_max_tokens=use_max_tokens,
            ):
                return client.chat(
                    [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": str(df.at[idx, COL_QUERY]).strip()},
                    ],
                    temperature=runtime["temperature"],
                    max_tokens=use_max_tokens,
                    repetition_penalty=runtime.get("repetition_penalty_local"),
                    frequency_penalty=runtime.get("frequency_penalty"),
                    presence_penalty=runtime.get("presence_penalty"),
                    enable_thinking=use_thinking,
                )

            processed = 0
            for idx, chat, exc in map_calls(pending, call, workers):
                sample_id = (
                    str(df.at[idx, "sample_id"]) if "sample_id" in df.columns else f"hard_{idx + 1}"
                )
                logger.info("[%s] %d/%d %s", model, idx + 1, total, sample_id)
                if exc is None:
                    df.at[idx, answer_col(model)] = chat.content
                    stats[model]["new"] += 1
                    processed += 1
                    self.usage_logger.log(
                        UsageRecord(
                            timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
                            user=self.usage_logger.user,
                            stage="hard_stage1",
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
                    logger.info("  answer_len=%d tokens=%d", len(chat.content), chat.total_tokens)
                else:
                    stats[model]["errors"] += 1
                    df.at[idx, answer_col(model)] = f"{ERROR_PREFIX} {exc}"
                    self.usage_logger.log(
                        UsageRecord(
                            timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
                            user=self.usage_logger.user,
                            stage="hard_stage1",
                            model_name=model,
                            model_id=client.model_id,
                            sample_id=sample_id,
                            question_index=idx + 1,
                            prompt_tokens=0,
                            completion_tokens=0,
                            total_tokens=0,
                            latency_ms=0,
                            success=False,
                            backend=client.backend,
                            error=str(exc),
                        )
                    )
                    logger.error("  ERROR: %s", exc)
                    self._save(df)

                if processed > 0 and processed % self.save_interval == 0:
                    self._save(df)

            self._save(df)

        summary = {"task": "hard_stage1", "n_questions": total, "models": stats}
        print("\n=== Hard Stage1 汇总 ===")
        for model, s in stats.items():
            print(f"  {model}: 新增 {s['new']}, 跳过 {s['skipped']}, 错误 {s['errors']}")
        print(f"结果: {self.output_path}")
        return summary

    def _save(self, df) -> None:
        base = ["hard_question_index", COL_QUERY, "sample_id", COL_KEY_POINTS]
        base.extend([c for c in df.columns if c.startswith("expression_")])
        base = [c for c in base if c in df.columns]

        def per_model(m: str) -> list[str]:
            return [answer_col(m)]

        out = filter_columns(df, self.models, base, per_model)
        save_records_json(out, self.output_path)
