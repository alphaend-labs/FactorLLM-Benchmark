"""Easy benchmark runner."""

from __future__ import annotations

from typing import Any

from ..data.easy import load_easy_benchmark
from ..prompts.easy import SYSTEM_PROMPT
from ..utils.usage import UsageLogger
from .formula_runner import FormulaBenchmarkRunner


class EasyBenchmarkRunner(FormulaBenchmarkRunner):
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
        easy_cfg = config.get("easy", {})
        super().__init__(
            config=config,
            models=models,
            usage_logger=usage_logger,
            task="easy",
            data_path=config["paths"]["easy_data"],
            load_fn=load_easy_benchmark,
            prompt_fn=lambda query: str(query).strip(),
            system_prompt=SYSTEM_PROMPT,
            resume=resume,
            overwrite=overwrite,
            dry_run=dry_run,
            start=start,
            end=end,
            delay=float(easy_cfg.get("delay", 1.0)),
            cache_subdir="easy",
        )
