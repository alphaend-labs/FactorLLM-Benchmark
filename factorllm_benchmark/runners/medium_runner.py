"""Medium benchmark runner."""

from __future__ import annotations

from typing import Any

from ..data.medium import load_medium_benchmark
from ..prompts.medium import SYSTEM_PROMPT, build_medium_prompt
from ..utils.usage import UsageLogger
from .formula_runner import FormulaBenchmarkRunner


class MediumBenchmarkRunner(FormulaBenchmarkRunner):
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
        medium_cfg = config.get("medium", {})
        easy_cfg = config.get("easy", {})
        super().__init__(
            config=config,
            models=models,
            usage_logger=usage_logger,
            task="medium",
            data_path=config["paths"]["medium_data"],
            load_fn=load_medium_benchmark,
            prompt_fn=build_medium_prompt,
            system_prompt=SYSTEM_PROMPT,
            resume=resume,
            overwrite=overwrite,
            dry_run=dry_run,
            start=start,
            end=end,
            delay=float(medium_cfg.get("delay", easy_cfg.get("delay", 1.0))),
            cache_subdir="medium",
        )
