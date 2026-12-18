"""Shared helpers for Easy / Medium / Hard smoke tests."""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# The eval model runs locally; the judge is the default API judge, so the smoke
# test does not need GPU memory for two 27B models.
EVAL_MODEL = "qwen3.8-27b"
JUDGE_MODEL = "deepseek-v4-pro"


class SmokeFailure(Exception):
    """Raised when a smoke check fails."""


def preflight(config: dict[str, Any], *, need_judge: bool = False, need_qlib: bool = False) -> None:
    llm = config.get("llm", {})
    names = [EVAL_MODEL] + ([JUDGE_MODEL] if need_judge else [])
    for name in names:
        cfg = llm.get(name)
        if not isinstance(cfg, dict):
            raise SmokeFailure(f"config.llm 缺少模型定义: {name}")
        if cfg.get("backend") == "api":
            key_env = cfg.get("api_key_env")
            if key_env and not os.environ.get(key_env):
                raise SmokeFailure(f"{name} 需要 API key: 请在 .env 中设置 {key_env}")
            continue
        if cfg.get("backend") != "local":
            raise SmokeFailure(f"smoke 不支持 {name} 的 backend: {cfg.get('backend')}")
        model_path = Path(cfg.get("model_path", ""))
        if not model_path.is_dir():
            raise SmokeFailure(f"本地模型目录不存在: {name} -> {model_path}")
        has_weights = any(model_path.glob("*.safetensors")) or any(
            model_path.glob("model*.safetensors*")
        )
        if not has_weights:
            raise SmokeFailure(f"本地模型权重缺失: {model_path}")

    required = ["easy_data", "medium_data", "hard_data"]
    if need_qlib:
        required.append("backtest_config")
    for key in required:
        path = Path(config["paths"][key])
        if not path.exists():
            raise SmokeFailure(f"缺失数据/配置: paths.{key}={path}")

    if need_qlib:
        qlib_raw = os.environ.get("QLIB_DATA_DIR") or str(_ROOT / ".qlib" / "qlib_data" / "cn_data")
        qlib_dir = Path(qlib_raw).expanduser()
        if not qlib_dir.is_absolute():
            qlib_dir = (_ROOT / qlib_dir).resolve()
        os.environ["QLIB_DATA_DIR"] = str(qlib_dir)
        if not (qlib_dir / "calendars").is_dir() or not (qlib_dir / "features").is_dir():
            raise SmokeFailure(f"Qlib cn_data 不可用: {qlib_dir}")


def prepare_smoke_config(
    config: dict[str, Any], tmp_root: Path, *, delay: float = 0.0
) -> dict[str, Any]:
    config = json.loads(json.dumps(config))
    config["models"] = [EVAL_MODEL]
    config["judge_model"] = JUDGE_MODEL
    config["paths"]["output_dir"] = str(tmp_root / "experiment_root")
    config["paths"]["cache_dir"] = str(tmp_root / "cache")
    config["paths"]["log_dir"] = str(tmp_root / "logs")
    config.setdefault("easy", {})["delay"] = delay
    config.setdefault("medium", {})["delay"] = delay
    gen = config.setdefault("generation", {})
    gen["save_interval"] = 1
    gen["max_tokens"] = min(int(gen.get("max_tokens", 16384)), 4096)
    cfg = config["llm"][EVAL_MODEL]
    cfg["max_new_tokens"] = min(int(cfg.get("max_new_tokens", 16384)), 4096)
    return config


def run_phase(
    *,
    config: dict[str, Any],
    experiment,
    task: str,
    hard_stage: str = "all",
    start: int,
    end: int,
    backtest_mode: str = "full_library",
    skip_backtest: bool = False,
) -> dict[str, Any]:
    from factorllm_benchmark.runners.unified import UnifiedBenchmarkRunner
    from factorllm_benchmark.utils.usage import UsageLogger

    usage_logger = UsageLogger(experiment.logs_dir, user="smoke", session_tag=f"smoke_{task}")
    runner = UnifiedBenchmarkRunner(
        config=config,
        models=[EVAL_MODEL],
        usage_logger=usage_logger,
        experiment=experiment,
        task=task,
        hard_stage=hard_stage,
        judge_model=JUDGE_MODEL,
        resume=True,
        overwrite=False,
        dry_run=False,
        start=start,
        end=end,
        backtest_mode=backtest_mode,
        skip_backtest=skip_backtest,
        ground_truth=False,
    )
    return runner.run()


def make_temp_experiment(config: dict[str, Any], *, task: str, skip_backtest: bool = False):
    from factorllm_benchmark.utils.experiment import ExperimentSession

    tmp_parent = tempfile.mkdtemp(prefix=f"factorllm_smoke_{task}_")
    tmp_root = Path(tmp_parent)
    smoke_cfg = prepare_smoke_config(config, tmp_root)
    outputs_root = Path(smoke_cfg["paths"]["output_dir"])
    outputs_root.mkdir(parents=True, exist_ok=True)
    experiment = ExperimentSession.create(
        outputs_root,
        task=task,
        hard_stage="all",
        models=[EVAL_MODEL],
        judge_model=JUDGE_MODEL,
        user="smoke",
        dry_run=False,
        skip_backtest=skip_backtest,
        extra={"smoke": True},
    )
    smoke_cfg["paths"]["output_dir"] = str(experiment.root)
    return smoke_cfg, experiment, tmp_root


def cleanup_tmp(tmp_root: Path, keep: bool) -> None:
    if keep:
        print(f"[smoke] --keep-tmpdir: 保留 {tmp_root}")
        return
    shutil.rmtree(tmp_root, ignore_errors=True)
    print("[smoke] temp dir cleaned")
