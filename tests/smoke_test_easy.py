#!/usr/bin/env python3
"""Easy smoke test: 10 questions, qwen3.8-27b, no outputs/ pollution."""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from tests.smoke_common import (  # noqa: E402
    EVAL_MODEL,
    SmokeFailure,
    cleanup_tmp,
    make_temp_experiment,
    preflight,
    run_phase,
)

EASY_START = 1
EASY_END = 10


def _validate(results: dict, experiment_root: Path) -> None:
    easy = (results.get("parts") or {}).get("easy") or {}
    em = easy.get("models", {}).get(EVAL_MODEL, {})
    done = int(em.get("evaluated", 0) or 0)
    if int(em.get("errors", 0) or 0) > 0:
        raise SmokeFailure(f"Easy 推理错误 errors={em.get('errors')}")
    if done < (EASY_END - EASY_START + 1):
        raise SmokeFailure(f"Easy 未覆盖 10 题 (evaluated={done})")
    details = experiment_root / "easy" / "details.json"
    if not details.exists():
        raise SmokeFailure(f"未生成 Easy details: {details}")


def run_smoke(*, keep_tmpdir: bool = False) -> None:
    from factorllm_benchmark.utils.config import ensure_offroot_runtime_caches, load_config
    from factorllm_benchmark.utils.logging_setup import setup_logging

    cache_root = ensure_offroot_runtime_caches()
    setup_logging("INFO")
    print(f"[smoke-easy] runtime caches -> {cache_root}")
    config = load_config(_ROOT / "configs" / "default.yaml")
    preflight(config)
    smoke_cfg, experiment, tmp_root = make_temp_experiment(config, task="easy")
    print(f"[smoke-easy] experiment: {experiment.root}")
    try:
        results = run_phase(
            config=smoke_cfg,
            experiment=experiment,
            task="easy",
            start=EASY_START,
            end=EASY_END,
            skip_backtest=True,
        )
        _validate(results, experiment.root)
    finally:
        cleanup_tmp(tmp_root, keep_tmpdir)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Easy smoke test")
    parser.add_argument("--keep-tmpdir", action="store_true")
    args = parser.parse_args(argv)
    try:
        run_smoke(keep_tmpdir=args.keep_tmpdir)
    except SmokeFailure as exc:
        print(f"SMOKE FAILED: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001
        print(f"SMOKE FAILED (unexpected): {type(exc).__name__}: {exc}", file=sys.stderr)
        traceback.print_exc()
        return 1
    print("SMOKE PASSED: Easy(10)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
