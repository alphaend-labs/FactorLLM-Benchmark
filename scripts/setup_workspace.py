#!/usr/bin/env python3
"""Create FactorLLM-Benchmark workspace directories and print a readiness checklist.

Creates (if missing):
  - open_source_models/
  - .qlib/qlib_data/cn_data/
  - outputs/
  - logs/
  - data/cache/

Does not download models or Qlib data — use:
  python scripts/download_models.py
  python scripts/download_qlib_data.py

Example:
  python scripts/setup_workspace.py
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

QLIB_CN = ROOT / ".qlib" / "qlib_data" / "cn_data"

DIRS = [
    ROOT / "open_source_models",
    QLIB_CN,
    ROOT / "outputs",
    ROOT / "logs",
    ROOT / "data" / "cache",
]

KNOWN_LOCAL_ALIASES = (
    "qwen3.8-27b",
    "factorllm-1.0-qwen3.8-27b-report",
    "factorllm-1.0-qwen3.8-27b-library",
    "factorllm-1.0-qwen3.8-27b-distill",
)


def _load_dotenv() -> None:
    env_path = ROOT / ".env"
    if not env_path.exists():
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(env_path)
    except ImportError:
        pass


def ensure_dirs() -> list[Path]:
    created: list[Path] = []
    for d in DIRS:
        if not d.exists():
            d.mkdir(parents=True, exist_ok=True)
            created.append(d)
    return created


def _has_model_weights(alias_dir: Path) -> bool:
    if not alias_dir.is_dir():
        return False
    return (alias_dir / "config.json").exists() and (
        any(alias_dir.glob("*.safetensors"))
        or any(alias_dir.glob("*.bin"))
        or any(alias_dir.glob("*.gguf"))
    )


def looks_like_cn_data(path: Path) -> bool:
    try:
        if not path.is_dir():
            return False
        has_cal = (path / "calendars").is_dir() or any(path.glob("calendars*"))
        has_feat = (path / "features").is_dir()
        has_inst = (path / "instruments").is_dir()
        return bool(has_cal and (has_feat or has_inst))
    except OSError:
        return False


def resolve_qlib_dir() -> tuple[Path, str | None]:
    """Return (path, warning). Warning only for broken/inaccessible env overrides."""
    raw = os.environ.get("QLIB_DATA_DIR", "").strip()
    default = QLIB_CN.resolve()
    if not raw:
        return default, None

    configured = Path(raw).expanduser()
    if not configured.is_absolute():
        configured = (ROOT / configured).resolve()

    try:
        _ = configured.exists()
    except OSError as exc:
        return default, f"QLIB_DATA_DIR={raw} 无权限访问 ({exc})，回退 {default}"

    return configured, None


def print_checklist() -> None:
    _load_dotenv()
    qlib_dir, qlib_warn = resolve_qlib_dir()
    print("=== FactorLLM-Benchmark 工作区检查 ===")
    print(f"项目根: {ROOT}")
    print()

    for d in DIRS:
        mark = "OK" if d.is_dir() else "缺"
        print(f"  [{mark}] 目录 {d.relative_to(ROOT)}/")

    if (ROOT / ".env").exists():
        print("  [OK] .env 已存在")
    else:
        print("  [缺] .env — 请: cp configs/.env.example .env 并填写 API Key")

    if qlib_warn:
        print(f"  [!] {qlib_warn}")

    if looks_like_cn_data(qlib_dir):
        print(f"  [OK] Qlib cn_data: {qlib_dir}")
    else:
        print(f"  [缺] Qlib cn_data（Hard 回测需要）: {qlib_dir}")
        print("       → python scripts/download_qlib_data.py")
        print("       → 或不回测时加 --skip-backtest")

    print()
    print("  本地模型（仅 local backend 需要）:")
    any_model = False
    for alias in KNOWN_LOCAL_ALIASES:
        ok = _has_model_weights(ROOT / "open_source_models" / alias)
        any_model = any_model or ok
        print(f"    [{'OK' if ok else '缺'}] {alias}")
    if not any_model:
        print("       → python scripts/download_models.py --models qwen3.8-27b")
        print("       → 或只用 API 模型，跳过本项")
    print()
    print("准备就绪提示:")
    print("  - 仅 API Easy: 有 .env + 依赖即可")
    print("  - 本地模型: python scripts/download_models.py --models <alias>")
    print("  - Hard 回测: python scripts/download_qlib_data.py")


def main() -> int:
    created = ensure_dirs()
    if created:
        print("已创建目录:")
        for d in created:
            print(f"  + {d.relative_to(ROOT)}/")
    else:
        print("目录骨架已就绪（无需新建）。")
    print()
    print_checklist()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
