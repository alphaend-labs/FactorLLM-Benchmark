#!/usr/bin/env python3
"""Download the open base model into open_source_models/.

Supported aliases:
  qwen3.8-27b

Examples:
  python scripts/download_models.py --models qwen3.8-27b --source modelscope
  HF_ENDPOINT=https://hf-mirror.com python scripts/download_models.py --models qwen3.8-27b --source hf
"""

from __future__ import annotations

import argparse
import errno
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIR = ROOT / "open_source_models"

# Leave headroom beyond advertised size (cache, unpack, FS overhead).
DISK_MARGIN_GB = 2.0

MODEL_SPECS = {
    "qwen3.8-27b": {
        "local_dir": "qwen3.8-27b",
        "hf": "Qwen/Qwen3.8-27B",
        "modelscope": "Qwen/Qwen3.8-27B",
        "approx_gb": 56,
    },
}


def free_gb(path: Path) -> float:
    usage = shutil.disk_usage(path)
    return usage.free / (1024**3)


def is_complete_model(target: Path) -> bool:
    if not target.is_dir():
        return False
    has_config = (target / "config.json").exists()
    has_weights = (
        any(target.glob("*.safetensors")) or any(target.glob("*.bin")) or any(target.glob("*.gguf"))
    )
    return has_config and has_weights


def cleanup_incomplete(target: Path, *, reason: str) -> None:
    """Remove a partially downloaded model directory to free disk."""
    if not target.exists():
        return
    if is_complete_model(target):
        return
    print(f"[cleanup] 清除未完成下载 ({reason}): {target}", file=sys.stderr)
    shutil.rmtree(target, ignore_errors=True)


def _is_disk_full(exc: BaseException) -> bool:
    if isinstance(exc, OSError) and exc.errno in {errno.ENOSPC, errno.EDQUOT}:
        return True
    msg = str(exc).lower()
    needles = (
        "no space left",
        "enospc",
        "disk full",
        "not enough space",
        "磁盘空间",
        "空间不足",
        "out of space",
    )
    return any(n in msg for n in needles)


def download_one(alias: str, out_root: Path, source: str) -> Path:
    if alias not in MODEL_SPECS:
        raise KeyError(f"未知模型别名: {alias}. 可选: {list(MODEL_SPECS)}")
    spec = MODEL_SPECS[alias]
    target = out_root / spec["local_dir"]

    if is_complete_model(target):
        print(f"[skip] {alias} 已存在: {target}")
        return target

    # Previous interrupted run may have left junk; free it before size check.
    if target.exists():
        cleanup_incomplete(target, reason="上次未完成")

    need = float(spec.get("approx_gb", 10)) + DISK_MARGIN_GB
    free = free_gb(out_root if out_root.exists() else ROOT)
    if free < need:
        raise RuntimeError(
            f"磁盘空间不足: {alias} 约需 {need:.0f}GB（含余量），当前仅剩 {free:.1f}GB。"
            f"请清理磁盘后重试，或手动把权重放到 {target}"
        )

    target.mkdir(parents=True, exist_ok=True)
    repo_id = spec["modelscope" if source == "modelscope" else "hf"]
    print(f"[download] {alias} <- {source}:{repo_id}")
    print(f"  目标目录: {target}")
    print(f"  可用磁盘: {free:.1f} GB（预估需要约 {need:.0f} GB）")
    if source == "hf" and not os.environ.get("HF_ENDPOINT"):
        print("  提示: 若直连失败，可设置 HF_ENDPOINT=https://hf-mirror.com")

    try:
        if source == "modelscope":
            from modelscope.hub.snapshot_download import snapshot_download

            path = snapshot_download(repo_id, local_dir=str(target))
            print(f"[ok] modelscope -> {path}")
        else:
            from huggingface_hub import snapshot_download

            path = snapshot_download(repo_id=repo_id, local_dir=str(target))
            print(f"[ok] huggingface -> {path}")
    except KeyboardInterrupt:
        cleanup_incomplete(target, reason="用户中断")
        print(f"[abort] {alias}: 已中断并清理未完成文件", file=sys.stderr)
        raise
    except Exception as exc:  # noqa: BLE001
        reason = "磁盘已满" if _is_disk_full(exc) else "下载失败"
        cleanup_incomplete(target, reason=reason)
        print(f"[fail] {alias}: {exc}", file=sys.stderr)
        if _is_disk_full(exc):
            print(
                f"提示: 磁盘空间不足，已清理 {target}。"
                f"当前可用 {free_gb(out_root):.1f} GB，清理后再重试。",
                file=sys.stderr,
            )
        else:
            print(
                "提示: 可切换 --source / 设置 HF_ENDPOINT 后重试；未完成目录已自动清除。",
                file=sys.stderr,
            )
        raise

    if not is_complete_model(target):
        cleanup_incomplete(target, reason="下载结果不完整")
        raise RuntimeError(f"{alias} 下载结束但未找到完整权重，已清理 {target}")

    return target


def main() -> int:
    parser = argparse.ArgumentParser(description="下载 FactorLLM-Benchmark 开源评测模型")
    parser.add_argument(
        "--models",
        default="qwen3.8-27b",
        help="逗号分隔模型别名",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=DEFAULT_DIR,
        help=f"输出根目录（默认 {DEFAULT_DIR}）",
    )
    parser.add_argument(
        "--source",
        choices=["modelscope", "hf"],
        default="modelscope",
        help="下载源（默认 modelscope；用 hf 时可配 HF_ENDPOINT 镜像）",
    )
    args = parser.parse_args()
    # Hub/ModelScope download caches must not land on root `/`.
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from factorllm_benchmark.utils.config import ensure_offroot_runtime_caches

    ensure_offroot_runtime_caches()
    aliases = [m.strip() for m in args.models.split(",") if m.strip()]
    args.outdir.mkdir(parents=True, exist_ok=True)

    failed = []
    for alias in aliases:
        try:
            download_one(alias, args.outdir, args.source)
        except KeyboardInterrupt:
            print("\n已中断。未完成的模型目录已清理。", file=sys.stderr)
            return 130
        except Exception:
            failed.append(alias)

    if failed:
        print(f"\n失败: {failed}", file=sys.stderr)
        print(f"当前可用磁盘: {free_gb(args.outdir):.1f} GB", file=sys.stderr)
        return 1
    print("\n全部完成。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
