#!/usr/bin/env python3
"""Serve one local model alias with vLLM for the benchmark.

Looks up the alias in the config, then runs ``vllm serve`` on its weights with
the alias as the served model name and the flags from the vLLM Qwen3.8-27B
recipe (reasoning parser, text-only). Point the benchmark at the server with
``FACTORLLM_VLLM_BASE_URL`` (printed on start). See docs/vllm.md.

vLLM lives in its own environment (it pins its own torch build), so this
script uses only the standard library plus PyYAML from the benchmark env.

Examples:
  CUDA_VISIBLE_DEVICES=0,1,2,3 python scripts/serve_vllm.py --model qwen3.8-27b
  python scripts/serve_vllm.py --model factorllm-1.0-qwen3.8-27b-report --tp 2 --port 8001
  python scripts/serve_vllm.py --model qwen3.8-27b --print   # show the command only
  python scripts/serve_vllm.py --model qwen3.8-27b -- --gpu-memory-utilization 0.85
"""

from __future__ import annotations

import argparse
import os
import shlex
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def visible_gpu_count() -> int:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if visible:
        return len([d for d in visible.split(",") if d.strip()])
    return 1


def build_command(args: argparse.Namespace, model_path: str) -> list[str]:
    cmd = [
        args.vllm,
        "serve",
        model_path,
        "--served-model-name",
        args.model,
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--tensor-parallel-size",
        str(args.tp),
        "--max-model-len",
        str(args.max_model_len),
        # Split <think> reasoning out of the reply, as the benchmark scores the answer only.
        "--reasoning-parser",
        "qwen3",
        # Qwen3.8 checkpoints carry a vision tower; skipping it frees KV-cache memory.
        "--language-model-only",
    ]
    return cmd + args.extra


def main() -> int:
    parser = argparse.ArgumentParser(description="用 vLLM 启动一个本地模型别名的服务")
    parser.add_argument("--model", required=True, help="configs 中 backend: local 的模型别名")
    parser.add_argument("--config", default="configs/default.yaml", help="配置文件路径")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--tp",
        type=int,
        default=None,
        help="tensor parallel 卡数（默认 = CUDA_VISIBLE_DEVICES 里的卡数）",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=32768,
        help="上下文长度上限（默认 32768：题目 + 16384 输出绰绰有余）",
    )
    parser.add_argument(
        "--vllm",
        default=os.environ.get("VLLM_BIN", "vllm"),
        help="vllm 可执行文件（默认读 VLLM_BIN，否则 PATH 中的 vllm）",
    )
    parser.add_argument("--print", action="store_true", help="只打印命令，不启动")
    parser.add_argument("extra", nargs="*", help="`--` 之后的参数原样传给 vllm serve")
    args = parser.parse_args()
    if args.tp is None:
        args.tp = visible_gpu_count()

    from factorllm_benchmark.utils.config import get_model_cfg, load_config

    config = load_config(args.config)
    try:
        cfg = get_model_cfg(config, args.model)
    except KeyError as exc:
        print(exc, file=sys.stderr)
        return 1
    if cfg.get("backend") != "local":
        print(f"{args.model} 不是 backend: local 的模型，无需用 vLLM 启动", file=sys.stderr)
        return 1
    model_path = str(cfg["model_path"])
    if not Path(model_path).is_dir():
        print(f"权重目录不存在: {model_path}（检查 FACTORLLM_MODEL_ROOT）", file=sys.stderr)
        return 1

    cmd = build_command(args, model_path)
    print(shlex.join(cmd))
    url_host = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
    print(
        f"\n启动后在评测环境中设置:\n  export FACTORLLM_VLLM_BASE_URL=http://{url_host}:{args.port}/v1\n"
    )
    if args.print:
        return 0
    if shutil.which(args.vllm) is None:
        print(f"找不到 vllm 可执行文件: {args.vllm}（用 --vllm 或 VLLM_BIN 指定）", file=sys.stderr)
        return 1
    env = dict(os.environ)
    env.setdefault("VLLM_USE_RUST_FRONTEND", "1")
    # Weights read cold from a network or shared disk can take well over vLLM's
    # default 600 s to load, and the server then exits half-way through loading.
    env.setdefault("VLLM_ENGINE_READY_TIMEOUT_S", "3600")
    sys.stdout.flush()
    os.execvpe(cmd[0], cmd, env)
    return 0  # unreachable


if __name__ == "__main__":
    raise SystemExit(main())
