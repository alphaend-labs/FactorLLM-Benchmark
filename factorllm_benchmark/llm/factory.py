"""Model client factory."""

from __future__ import annotations

import logging
from typing import Any

from ..utils.config import ensure_offroot_runtime_caches, get_model_cfg
from .api_client import APIModelClient
from .base import BaseModelClient
from .local_client import LocalModelClient
from .vllm_client import VLLMModelClient, vllm_base_url

logger = logging.getLogger(__name__)


def create_client(
    config: dict[str, Any],
    model_name: str,
    cache_subdir: str | None = None,
) -> BaseModelClient:
    # Keep temps / Triton / HF / ModelScope caches off root `/`.
    ensure_offroot_runtime_caches()
    cfg = get_model_cfg(config, model_name)
    backend = cfg.get("backend", "api")
    cache_dir = None
    if cache_subdir:
        cache_root = config.get("paths", {}).get("cache_dir")
        if cache_root:
            cache_dir = f"{cache_root}/{cache_subdir}/{model_name}"

    if backend == "api":
        client = APIModelClient.from_config(cfg, cache_dir=cache_dir)
    elif backend == "local" and vllm_base_url():
        client = VLLMModelClient.from_local_config(cfg, vllm_base_url(), cache_dir=cache_dir)
    elif backend == "local":
        client = LocalModelClient.from_config(cfg)
    else:
        raise ValueError(f"未知 backend: {backend} (model={model_name})")

    logger.info(
        "创建模型客户端: %s backend=%s model_id=%s",
        client.name,
        client.backend,
        client.model_id,
    )
    return client
