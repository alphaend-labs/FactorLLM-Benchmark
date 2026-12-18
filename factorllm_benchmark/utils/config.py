"""Config helpers."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _is_on_root_filesystem(path: Path) -> bool:
    """True when ``path`` resolves onto the same mount as ``/`` (often full)."""
    try:
        resolved = path.expanduser().resolve()
        # Prefer an existing ancestor for stat().
        probe = resolved if resolved.exists() else resolved.parent
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        return os.stat(probe).st_dev == os.stat("/").st_dev
    except OSError:
        return True


def _writable_dir(path: Path) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / ".fm_cache_write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return True
    except OSError:
        return False


def ensure_offroot_runtime_caches() -> Path:
    """Redirect runtime temps/caches off the root disk onto a writable ``tmp``.

    Target (default): ``<project_parent>/tmp``. Override with the environment
    variable ``FACTORLLM_CACHE_ROOT``.

    Covers tempdirs, Triton/torch inductor/CUDA, HuggingFace, ModelScope,
    torch hub, joblib, matplotlib, numba, pip. Does **not** relocate project
    ``paths.cache_dir`` / ``data/cache`` (API + factor caches stay in-repo).
    """
    root = project_root()
    # Prefer explicit override, then the shared sibling tmp (NOT data/cache).
    candidates = [
        os.environ.get("FACTORLLM_CACHE_ROOT"),
        str(root.parent / "tmp"),
        os.environ.get("TMPDIR"),
        os.environ.get("TEMP"),
    ]
    base: Path | None = None
    for raw in candidates:
        if not raw:
            continue
        path = Path(raw).expanduser()
        # Skip root-mount candidates when a better shared path exists later,
        # unless nothing else works.
        if _is_on_root_filesystem(path):
            continue
        if _writable_dir(path):
            base = path
            break
    if base is None:
        # Last resort: shared sibling even if detect failed; then /tmp.
        for raw in (str(root.parent / "tmp"), "/tmp"):
            path = Path(raw).expanduser()
            if _writable_dir(path):
                base = path
                break
    if base is None:
        base = Path("/tmp")
        base.mkdir(parents=True, exist_ok=True)

    def _set_dir(env_key: str, subdir: str) -> Path:
        target = base / subdir
        target.mkdir(parents=True, exist_ok=True)
        current = os.environ.get(env_key, "").strip()
        if not current or _is_on_root_filesystem(Path(current)):
            os.environ[env_key] = str(target)
        else:
            # Keep a non-root override the user already set.
            Path(current).expanduser().mkdir(parents=True, exist_ok=True)
        return Path(os.environ[env_key]).expanduser()

    # Process-wide temp (tempfile / joblib / many libs).
    for key in ("TMPDIR", "TEMP", "TMP"):
        current = os.environ.get(key, "").strip()
        if not current or _is_on_root_filesystem(Path(current)):
            os.environ[key] = str(base)

    _set_dir("TRITON_CACHE_DIR", "triton_cache")
    _set_dir("TORCHINDUCTOR_CACHE_DIR", "torchinductor_cache")
    _set_dir("CUDA_CACHE_PATH", "cuda_cache")

    # Generic user cache root (many tools honor XDG_CACHE_HOME).
    xdg = _set_dir("XDG_CACHE_HOME", "xdg_cache")

    # Hugging Face / transformers
    hf_home = _set_dir("HF_HOME", "hf_home")
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(hf_home / "hub"))
    os.environ.setdefault("TRANSFORMERS_CACHE", str(hf_home / "transformers"))
    os.environ.setdefault("HF_DATASETS_CACHE", str(hf_home / "datasets"))
    Path(os.environ["HUGGINGFACE_HUB_CACHE"]).mkdir(parents=True, exist_ok=True)
    Path(os.environ["TRANSFORMERS_CACHE"]).mkdir(parents=True, exist_ok=True)
    Path(os.environ["HF_DATASETS_CACHE"]).mkdir(parents=True, exist_ok=True)

    # ModelScope
    _set_dir("MODELSCOPE_CACHE", "modelscope_cache")
    os.environ.setdefault("MODELSCOPE_HOME", os.environ["MODELSCOPE_CACHE"])

    # Torch hub / extensions
    _set_dir("TORCH_HOME", "torch_home")

    # Joblib / matplotlib / numba / pip (scripts)
    _set_dir("JOBLIB_TEMP_FOLDER", "joblib_tmp")
    _set_dir("MPLCONFIGDIR", "matplotlib")
    _set_dir("NUMBA_CACHE_DIR", "numba_cache")
    _set_dir("PIP_CACHE_DIR", "pip_cache")

    # Keep a pointer for debugging / smoke banners.
    os.environ.setdefault("FACTORLLM_CACHE_ROOT", str(base))
    # Ensure XDG exists even if already set off-root.
    xdg.mkdir(parents=True, exist_ok=True)
    return base


def ensure_offroot_compiler_caches() -> Path:
    """Backward-compatible alias of :func:`ensure_offroot_runtime_caches`."""
    return ensure_offroot_runtime_caches()


# ``${VAR}`` or ``${VAR:-default}`` inside any config string.
_ENV_PLACEHOLDER = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def _sub_env_placeholder(match: re.Match[str]) -> str:
    name, default = match.group(1), match.group(2)
    value = os.environ.get(name, "")
    if value:
        return value
    return "" if default is None else default


def expand_env_placeholders(value: Any) -> Any:
    """Resolve ``${VAR}`` / ``${VAR:-default}`` in config strings.

    Lets users keep machine-specific values (local weight paths, API base
    URLs, judge alias, ...) in ``.env`` instead of editing the YAML files.
    Values are expanded after ``.env`` is loaded and before relative paths
    are resolved against the project root.
    """
    if isinstance(value, str):
        return _ENV_PLACEHOLDER.sub(_sub_env_placeholder, value)
    if isinstance(value, dict):
        return {key: expand_env_placeholders(item) for key, item in value.items()}
    if isinstance(value, list):
        return [expand_env_placeholders(item) for item in value]
    return value


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    root = project_root()
    env_path = root / ".env"
    if env_path.exists():
        load_dotenv(env_path)
    else:
        load_dotenv()
    ensure_offroot_runtime_caches()

    path = Path(config_path) if config_path else root / "configs" / "default.yaml"
    if not path.is_absolute():
        path = root / path
    if not path.exists():
        raise FileNotFoundError(f"配置文件不存在: {path}")

    with path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}

    # Resolve ${VAR} / ${VAR:-default} from the environment (.env included).
    config = expand_env_placeholders(config)

    config["_project_root"] = str(root)
    config["_config_path"] = str(path)

    paths = config.setdefault("paths", {})
    for key in (
        "easy_data",
        "medium_data",
        "hard_data",
        "output_dir",
        "cache_dir",
        "log_dir",
        "open_source_models_dir",
        "backtest_config",
    ):
        if key in paths and paths[key] and not os.path.isabs(paths[key]):
            paths[key] = str(root / paths[key])

    # resolve local model paths
    llm = config.get("llm", {})
    for name, cfg in list(llm.items()):
        if not isinstance(cfg, dict):
            continue
        model_path = cfg.get("model_path")
        if model_path and not os.path.isabs(model_path):
            cfg["model_path"] = str(root / model_path)

    return config


def get_generation_cfg(config: dict[str, Any]) -> dict[str, Any]:
    """Pipeline-wide sampling fallbacks shared by Easy / Medium / Hard."""
    raw = config.get("generation") or {}
    rp = raw.get("repetition_penalty", 1.05)
    fp = raw.get("frequency_penalty", 0.15)
    pp = raw.get("presence_penalty")
    top_p = raw.get("top_p")
    top_k = raw.get("top_k")
    return {
        "save_interval": int(raw.get("save_interval", 3)),
        # Model calls in flight at once (API and vLLM backends; see docs/vllm.md).
        "concurrency": max(1, int(raw.get("concurrency", 1))),
        "temperature": float(raw.get("temperature", 0.6)),
        "enable_thinking": bool(raw.get("enable_thinking", True)),
        "repetition_penalty": float(rp) if rp is not None else None,
        "frequency_penalty": float(fp) if fp is not None else None,
        "presence_penalty": float(pp) if pp is not None else None,
        "top_p": float(top_p) if top_p is not None else None,
        "top_k": int(top_k) if top_k is not None else None,
        "max_tokens": int(raw.get("max_tokens", 16384)),
    }


def get_model_cfg(config: dict[str, Any], model_name: str) -> dict[str, Any]:
    llm = config.get("llm", {})
    if model_name not in llm or not isinstance(llm[model_name], dict):
        raise KeyError(f"配置中未找到模型: {model_name}")
    cfg = dict(llm[model_name])
    cfg["name"] = model_name
    gen = get_generation_cfg(config)
    cfg.setdefault("max_retries", llm.get("max_retries", 3))
    cfg.setdefault("timeout", llm.get("timeout", 600))
    cfg.setdefault("temperature", gen["temperature"])
    if "max_tokens" not in cfg and "max_new_tokens" in cfg:
        cfg["max_tokens"] = cfg["max_new_tokens"]
    cfg.setdefault("max_tokens", llm.get("max_tokens", gen["max_tokens"]))
    cfg.setdefault("enable_thinking", gen["enable_thinking"])
    return cfg


def get_runtime_generation(config: dict[str, Any], model_name: str) -> dict[str, Any]:
    """Effective sampling for one model: pipeline defaults, then model overlay."""
    gen = get_generation_cfg(config)
    llm = config.get("llm", {})
    raw = llm.get(model_name) if isinstance(llm.get(model_name), dict) else {}
    out = dict(gen)
    for key in (
        "temperature",
        "enable_thinking",
        "max_tokens",
        "max_new_tokens",
        "repetition_penalty",
        "frequency_penalty",
        "presence_penalty",
        "top_p",
        "top_k",
    ):
        if key in raw and raw[key] is not None:
            out[key] = raw[key]
    if raw.get("force_temperature") and raw.get("temperature") is not None:
        out["temperature"] = float(raw["temperature"])
    out["temperature"] = float(out["temperature"])
    out["enable_thinking"] = bool(out["enable_thinking"])
    out["max_tokens"] = int(out.get("max_tokens") or out.get("max_new_tokens") or 16384)
    if out.get("max_new_tokens") is not None:
        out["max_tokens"] = min(int(out["max_tokens"]), int(out["max_new_tokens"]))
    if out.get("repetition_penalty") is not None:
        out["repetition_penalty"] = float(out["repetition_penalty"])
    if out.get("frequency_penalty") is not None:
        out["frequency_penalty"] = float(out["frequency_penalty"])
    if out.get("presence_penalty") is not None:
        out["presence_penalty"] = float(out["presence_penalty"])
    if out.get("top_p") is not None:
        out["top_p"] = float(out["top_p"])
    if out.get("top_k") is not None:
        out["top_k"] = int(out["top_k"])
    rp = out.get("repetition_penalty")
    out["repetition_penalty_local"] = float(rp) if rp is not None and float(rp) > 1.0 else None
    return out
