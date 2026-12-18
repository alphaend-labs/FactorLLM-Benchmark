#!/usr/bin/env python3
"""Download Qlib CSI300 cn_data into .qlib/qlib_data/cn_data.

Dataset: https://huggingface.co/datasets/QuantaAlpha/qlib_csi300
File:    cn_data.zip  (A-share Qlib dump, roughly 2016–2025, adjusted prices)

Examples:
  python scripts/download_qlib_data.py
  HF_ENDPOINT=https://hf-mirror.com python scripts/download_qlib_data.py
  python scripts/download_qlib_data.py --force
  python scripts/download_qlib_data.py --source-url /path/to/cn_data.zip
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TARGET = ROOT / ".qlib" / "qlib_data" / "cn_data"

HF_REPO_ID = "QuantaAlpha/qlib_csi300"
HF_FILENAME = "cn_data.zip"

# Direct file URLs (used when huggingface_hub is unavailable).
HF_RESOLVE_URLS = (
    "https://huggingface.co/datasets/QuantaAlpha/qlib_csi300/resolve/main/cn_data.zip",
    "https://hf-mirror.com/datasets/QuantaAlpha/qlib_csi300/resolve/main/cn_data.zip",
)


def looks_like_cn_data(path: Path) -> bool:
    """Heuristic: calendars + features (or instruments) present."""
    try:
        if not path.is_dir():
            return False
        has_cal = (path / "calendars").is_dir() or any(path.glob("calendars*"))
        has_feat = (path / "features").is_dir()
        has_inst = (path / "instruments").is_dir()
        return bool(has_cal and (has_feat or has_inst))
    except OSError:
        return False


def _download_file(url: str, dest: Path, *, timeout: int = 180) -> None:
    import requests
    from tqdm import tqdm

    with requests.get(url, stream=True, timeout=timeout) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("Content-Length", 0))
        with (
            dest.open("wb") as fp,
            tqdm(
                total=total or None,
                unit="B",
                unit_scale=True,
                desc=dest.name,
            ) as bar,
        ):
            for chunk in resp.iter_content(chunk_size=1024 * 256):
                if not chunk:
                    continue
                fp.write(chunk)
                bar.update(len(chunk))


def _fetch_local_or_url(source: str, dest: Path, *, timeout: int) -> None:
    if source.startswith("file://"):
        shutil.copy2(Path(source.removeprefix("file://")).expanduser(), dest)
        return
    local_path = Path(source).expanduser()
    if local_path.is_file():
        shutil.copy2(local_path, dest)
        return
    _download_file(source, dest, timeout=timeout)


def _safe_extract_zip(zip_path: Path, dest_dir: Path) -> None:
    dest_dir = dest_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            member_path = (dest_dir / member.filename).resolve()
            if not str(member_path).startswith(str(dest_dir)):
                raise RuntimeError(f"Unsafe zip member path: {member.filename}")
        zf.extractall(dest_dir)


def _copy_tree_contents(src: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        target = dest / item.name
        if item.is_dir():
            shutil.copytree(item, target)
        else:
            shutil.copy2(item, target)


def _normalize_extracted_cn_data(extract_dir: Path, target_dir: Path) -> None:
    """Place extracted dump into Qlib's standard cn_data layout."""
    if target_dir.exists():
        shutil.rmtree(target_dir, ignore_errors=True)
    target_dir.mkdir(parents=True, exist_ok=True)

    standard_candidates = [
        p
        for p in [extract_dir, *extract_dir.rglob("*")]
        if p.is_dir()
        and (p / "calendars").is_dir()
        and (p / "features").is_dir()
        and (p / "instruments").is_dir()
    ]
    if not standard_candidates:
        raise RuntimeError(
            "解压后未找到标准 Qlib 目录（需要 calendars/ + features/ + instruments/）"
        )
    _copy_tree_contents(standard_candidates[0], target_dir)


def _download_via_huggingface_hub(dest_zip: Path) -> Path:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("缺少 huggingface_hub。请先: pip install huggingface_hub") from exc

    endpoint = os.environ.get("HF_ENDPOINT", "").strip()
    if endpoint:
        print(f"  HF_ENDPOINT={endpoint}")

    path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=HF_FILENAME,
        repo_type="dataset",
    )
    downloaded = Path(path)
    dest_zip.parent.mkdir(parents=True, exist_ok=True)
    if downloaded.resolve() != dest_zip.resolve():
        shutil.copy2(downloaded, dest_zip)
    return dest_zip


def _download_zip(target_zip: Path, *, source_url: str | None, timeout: int) -> Path:
    if source_url:
        print(f"  使用指定源: {source_url}")
        _fetch_local_or_url(source_url, target_zip, timeout=timeout)
        return target_zip

    # Prefer huggingface_hub (respects HF_ENDPOINT / hf-mirror).
    try:
        print(f"  尝试 huggingface_hub: {HF_REPO_ID}/{HF_FILENAME}")
        return _download_via_huggingface_hub(target_zip)
    except Exception as exc:  # noqa: BLE001
        print(f"  [跳过] huggingface_hub: {exc}")

    errors: list[str] = []
    for url in HF_RESOLVE_URLS:
        print(f"  尝试直链: {url}")
        try:
            _download_file(url, target_zip, timeout=timeout)
            return target_zip
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{url} -> {exc}")
            print(f"  [跳过] {exc}")
            if target_zip.exists():
                target_zip.unlink(missing_ok=True)

    raise RuntimeError(
        "cn_data.zip 下载失败。最后错误:\n  - "
        + "\n  - ".join(errors[-3:])
        + "\n建议: pip install huggingface_hub && "
        "HF_ENDPOINT=https://hf-mirror.com python scripts/download_qlib_data.py\n"
        "或手动下载后: python scripts/download_qlib_data.py --source-url /path/to/cn_data.zip"
    )


def download_via_quantaalpha(
    target_dir: Path,
    *,
    source_url: str | None = None,
    timeout: int = 180,
) -> Path:
    target_dir = target_dir.expanduser().resolve()
    target_dir.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="qlib_qa_") as tmp:
        tmp_dir = Path(tmp)
        zip_path = tmp_dir / HF_FILENAME
        _download_zip(zip_path, source_url=source_url, timeout=timeout)

        extract_dir = tmp_dir / "extract"
        extract_dir.mkdir()
        print(f"  解压: {zip_path.name}")
        _safe_extract_zip(zip_path, extract_dir)
        _normalize_extracted_cn_data(extract_dir, target_dir)

    if not looks_like_cn_data(target_dir):
        raise RuntimeError("解压后目录结构异常（缺少 calendars/features/instruments）")
    print(f"[ok] {target_dir}")
    return target_dir


def download_cn_data(
    target_dir: Path,
    *,
    source_url: str | None = None,
    exists_skip: bool = True,
    timeout: int = 180,
) -> Path:
    target_dir = target_dir.expanduser().resolve()
    target_dir.parent.mkdir(parents=True, exist_ok=True)

    if exists_skip and looks_like_cn_data(target_dir):
        print(f"[skip] Qlib 数据已存在: {target_dir}")
        return target_dir

    print("[download] qlib_csi300 / cn_data.zip")
    print(f"  目标目录: {target_dir}")
    return download_via_quantaalpha(target_dir, source_url=source_url, timeout=timeout)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="下载 Qlib cn_data（HuggingFace QuantaAlpha/qlib_csi300）"
    )
    parser.add_argument(
        "--target-dir",
        type=Path,
        default=DEFAULT_TARGET,
        help=f"解压目录（默认 {DEFAULT_TARGET}）",
    )
    parser.add_argument(
        "--source-url",
        default=None,
        help="覆盖下载 URL，或传入本地 cn_data.zip 路径",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=180,
        help="单次 HTTP 读超时秒数（默认 180）",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="即使目标目录已有数据也重新下载",
    )
    args = parser.parse_args()
    # tempfile / HF hub caches → shared tmp (not root `/`).
    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from factorllm_benchmark.utils.config import ensure_offroot_runtime_caches

    ensure_offroot_runtime_caches()
    try:
        download_cn_data(
            args.target_dir,
            source_url=args.source_url,
            exists_skip=not args.force,
            timeout=args.timeout,
        )
    except KeyboardInterrupt:
        print("\n[abort] 已中断", file=sys.stderr)
        return 130
    except Exception as exc:  # noqa: BLE001
        print(f"[fail] {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
