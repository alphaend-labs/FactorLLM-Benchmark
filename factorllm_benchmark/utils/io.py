"""Excel / JSONL / DataFrame IO helpers."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def ensure_parent(path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def load_excel(path: str | Path, sheet_name: str | int | None = None) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"文件不存在: {p}")
    kwargs: dict = {}
    if sheet_name is not None:
        kwargs["sheet_name"] = sheet_name
    df = pd.read_excel(p, **kwargs)
    if isinstance(df, dict):
        raise ValueError(f"load_excel 需要单一 sheet，收到 {list(df)}")
    logger.info(
        "已加载 %s%s: %d 行, %d 列",
        p.name,
        f"[{sheet_name}]" if sheet_name is not None else "",
        len(df),
        len(df.columns),
    )
    return df


def load_jsonl(path: str | Path) -> pd.DataFrame:
    """Read a JSON Lines file, one record per line; null fields become NaN as in Excel."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"文件不存在: {p}")
    with p.open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    df = pd.DataFrame.from_records(records)
    df = df.astype(object).where(df.notna(), np.nan).infer_objects()
    logger.info("已加载 %s: %d 行, %d 列", p.name, len(df), len(df.columns))
    return df


def list_excel_sheets(path: str | Path) -> list[str]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"文件不存在: {p}")
    return list(pd.ExcelFile(p).sheet_names)


def is_filled(val) -> bool:
    if val is None:
        return False
    if isinstance(val, float) and pd.isna(val):
        return False
    text = str(val).strip()
    return bool(text) and text.lower() != "nan"
