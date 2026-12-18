"""JSON/CSV detail persistence (no Excel for stage outputs)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable

import pandas as pd


def save_records_json(df: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    records = df.to_dict(orient="records")
    path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")


def load_records_json(path: str | Path) -> pd.DataFrame | None:
    path = Path(path)
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if not data:
        return pd.DataFrame()
    return pd.DataFrame(data)


def save_csv(df: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def other_models(
    df: pd.DataFrame,
    models: list[str],
    per_model_cols: Callable[[str], list[str]],
) -> list[str]:
    """Models other than ``models`` that already have columns in ``df``.

    Column names come from ``per_model_cols``, so a placeholder name turns them
    into patterns that recover the model name from any matching column.
    """
    marker = "\x00"
    patterns = []
    for template in per_model_cols(marker):
        if marker not in template:
            continue
        head, _, tail = template.partition(marker)
        if not head and not tail:
            continue  # a bare model name would match every column
        patterns.append(re.compile(re.escape(head) + "(.+)" + re.escape(tail) + "$"))
    found: list[str] = []
    for c in map(str, df.columns):
        for pat in patterns:
            m = pat.match(c)
            if m and m.group(1) not in models and m.group(1) not in found:
                found.append(m.group(1))
    return found


def filter_columns(
    df: pd.DataFrame,
    models: list[str],
    base_cols: list[str],
    per_model_cols: Callable[[str], list[str]],
) -> pd.DataFrame:
    """Keep the base columns and the per-model columns.

    Columns of models outside ``models`` are kept too: a resumed run that adds
    one model to an experiment must not drop the models already in its files.
    """
    keep: list[str] = []
    for c in base_cols:
        if c in df.columns:
            keep.append(c)
    for m in [*models, *other_models(df, models, per_model_cols)]:
        for c in per_model_cols(m):
            if c in df.columns and c not in keep:
                keep.append(c)
    return df[keep].copy()
