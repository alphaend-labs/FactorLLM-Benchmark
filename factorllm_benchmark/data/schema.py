"""Shared helpers for loading and normalizing Easy / Medium / Hard benchmark rows."""

from __future__ import annotations

from typing import Any

import pandas as pd

from ..utils.io import is_filled, load_excel, load_jsonl, list_excel_sheets

COL_SAMPLE_ID = "sample_id"
COL_QUERY = "query"
COL_REFERENCE = "reference_expression"
COL_ORIGINAL = "original_expression"
COL_FACTOR_LIBRARY = "factor_library"
COL_FACTOR_ID = "factor_id"


def cell_str(val: Any) -> str:
    if not is_filled(val):
        return ""
    return str(val).strip()


def pick_sheet(path, preferred: str | None, fallback_first_data: bool = True) -> str:
    sheets = list_excel_sheets(path)
    if preferred and preferred in sheets:
        return preferred
    if fallback_first_data:
        for name in sheets:
            lowered = name.lower()
            if lowered.startswith("readme") or lowered in {
                "audit",
                "source_lineage",
                "native_provenance",
            }:
                continue
            return name
    if not sheets:
        raise ValueError(f"Excel 无可用 sheet: {path}")
    return sheets[0]


def load_table(path, preferred_sheet: str | None = None) -> pd.DataFrame:
    """Load a benchmark file: JSON Lines (``.jsonl``), or an Excel workbook sheet."""
    if str(path).endswith(".jsonl"):
        return load_jsonl(path)
    sheet = pick_sheet(path, preferred_sheet)
    return load_excel(path, sheet_name=sheet)


def ensure_sample_ids(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    out = df.copy()
    if COL_SAMPLE_ID not in out.columns:
        out[COL_SAMPLE_ID] = [f"{prefix}_{i + 1}" for i in range(len(out))]
        return out
    ids: list[str] = []
    for i, val in enumerate(out[COL_SAMPLE_ID].tolist()):
        text = cell_str(val)
        ids.append(text if text else f"{prefix}_{i + 1}")
    out[COL_SAMPLE_ID] = ids
    return out


def drop_empty_query_rows(df: pd.DataFrame, query_col: str = COL_QUERY) -> pd.DataFrame:
    if query_col not in df.columns:
        raise ValueError(f"缺少列: {query_col}")
    mask = df[query_col].map(is_filled)
    return df.loc[mask].copy().reset_index(drop=True)
