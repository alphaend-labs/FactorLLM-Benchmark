"""Medium benchmark data loading / result writing."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..utils.io import is_filled
from .schema import (
    COL_FACTOR_ID,
    COL_FACTOR_LIBRARY,
    COL_ORIGINAL,
    COL_QUERY,
    COL_REFERENCE,
    cell_str,
    drop_empty_query_rows,
    ensure_sample_ids,
    load_table,
)

SHEET_NAME = "Medium_QA"


def output_col(model_name: str) -> str:
    return f"{model_name}_测试结果字段"


def score_col(model_name: str) -> str:
    return f"{model_name}_本题测试分数"


def token_col(model_name: str) -> str:
    return f"{model_name}_total_tokens"


def load_medium_benchmark(path: str | Path) -> pd.DataFrame:
    df = load_table(path, SHEET_NAME)
    if "Query" in df.columns and "query" not in df.columns:
        df = df.rename(columns={"Query": COL_QUERY})
    if COL_REFERENCE not in df.columns:
        if "answer" in df.columns:
            df[COL_REFERENCE] = df["answer"]
        else:
            raise ValueError("Medium 题库缺少列: answer")

    if COL_QUERY not in df.columns:
        raise ValueError("Medium 题库缺少列: query")

    df = drop_empty_query_rows(df)
    filled = df[COL_REFERENCE].map(is_filled)
    df = df.loc[filled].copy().reset_index(drop=True)
    df = ensure_sample_ids(df, "medium")
    df[COL_QUERY] = df[COL_QUERY].map(cell_str)
    df[COL_REFERENCE] = df[COL_REFERENCE].map(cell_str)
    if COL_ORIGINAL not in df.columns:
        src = df["source_expressions"] if "source_expressions" in df.columns else ""
        df[COL_ORIGINAL] = src.map(cell_str) if not isinstance(src, str) else ""
    if COL_FACTOR_LIBRARY not in df.columns:
        df[COL_FACTOR_LIBRARY] = ""
    if COL_FACTOR_ID not in df.columns:
        if "target_factor_ids" in df.columns:
            df[COL_FACTOR_ID] = df["target_factor_ids"].map(cell_str)
        else:
            df[COL_FACTOR_ID] = ""
    df["_row_id"] = range(len(df))
    return df.reset_index(drop=True)
