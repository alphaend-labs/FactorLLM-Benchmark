"""Easy benchmark data loading / result writing."""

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

SHEET_NAME = "Simple_QA"


def output_col(model_name: str) -> str:
    return f"{model_name}_测试结果字段"


def score_col(model_name: str) -> str:
    return f"{model_name}_本题测试分数"


def token_col(model_name: str) -> str:
    return f"{model_name}_total_tokens"


def load_easy_benchmark(path: str | Path) -> pd.DataFrame:
    df = load_table(path, SHEET_NAME)
    if "Query" in df.columns and "query" not in df.columns:
        df = df.rename(columns={"Query": COL_QUERY})
    if COL_REFERENCE not in df.columns:
        if "answer" in df.columns:
            df[COL_REFERENCE] = df["answer"]
        elif "reference answer" in df.columns:
            df[COL_REFERENCE] = df["reference answer"]
        elif "qlib_expression" in df.columns:
            df[COL_REFERENCE] = df["qlib_expression"]
        else:
            raise ValueError("Easy 题库缺少列: answer / reference_expression")

    df = drop_empty_query_rows(df)
    if COL_QUERY not in df.columns:
        raise ValueError("Easy 题库缺少列: query")
    filled = df[COL_REFERENCE].map(is_filled)
    df = df.loc[filled].copy().reset_index(drop=True)
    df = ensure_sample_ids(df, "easy")
    df[COL_QUERY] = df[COL_QUERY].map(cell_str)
    df[COL_REFERENCE] = df[COL_REFERENCE].map(cell_str)
    if COL_ORIGINAL not in df.columns and "original_expression" in df.columns:
        df[COL_ORIGINAL] = df["original_expression"].map(cell_str)
    elif COL_ORIGINAL not in df.columns:
        df[COL_ORIGINAL] = ""
    if COL_FACTOR_LIBRARY not in df.columns:
        df[COL_FACTOR_LIBRARY] = ""
    if COL_FACTOR_ID not in df.columns:
        df[COL_FACTOR_ID] = ""
    df["_row_id"] = range(len(df))
    return df.reset_index(drop=True)
