"""Hard benchmark data loading — row count follows the data file, not hardcoded."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..utils.io import is_filled
from .schema import COL_QUERY, COL_SAMPLE_ID, cell_str, drop_empty_query_rows, load_table

SHEET_NAME = "Sheet1"
COL_KEY_POINTS = "key_point_of_answer"
COL_EXPR_I = "expression_i_qlib"
COL_EXPR_J = "expression_j_qlib"
COL_HARD_QUESTION = "hard_question_index"


def answer_col(model_name: str) -> str:
    return f"answer_of_{model_name}"


def load_hard_benchmark(path: str | Path) -> pd.DataFrame:
    df = load_table(path, SHEET_NAME)
    if COL_QUERY not in df.columns:
        if "Query" in df.columns:
            df = df.rename(columns={"Query": COL_QUERY})
        else:
            raise ValueError(f"Hard 题库缺少列: {COL_QUERY}")

    df = drop_empty_query_rows(df, COL_QUERY)
    df[COL_QUERY] = df[COL_QUERY].map(cell_str)
    if COL_SAMPLE_ID not in df.columns:
        if "segment_id" in df.columns:
            df[COL_SAMPLE_ID] = df["segment_id"].map(cell_str)
        else:
            df[COL_SAMPLE_ID] = [f"hard_{i + 1}" for i in range(len(df))]
    else:
        empty = ~df[COL_SAMPLE_ID].map(is_filled)
        if empty.any() and "segment_id" in df.columns:
            df.loc[empty, COL_SAMPLE_ID] = df.loc[empty, "segment_id"].map(cell_str)
        still_empty = ~df[COL_SAMPLE_ID].map(is_filled)
        df.loc[still_empty, COL_SAMPLE_ID] = [f"hard_{i + 1}" for i in df.loc[still_empty].index]
    if COL_KEY_POINTS in df.columns:
        df[COL_KEY_POINTS] = df[COL_KEY_POINTS].map(cell_str)
    for col in (COL_EXPR_I, COL_EXPR_J):
        if col in df.columns:
            df[col] = df[col].map(cell_str)
    return ensure_hard_question_index(df)


def ensure_hard_question_index(df: pd.DataFrame) -> pd.DataFrame:
    """Add the stable 1-based Hard question number to a result table."""
    out = df.copy()
    if COL_HARD_QUESTION not in out.columns:
        out.insert(0, COL_HARD_QUESTION, range(1, len(out) + 1))
    return out


def ensure_hard_answer_columns(df: pd.DataFrame, model_names: list[str]) -> pd.DataFrame:
    out = df.copy()
    for model in model_names:
        col = answer_col(model)
        if col not in out.columns:
            out[col] = None
    return out


ERROR_PREFIX = "[ERROR]"


def is_error_answer(value) -> bool:
    """A stage1 answer that records a failed model call instead of a reply."""
    return is_filled(value) and str(value).startswith(ERROR_PREFIX)


def has_answer(value) -> bool:
    """A real model reply: filled and not a recorded failure."""
    return is_filled(value) and not is_error_answer(value)


def hard_answer_done(df: pd.DataFrame, idx: int, model_name: str) -> bool:
    """Failed calls are not done: a resumed stage1 asks the model again."""
    return has_answer(df.at[idx, answer_col(model_name)])
