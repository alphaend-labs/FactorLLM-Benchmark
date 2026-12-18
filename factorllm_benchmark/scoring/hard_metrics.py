"""Hard-stage score helpers (presentation / aggregation)."""

from __future__ import annotations

from typing import Any

import pandas as pd

from ..data.hard import has_answer, is_error_answer
from ..utils.io import is_filled

# Completeness is persisted and reported directly on a 0–100 scale.
COMPLETENESS_MAX_SCORE = 100


def completeness_to_pct(score: float, *, max_score: float = COMPLETENESS_MAX_SCORE) -> float:
    """Return a completeness score as a percentage."""
    if max_score <= 0:
        return 0.0
    return float(score) / max_score * 100.0


def judge_score_summary(df: pd.DataFrame, score_col: str, answer_col: str) -> dict[str, Any]:
    """Aggregate a judge stage over every row of its result file.

    Only answered rows with a valid judge score count. Rows whose stage1
    answer is a recorded failure (``answer_errors``) or whose judge call
    failed (``judge_errors``, stored as ``-1``) are reported but not scored;
    resuming the stage reruns them.
    """
    answers = df[answer_col] if answer_col in df.columns else pd.Series(index=df.index)
    scores = df[score_col] if score_col in df.columns else pd.Series(index=df.index)
    answered = answers.map(has_answer)
    numeric = pd.to_numeric(scores, errors="coerce")
    valid = answered & numeric.notna() & (numeric >= 0)
    n_scored = int(valid.sum())
    score_sum = float(numeric[valid].sum())
    return {
        "scored": n_scored,
        "score_sum": score_sum,
        "avg_score": round(score_sum / n_scored, 2) if n_scored else 0.0,
        "answered": int(answered.sum()),
        "answer_errors": int(answers.map(is_error_answer).sum()),
        "judge_errors": int((answered & (numeric == -1)).sum()),
        "pending": int((answered & ~valid & ~(numeric == -1)).sum()),
        "unanswered": int((~answers.map(is_filled)).sum()),
    }


def unscored_note(totals: dict[str, Any]) -> str:
    """Console hint for rows a resumed run would still have to score."""
    parts = []
    if totals.get("answer_errors"):
        parts.append(f"答案出错 {totals['answer_errors']} 题，需续跑 stage1")
    if totals.get("judge_errors"):
        parts.append(f"评审出错 {totals['judge_errors']} 题")
    if totals.get("pending"):
        parts.append(f"未评 {totals['pending']} 题")
    return f"；未计分：{'，'.join(parts)}" if parts else ""
