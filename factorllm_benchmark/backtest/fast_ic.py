"""Fast cross-sectional IC / RankIC calculation.

This module adopts the useful part of the reference Polars backtest: compute
daily correlations in one grouped pass when Polars is available, while keeping
a pandas fallback so backtest remains runnable without the optional dependency.
"""

from __future__ import annotations

import logging
from typing import Any, Dict

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _as_series(obj: Any, *, fallback_index: pd.Index | None = None) -> pd.Series:
    if isinstance(obj, pd.DataFrame):
        return obj.iloc[:, 0]
    if isinstance(obj, pd.Series):
        return obj
    if fallback_index is None:
        return pd.Series(obj)
    return pd.Series(obj, index=fallback_index)


def _prepare_signal_label(pred: Any, label: Any) -> pd.DataFrame:
    label_series = _as_series(label)
    pred_series = _as_series(pred, fallback_index=label_series.index)

    combined = pd.DataFrame({"pred": pred_series, "label": label_series})
    combined = combined.replace([np.inf, -np.inf], np.nan).dropna()
    if len(combined) == 0:
        return combined

    if not isinstance(combined.index, pd.MultiIndex):
        raise ValueError("IC input must be indexed by (datetime, instrument)")

    names = list(combined.index.names)
    if "datetime" not in names:
        names[0] = "datetime"
        combined.index = combined.index.set_names(names)
    return combined


def _series_metrics(daily_ic: pd.Series, daily_rank_ic: pd.Series) -> Dict[str, float]:
    daily_ic = pd.to_numeric(daily_ic, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    daily_rank_ic = (
        pd.to_numeric(daily_rank_ic, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    )

    metrics: Dict[str, float] = {}
    if len(daily_ic) > 0:
        ic = daily_ic.to_numpy(dtype=float)
        # Match pandas Series.std() used by Qlib SigAnaRecord (sample std, ddof=1).
        ic_std = float(np.nanstd(ic, ddof=1)) if len(ic) > 1 else 0.0
        metrics["IC"] = float(np.nanmean(ic))
        metrics["ICIR"] = float(metrics["IC"] / ic_std) if ic_std > 0 else 0.0
    if len(daily_rank_ic) > 0:
        ric = daily_rank_ic.to_numpy(dtype=float)
        ric_std = float(np.nanstd(ric, ddof=1)) if len(ric) > 1 else 0.0
        metrics["Rank IC"] = float(np.nanmean(ric))
        metrics["Rank ICIR"] = float(metrics["Rank IC"] / ric_std) if ric_std > 0 else 0.0
    return metrics


def _compute_with_polars(combined: pd.DataFrame, *, min_obs: int) -> Dict[str, float]:
    import polars as pl

    df = combined.reset_index()
    if "datetime" not in df.columns:
        df = df.rename(columns={df.columns[0]: "datetime"})

    pl_df = pl.from_pandas(df[["datetime", "pred", "label"]])
    daily = (
        pl_df.group_by("datetime", maintain_order=False)
        .agg(
            [
                pl.len().alias("__n"),
                pl.corr("pred", "label", method="pearson").alias("ic"),
                pl.corr("pred", "label", method="spearman").alias("rank_ic"),
            ]
        )
        .filter(pl.col("__n") >= min_obs)
    )
    if daily.height == 0:
        return {}

    daily_df = daily.to_pandas()
    return _series_metrics(daily_df["ic"], daily_df["rank_ic"])


def _compute_with_pandas(combined: pd.DataFrame, *, min_obs: int) -> Dict[str, float]:
    dt_level = "datetime" if "datetime" in combined.index.names else combined.index.names[0]
    counts = combined.groupby(level=dt_level)["pred"].count()
    valid_dates = counts[counts >= min_obs].index
    if len(valid_dates) == 0:
        return {}

    combined = combined[combined.index.get_level_values(dt_level).isin(valid_dates)].copy()
    daily_ic = combined.groupby(level=dt_level).apply(lambda g: g["pred"].corr(g["label"]))

    combined["__pred_rank"] = combined.groupby(level=dt_level)["pred"].rank()
    combined["__label_rank"] = combined.groupby(level=dt_level)["label"].rank()
    daily_rank_ic = combined.groupby(level=dt_level).apply(
        lambda g: g["__pred_rank"].corr(g["__label_rank"])
    )
    return _series_metrics(daily_ic, daily_rank_ic)


def compute_fast_ic(
    pred: Any,
    label: Any,
    *,
    min_obs: int = 5,
    prefer_polars: bool = True,
) -> Dict[str, float]:
    """Compute IC, ICIR, Rank IC and Rank ICIR from prediction and label.

    The Polars path is optional. If Polars is unavailable or hits a compute edge
    case, pandas is used as a deterministic fallback.
    """
    combined = _prepare_signal_label(pred, label)
    if len(combined) < min_obs:
        logger.warning("Not enough valid samples for IC computation")
        return {}

    if prefer_polars:
        try:
            return _compute_with_polars(combined, min_obs=min_obs)
        except ImportError:
            logger.debug("Polars not installed; using pandas IC calculation")
        except Exception as exc:  # noqa: BLE001
            logger.warning("Polars IC calculation failed; using pandas fallback: %s", exc)

    return _compute_with_pandas(combined, min_obs=min_obs)
