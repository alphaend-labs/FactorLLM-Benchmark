#!/usr/bin/env python3
# Adapted from QuantaAlpha (quantaalpha/backtest/custom_factor_calculator.py @ b7ceb27),
# https://github.com/QuantaAlpha/QuantaAlpha, MIT License. Modified by AlphaEnd Labs.
# See NOTICE and docs/CODE_PROVENANCE.md.
"""
Custom factor calculator: factor values for the Qlib backtest's custom factors.

1. Load precomputed values from cache (``cache_location`` result.h5, or the
   factor cache keyed by expression and kernel version)
2. Compute the rest with alpha-kernel (see ``kernel_factors``)
3. Align every factor to the Qlib stock-data index
"""

import hashlib
import json
import logging
import os
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Any

import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning, module="pandas")

logger = logging.getLogger(__name__)


def _default_cache_dir() -> Path:
    env = os.environ.get("FACTOR_CACHE_DIR")
    if env:
        return Path(env).expanduser()
    # Prefer project-root relative path (CWD-independent after migration)
    project_root = Path(__file__).resolve().parents[2]
    return project_root / "data" / "cache" / "factor_cache"


DEFAULT_CACHE_DIR = _default_cache_dir()


class CustomFactorCalculator:
    """
    Custom factor calculator backed by alpha-kernel, with a factor-value cache.
    """

    def __init__(
        self,
        data_df: Optional[pd.DataFrame] = None,
        cache_dir: Optional[Path] = None,
        config: Optional[Dict] = None,
    ):
        """
        Args:
            data_df: Stock data DataFrame (optional, lazy-loaded).
            cache_dir: Cache directory path (optional).
            config: backtest.yaml config: data window for the kernel and for lazy loading data.
        """
        self._raw_data_df = data_df
        self._data_prepared = False
        self._config = config
        self.cache_dir = cache_dir or DEFAULT_CACHE_DIR
        self._cache_identity: Optional[str] = None

        if data_df is not None and len(data_df) > 0:
            self._prepare_data()

    @property
    def data_df(self) -> pd.DataFrame:
        """Lazy-load stock data."""
        if not self._data_prepared:
            if self._raw_data_df is None or len(self._raw_data_df) == 0:
                if self._config is not None:
                    print(
                        "  Loading stock data (needed for expression-based factor computation)..."
                    )
                    self._raw_data_df = get_qlib_stock_data(self._config)
                else:
                    raise ValueError("No stock data provided and no config for loading")
            self._prepare_data()
        return self._raw_data_df

    def _prepare_data(self):
        """Prepare data and add common derived columns."""
        if self._data_prepared:
            return

        df = self._raw_data_df.copy()

        if "$return" not in df.columns:
            df["$return"] = df.groupby("instrument")["$close"].transform(
                lambda x: x / x.shift(1) - 1
            )

        if df.index.duplicated().any():
            dup_count = df.index.duplicated().sum()
            logger.warning(f"Data has {dup_count} duplicate index entries, deduplicated")
            df = df[~df.index.duplicated(keep="last")]

        self._raw_data_df = df
        self._data_prepared = True
        logger.debug(f"Data prepared: {len(df)} rows, cols: {list(df.columns)}")

    def _get_cache_key(self, expr: str) -> str:
        """MD5 of the expression plus what its values depend on.

        The kernel source profile, operator registry fingerprint and data window
        are part of the key, so values computed by an older kernel (or by the
        function library this benchmark used before) are never reused.
        """
        if self._cache_identity is None:
            from .kernel_factors import cache_identity

            self._cache_identity = json.dumps(cache_identity(self._config or {}), sort_keys=True)
        return hashlib.md5(f"{self._cache_identity}\n{expr}".encode()).hexdigest()

    def _load_from_cache(self, expr: str) -> Optional[pd.Series]:
        """Load factor values from cache."""
        cache_key = self._get_cache_key(expr)
        cache_file = self.cache_dir / f"{cache_key}.pkl"

        if cache_file.exists():
            try:
                result = pd.read_pickle(cache_file)
                return self._process_cached_result(result, cache_key)
            except Exception as e:
                logger.debug(f"Cache load failed [{cache_key}]: {e}")
                return None
        return None

    def _load_from_cache_location(self, cache_location: Dict) -> Optional[pd.Series]:
        """Load factor from path given in cache_location."""
        if not cache_location:
            return None

        result_h5_path = cache_location.get("result_h5_path", "")
        if not result_h5_path:
            return None

        h5_file = Path(result_h5_path)
        if not h5_file.exists():
            logger.debug(f"Cache file not found: {result_h5_path}")
            return None

        try:
            result = pd.read_hdf(str(h5_file))
            return self._process_cached_result(result, result_h5_path)
        except Exception as e:
            logger.debug(f"Load from cache_location failed [{result_h5_path}]: {e}")
            return None

    def _process_cached_result(self, result: Any, source: str) -> Optional[pd.Series]:
        """Normalize cached result format (does not touch self.data_df to avoid lazy load).

        Do NOT force MultiIndex level order here. Qlib ``D.features`` may return
        ``(instrument, datetime)`` while some caches store ``(datetime, instrument)``.
        Reordering is deferred to ``_validate_and_align_result`` against the live
        ``data_df`` index, otherwise cache hits get rejected with 0 intersection.
        """
        try:
            if isinstance(result, pd.DataFrame):
                if len(result.columns) == 1:
                    result = result.iloc[:, 0]
                elif "factor" in result.columns:
                    result = result["factor"]
                else:
                    result = result.iloc[:, 0]

            return result
        except Exception as e:
            logger.debug(f"Process cached result failed [{source}]: {e}")
            return None

    def _save_to_cache(self, expr: str, result: pd.Series):
        """Save factor values to cache."""
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            cache_key = self._get_cache_key(expr)
            cache_file = self.cache_dir / f"{cache_key}.pkl"
            # Write then rename: parallel backtests may read the same key.
            tmp = cache_file.with_name(f"{cache_file.name}.{os.getpid()}.tmp")
            result.to_pickle(tmp)
            os.replace(tmp, cache_file)
        except Exception as e:
            logger.warning(f"Save to cache failed: {e}")

    def calculate_factor(self, factor_name: str, factor_expression: str) -> Optional[pd.Series]:
        """Compute one factor with alpha-kernel; ``None`` (with a warning) if it fails."""
        from .kernel_factors import evaluate_expressions

        batch = evaluate_expressions([(factor_name, factor_expression)], self._config or {})
        if factor_name in batch.errors:
            logger.warning(
                f"Factor computation failed [{factor_name}]: {batch.errors[factor_name]}"
            )
            return None
        return batch.values[factor_name]

    def calculate_factors_batch(
        self, factors: List[Dict], use_cache: bool = True, skip_compute: bool = False
    ) -> pd.DataFrame:
        """
        Batch compute factors. Priority: 1) cache_location (result.h5),
        2) MD5 cache (factor_cache dir), 3) recompute from factor_expression
        (skipped when skip_compute=True). skip_compute=True skips cache misses.
        """
        import time as _time

        from .kernel_factors import evaluate_expressions

        results = {}
        success_count = 0
        fail_count = 0
        cache_hit_count = 0
        cache_location_hit_count = 0
        compute_count = 0
        failed_names = []
        total = len(factors)
        need_compute_factors = []
        target_index: Optional[pd.Index] = None

        def _target_index() -> pd.Index:
            nonlocal target_index
            if target_index is None:
                target_index = self.data_df.index
            return target_index

        # Pass 1: load from cache
        for i, factor_info in enumerate(factors):
            factor_name = factor_info.get("factor_name", "unknown")
            factor_expr = factor_info.get("factor_expression", "")
            cache_location = factor_info.get("cache_location")

            if not factor_expr:
                fail_count += 1
                failed_names.append(factor_name)
                continue

            result = None

            if use_cache and cache_location:
                h5_path = cache_location.get("result_h5_path", "")
                if h5_path:
                    result = self._load_from_cache_location(cache_location)
                    if result is not None:
                        result = self._validate_and_align_result(
                            result, factor_name, _target_index()
                        )
                        if result is not None:
                            cache_location_hit_count += 1
                            results[factor_name] = result
                            success_count += 1
                            print(f"  [{i + 1}/{total}] ✓ H5 cache: {factor_name}")
                            continue

            if use_cache:
                result = self._load_from_cache(factor_expr)
                if result is not None:
                    result = self._validate_and_align_result(result, factor_name, _target_index())
                    if result is not None:
                        cache_hit_count += 1
                        results[factor_name] = result
                        success_count += 1
                        print(f"  [{i + 1}/{total}] ✓ MD5 cache: {factor_name}")
                        continue

            need_compute_factors.append((i, factor_info))
            print(f"  [{i + 1}/{total}] ⏳ Pending: {factor_name}")

        # Pass 2: compute uncached factors
        if need_compute_factors:
            if skip_compute:
                skipped_count = len(need_compute_factors)
                skipped_names = [f.get("factor_name", "unknown") for _, f in need_compute_factors]
                print(f"  Skipping {skipped_count} uncached factors (skip_compute=True)")
                if skipped_names:
                    print(f"  Skipped: {', '.join(skipped_names)}")
            else:
                print(f"  Computing {len(need_compute_factors)} factors with alpha-kernel...")
                t0 = _time.time()
                # One kernel batch for the primary expressions, then one for the
                # fallbacks of the factors whose primary expression failed.
                pending = [f for _, f in need_compute_factors]
                used_expression: Dict[str, str] = {}
                last_error: Dict[str, str] = {}
                for attempt in ("factor_expression", "fallback_expression"):
                    todo = []
                    for factor_info in pending:
                        name = factor_info.get("factor_name", "unknown")
                        expr = factor_info.get(attempt, "")
                        if name in results or not expr:
                            continue
                        if attempt == "fallback_expression" and expr == factor_info.get(
                            "factor_expression"
                        ):
                            continue
                        todo.append((name, expr))
                    if not todo:
                        continue
                    batch = evaluate_expressions(todo, self._config or {})
                    for name, expr in todo:
                        series = batch.values.get(name)
                        if series is not None and not series.isna().all():
                            results[name] = series
                            used_expression[name] = expr
                            if attempt == "fallback_expression":
                                print(f"  ↻ fallback: {name}")
                        else:
                            last_error[name] = batch.errors.get(name, "all values missing")

                elapsed = _time.time() - t0
                for factor_info in pending:
                    name = factor_info.get("factor_name", "unknown")
                    if name in used_expression:
                        success_count += 1
                        compute_count += 1
                        print(f"  ✓ {name}")
                        if use_cache:
                            self._save_to_cache(used_expression[name], results[name])
                    else:
                        fail_count += 1
                        failed_names.append(name)
                        print(f"  ✗ Failed: {name}: {last_error.get(name, 'no expression')[:200]}")
                print(f"  Kernel batch done in {elapsed:.1f}s")

        print(
            f"Factor load done: success {success_count}, failed {fail_count} | "
            f"H5 cache {cache_location_hit_count}, MD5 cache {cache_hit_count}, computed {compute_count}"
        )
        if failed_names:
            print(f"  Failed: {', '.join(failed_names)}")

        if not results:
            return pd.DataFrame()

        # Align results to common index
        aligned_results = {}
        reference_index = _target_index()

        for name, series in results.items():
            validated = self._validate_and_align_result(series, name, reference_index)
            if validated is not None:
                aligned_results[name] = validated

        if aligned_results:
            result_df = pd.DataFrame(aligned_results)
            logger.debug(f"  Result DataFrame: {result_df.shape}")
            return result_df

        return pd.DataFrame()

    @staticmethod
    def _reorder_multiindex_to_match(result: pd.Series, target_idx: pd.Index) -> pd.Series:
        """Reorder MultiIndex levels so names/order match ``target_idx`` when possible."""
        if not isinstance(result.index, pd.MultiIndex) or not isinstance(target_idx, pd.MultiIndex):
            return result

        src_names = list(result.index.names)
        tgt_names = list(target_idx.names)
        if src_names == tgt_names:
            return result

        # Named levels: permute by name when both sides use the same name set.
        if (
            None not in src_names
            and None not in tgt_names
            and set(src_names) == set(tgt_names)
            and len(src_names) == len(tgt_names)
        ):
            return result.reorder_levels(tgt_names).sort_index()

        # Unnamed / mismatched names but same depth: try level swap for 2-level indexes.
        if result.index.nlevels == 2 and target_idx.nlevels == 2:
            swapped = result.swaplevel().sort_index()
            # Prefer the orientation with larger intersection against target.
            if len(swapped.index.intersection(target_idx)) > len(
                result.index.intersection(target_idx)
            ):
                swapped.index = swapped.index.set_names(tgt_names)
                return swapped

        return result

    def _validate_and_align_result(
        self, result: pd.Series, factor_name: str, reference_index: Optional[pd.Index] = None
    ) -> Optional[pd.Series]:
        """Validate and align cached result index to the live data index."""
        if result is None:
            return None

        target_idx = reference_index
        if target_idx is None:
            try:
                target_idx = self.data_df.index
            except Exception:
                return result if len(result) > 0 and not result.isna().all() else None

        # Align index (duplicate-safe)
        if not result.index.equals(target_idx):
            try:
                if result.index.duplicated().any():
                    result = result[~result.index.duplicated(keep="last")]
                if target_idx.duplicated().any():
                    target_idx = target_idx[~target_idx.duplicated(keep="last")]

                result = self._reorder_multiindex_to_match(result, target_idx)

                common_idx = result.index.intersection(target_idx)
                if len(common_idx) > len(target_idx) * 0.5:
                    result = result.reindex(target_idx)
                    logger.debug(
                        f"    Index align [{factor_name}]: common {len(common_idx)}, target {len(target_idx)}"
                    )
                else:
                    logger.warning(
                        f"    Cache index match rate too low "
                        f"({len(common_idx)}/{len(target_idx)}) [{factor_name}], will recompute"
                    )
                    return None
            except Exception as e:
                logger.warning(f"    Index align failed [{factor_name}]: {e}, will recompute")
                return None

        # Validate data
        if result is None or len(result) == 0 or result.isna().all():
            return None

        return result


def get_qlib_stock_data(config: Dict) -> pd.DataFrame:
    """Load stock data from Qlib."""
    import qlib
    from qlib.data import D

    data_config = config.get("data", {})

    # Prefer QLIB_DATA_DIR env (aligned with runner.py)
    provider_uri = (
        os.environ.get("QLIB_DATA_DIR")
        or os.environ.get("QLIB_PROVIDER_URI")
        or data_config.get("provider_uri", os.path.expanduser("~/.qlib/qlib_data/cn_data"))
    )
    provider_uri = os.path.expanduser(provider_uri)
    region = data_config.get("region", "cn")

    try:
        qlib.init(provider_uri=provider_uri, region=region, skip_if_reg=True)
    except Exception:
        pass  # Already initialized

    start_time = data_config.get("start_time", "2016-01-01")
    end_time = data_config.get("end_time", "2025-12-26")
    market = data_config.get("market", "csi300")

    stock_list = D.instruments(market)

    fields = ["$open", "$high", "$low", "$close", "$volume", "$vwap"]
    df = D.features(stock_list, fields, start_time=start_time, end_time=end_time, freq="day")

    df.columns = fields

    logger.debug(f"Loaded stock data: {len(df)} rows")

    return df
