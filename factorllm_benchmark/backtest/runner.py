#!/usr/bin/env python3
# Adapted from QuantaAlpha (quantaalpha/backtest/runner.py @ b7ceb27),
# https://github.com/QuantaAlpha/QuantaAlpha, MIT License. Modified by AlphaEnd Labs.
# See NOTICE and docs/CODE_PROVENANCE.md.
"""
Backtest runner using Qlib: load factors (official/custom), compute custom factor values, train, backtest, evaluate.
Modes: official (Qlib DataLoader) or custom (alpha-kernel, see kernel_factors.py).
Standalone Qlib backtest pipeline for benchmark-derived factor expressions.
"""

import json
import logging
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml

from .kernel_factors import provider_uri_from_config

logger = logging.getLogger(__name__)


def select_dates(frame: pd.DataFrame, selector) -> pd.DataFrame:
    """Rows of ``frame`` whose datetime falls in ``selector`` (inclusive).

    ``selector`` is what ``DatasetH.prepare`` passes for a segment: the
    segment's ``[start, end]`` as written in backtest.yaml (a list), a tuple,
    or a slice; ``None`` at either end leaves that side open. Anything else
    is a bug in the caller, so it raises instead of returning every row: a
    handler that ignored the segment would train and score on the test
    period.
    """
    if isinstance(selector, slice):
        start, end = selector.start, selector.stop
    elif isinstance(selector, (list, tuple)) and len(selector) == 2:
        start, end = selector
    else:
        raise TypeError(f"Unsupported segment selector: {selector!r}")
    try:
        dates = frame.index.get_level_values("datetime")
    except KeyError:
        dates = frame.index.get_level_values(0)
    mask = np.ones(len(frame), dtype=bool)
    if start is not None:
        mask &= dates >= pd.Timestamp(start)
    if end is not None:
        mask &= dates <= pd.Timestamp(end)
    return frame.loc[mask]


class BacktestRunner:
    """Backtest executor."""

    def __init__(self, config_path: str, output_dir: str | Path | None = None):
        self.config_path = Path(config_path)
        self.config = self._load_config()
        if output_dir is not None:
            out = Path(output_dir).expanduser().resolve()
            out.mkdir(parents=True, exist_ok=True)
            self.config.setdefault("experiment", {})["output_dir"] = str(out)
        self._qlib_initialized = False

    def _project_root(self) -> Path:
        # factorllm_benchmark/backtest/runner.py -> project root
        return Path(__file__).resolve().parents[2]

    def _resolve_path(self, value: Optional[str], root: Path) -> Optional[str]:
        """Resolve relative paths against project root (migration-safe, CWD-independent)."""
        if not value or not isinstance(value, str):
            return value
        # Keep ~ and env-based paths for expanduser later
        if value.startswith("~") or value.startswith("$"):
            return value
        p = Path(value)
        if p.is_absolute():
            return str(p)
        return str((root / p).resolve())

    def _load_config(self) -> Dict:
        with open(self.config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f) or {}
        root = self._project_root()
        # Relative dirs in backtest.yaml must not depend on process CWD
        experiment = config.setdefault("experiment", {})
        if "output_dir" in experiment:
            experiment["output_dir"] = self._resolve_path(experiment.get("output_dir"), root)

        data = config.setdefault("data", {})
        # provider_uri may be ~/.qlib/...; only absolutize non-home relative paths
        provider = data.get("provider_uri")
        if (
            provider
            and isinstance(provider, str)
            and not provider.startswith("~")
            and not provider.startswith("$")
        ):
            data["provider_uri"] = self._resolve_path(provider, root)

        llm = config.setdefault("llm", {})
        if "cache_dir" in llm:
            llm["cache_dir"] = self._resolve_path(llm.get("cache_dir"), root)

        factor_calc = config.setdefault("factor_calculation", {})
        if "output_dir" in factor_calc:
            factor_calc["output_dir"] = self._resolve_path(factor_calc.get("output_dir"), root)
        if factor_calc.get("data_file"):
            factor_calc["data_file"] = self._resolve_path(factor_calc.get("data_file"), root)

        logger.info(f"Loaded config: {self.config_path}")
        return config

    def _init_qlib(self):
        if self._qlib_initialized:
            return
        calendar = Path(provider_uri_from_config(self.config)) / "calendars" / "day.txt"
        if not calendar.is_file():
            raise FileNotFoundError(
                f"No Qlib daily data at {calendar.parent.parent}. Set QLIB_DATA_DIR in .env "
                "or download the data with scripts/download_qlib_data.py."
            )
        self._qlib_init_session()
        self._qlib_initialized = True
        self._adapt_config_to_available_data()

    def _qlib_init_session(self) -> None:
        """``qlib.init`` with this run's provider and MLflow recorder.

        Also called after alpha-kernel computes factors: the kernel runs its own
        ``qlib.init``, which drops the recorder settings below.
        """
        import qlib

        provider_uri = provider_uri_from_config(self.config)
        region = self.config["data"].get("region", "cn")
        # Qlib's workflow recorder uses MLflow. MLflow 3.x blocks file stores
        # unless this opt-in is set, while Qlib still defaults to a local
        # file-backed recorder. Keep the recorder under the current experiment
        # artifacts instead of the project-level ./mlruns.
        os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
        mlflow_dir = (
            Path(self.config["experiment"].get("output_dir", "outputs/backtest")) / "mlruns"
        )
        mlflow_dir.mkdir(parents=True, exist_ok=True)
        exp_manager = {
            "class": "MLflowExpManager",
            "module_path": "qlib.workflow.expm",
            "kwargs": {
                # Pass a plain absolute local path. Some MLflow/Qlib file-lock
                # paths mishandle file:// URIs and create ./data/shared/... .
                "uri": str(mlflow_dir.resolve()),
                "default_exp_name": self.config["experiment"].get(
                    "name", "factorllm_benchmark_backtest"
                ),
            },
        }
        qlib.init(provider_uri=provider_uri, region=region, exp_manager=exp_manager)
        logger.info(f"Qlib initialized: {provider_uri} (region={region}, mlflow={mlflow_dir})")

    def _adapt_config_to_available_data(self) -> None:
        """Clamp data/backtest ranges to the Qlib calendar and normalize benchmark symbol."""
        try:
            from qlib.data import D

            data_cfg = self.config.setdefault("data", {})
            dataset_cfg = self.config.setdefault("dataset", {})
            bt_cfg = self.config.setdefault("backtest", {}).setdefault("backtest", {})

            cal = D.calendar(
                start_time=data_cfg.get("start_time", "1900-01-01"),
                end_time=data_cfg.get("end_time", "2099-12-31"),
                freq="day",
            )
            if len(cal) == 0:
                logger.warning("Qlib calendar is empty; skip date adaptation")
                return

            dates = pd.to_datetime(cal)
            avail_start = pd.Timestamp(dates.min()).normalize()
            avail_end = pd.Timestamp(dates.max()).normalize()
            # Qlib backtest uses end+1 internally; keep portfolio end off the final calendar day.
            backtest_avail_end = (
                pd.Timestamp(dates[-2]).normalize() if len(dates) >= 2 else avail_end
            )

            def _fmt(ts: pd.Timestamp) -> str:
                return pd.Timestamp(ts).strftime("%Y-%m-%d")

            def _parse(value: str | None, default: pd.Timestamp) -> pd.Timestamp:
                try:
                    return pd.Timestamp(value).normalize() if value else default
                except Exception:
                    return default

            data_start = _parse(data_cfg.get("start_time"), avail_start)
            data_end = _parse(data_cfg.get("end_time"), avail_end)
            data_start = max(data_start, avail_start)
            if data_end > avail_end:
                logger.warning(
                    "Configured data end_time %s exceeds Qlib calendar end %s; clamped",
                    data_cfg.get("end_time"),
                    _fmt(avail_end),
                )
                data_end = avail_end
            data_cfg["start_time"] = _fmt(data_start)
            data_cfg["end_time"] = _fmt(data_end)

            segments = dataset_cfg.setdefault("segments", {})
            for name in ("train", "valid", "test"):
                start, end = segments.get(name, [None, None])
                s = max(_parse(start, data_start), data_start)
                e = min(_parse(end, data_end), data_end)
                if s > e:
                    logger.warning(
                        "Segment %s (%s ~ %s) outside available data; left unchanged in config",
                        name,
                        start,
                        end,
                    )
                    continue
                segments[name] = [_fmt(s), _fmt(e)]

            test_seg = segments.get("test", [data_start, data_end])
            test_start = _parse(test_seg[0], data_start)
            test_end = _parse(test_seg[1], data_end)
            bt_start = max(_parse(bt_cfg.get("start_time"), test_start), test_start)
            bt_end = min(
                _parse(bt_cfg.get("end_time"), test_end),
                test_end,
                backtest_avail_end,
            )
            if bt_start > bt_end:
                logger.warning(
                    "Backtest window empty after clamp (%s > %s); using test segment bounds",
                    _fmt(bt_start),
                    _fmt(bt_end),
                )
                bt_start, bt_end = test_start, min(test_end, backtest_avail_end)
            bt_cfg["start_time"] = _fmt(bt_start)
            bt_cfg["end_time"] = _fmt(bt_end)

            benchmark = str(bt_cfg.get("benchmark", "")).strip()
            provider = Path(provider_uri_from_config(self.config))
            feature_dir = provider / "features"
            if benchmark and benchmark.upper().startswith(("SH", "SZ")):
                lower = benchmark.lower()
                if (feature_dir / lower).exists():
                    bt_cfg["benchmark"] = lower
                    logger.info("Benchmark normalized: %s -> %s", benchmark, lower)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Qlib data adaptation failed; using configured ranges: %s", exc)

    def run(
        self,
        factor_source: Optional[str] = None,
        factor_json: Optional[List[str]] = None,
        experiment_name: Optional[str] = None,
        output_name: Optional[str] = None,
        skip_uncached: bool = False,
        precomputed_path: bool = False,
    ) -> Dict:
        """Run full backtest; returns metrics dict.

        precomputed_path sends Qlib-only factor sets through the same
        preprocessing as custom factors, so their results can be compared
        with runs that include custom factors.
        """
        start_time_total = time.time()
        self._init_qlib()
        if factor_source:
            self.config["factor_source"]["type"] = factor_source
        if factor_json:
            self.config["factor_source"]["custom"]["json_files"] = factor_json

        if output_name is None and factor_json:
            output_name = Path(factor_json[0]).stem

        exp_name = experiment_name or output_name or self.config["experiment"]["name"]
        rec_name = self.config["experiment"]["recorder"]

        print(f"\n{'=' * 50}")
        src = factor_json[0] if factor_json else exp_name
        print(f"Starting backtest: {src}")
        print(f"{'=' * 50}")

        factor_expressions, custom_factors = self._load_factors()
        print(f"[1/4] Loaded factors: Qlib {len(factor_expressions)}, custom {len(custom_factors)}")

        computed_factors = None
        if custom_factors:
            computed_factors = self._compute_custom_factors(
                custom_factors, skip_compute=skip_uncached
            )
            n_computed = (
                len(computed_factors.columns)
                if computed_factors is not None and not computed_factors.empty
                else 0
            )
            print(f"[2/4] Computed custom factors: {n_computed}")
        else:
            logger.debug("[2/4] No custom factors, skip")

        dataset = self._create_dataset(
            factor_expressions, computed_factors, precomputed_path=precomputed_path
        )
        print("[3/4] Dataset created")

        metrics = self._train_and_backtest(dataset, exp_name, rec_name, output_name=output_name)
        total_time = time.time() - start_time_total
        self._print_results(metrics, total_time)
        self._save_results(
            metrics,
            exp_name,
            factor_source or self.config["factor_source"]["type"],
            len(factor_expressions) + len(custom_factors),
            total_time,
            output_name=output_name,
        )

        return metrics

    def _load_factors(self) -> Tuple[Dict[str, str], List[Dict]]:
        from .factor_loader import FactorLoader

        loader = FactorLoader(self.config)
        return loader.load_factors()

    def _compute_custom_factors(
        self, factors: List[Dict], skip_compute: bool = False
    ) -> Optional[pd.DataFrame]:
        """Compute custom factors with alpha-kernel; supports cache; loads stock data only when needed."""
        from .custom_factor_calculator import CustomFactorCalculator
        from pathlib import Path

        llm_config = self.config.get("llm", {})
        cache_dir = llm_config.get("cache_dir")
        if cache_dir:
            cache_dir = Path(cache_dir)
        calculator = CustomFactorCalculator(
            data_df=None,
            cache_dir=cache_dir,
            config=self.config,
        )
        try:
            result_df = calculator.calculate_factors_batch(
                factors, use_cache=True, skip_compute=skip_compute
            )
        finally:
            self._qlib_init_session()
        if result_df is None:
            logger.error("Factor computation returned None")
            return None
        if not isinstance(result_df, pd.DataFrame):
            logger.error(f"Factor computation returned wrong type: {type(result_df)}")
            return None

        if result_df.empty:
            logger.error("Factor computation returned empty DataFrame")
            return None

        if not isinstance(result_df.index, pd.MultiIndex):
            logger.warning("Factor data index is not MultiIndex, attempting fix...")
        logger.debug(
            f"  Factor computation done: {len(result_df.columns)} factors, {len(result_df)} rows"
        )

        return result_df

    def _create_dataset(
        self,
        factor_expressions: Dict[str, str],
        computed_factors: Optional[pd.DataFrame] = None,
        precomputed_path: bool = False,
    ):
        """Create Qlib dataset (QlibDataLoader or precomputed factors + StaticDataLoader)."""
        from qlib.data.dataset import DatasetH
        from qlib.data.dataset.handler import DataHandlerLP

        data_config = self.config["data"]
        dataset_config = self.config["dataset"]

        has_computed_factors = False
        if computed_factors is not None:
            if isinstance(computed_factors, pd.DataFrame):
                if len(computed_factors) > 0 and len(computed_factors.columns) > 0:
                    has_computed_factors = True
                    logger.debug(
                        f"  Precomputed factors: {len(computed_factors.columns)} factors, {len(computed_factors)} rows"
                    )
                else:
                    logger.warning(
                        f"  Precomputed factor DataFrame is empty: {computed_factors.shape}"
                    )
            else:
                logger.warning(f"  Precomputed factor type invalid: {type(computed_factors)}")

        # Prefer custom factor mode when computed factors exist
        if has_computed_factors or precomputed_path:
            logger.debug("  Using custom factor mode (precomputed)")
            return self._create_dataset_with_computed_factors(
                factor_expressions, computed_factors if has_computed_factors else None
            )

        # Qlib-only factor mode
        expressions = list(factor_expressions.values())
        names = list(factor_expressions.keys())

        if not expressions:
            raise ValueError(
                "No factor expressions available. If using custom factors, ensure factor computation succeeded."
            )

        handler_config = {
            "start_time": data_config["start_time"],
            "end_time": data_config["end_time"],
            "instruments": data_config["market"],
            "data_loader": {
                "class": "QlibDataLoader",
                "module_path": "qlib.contrib.data.loader",
                "kwargs": {
                    "config": {
                        "feature": (expressions, names),
                        "label": ([dataset_config["label"]], ["LABEL0"]),
                    }
                },
            },
            "learn_processors": dataset_config["learn_processors"],
            "infer_processors": dataset_config["infer_processors"],
        }

        dataset = DatasetH(
            handler=DataHandlerLP(**handler_config), segments=dataset_config["segments"]
        )

        logger.debug(
            f"  Qlib mode: {len(expressions)} factors, train={dataset_config['segments']['train']}"
        )

        return dataset

    def _create_dataset_with_computed_factors(
        self, factor_expressions: Dict[str, str], computed_factors: Optional[pd.DataFrame]
    ):
        """Create dataset from precomputed factors: compute label, merge with factors, use custom DataHandler."""
        from qlib.data.dataset import DatasetH
        from qlib.data.dataset.handler import DataHandler

        dataset_config = self.config["dataset"]

        label_expr = dataset_config["label"]
        label_df = self._compute_label(label_expr)

        all_feature_dfs = []
        if computed_factors is not None:
            logger.debug(f"  Computed factor count: {len(computed_factors.columns)}")
            all_feature_dfs.append(computed_factors)
        if factor_expressions:
            logger.debug(f"  Loading {len(factor_expressions)} Qlib-compatible factors")
            qlib_factors = self._load_qlib_factors(factor_expressions)
            if qlib_factors is None or qlib_factors.empty:
                # Dropping them silently would run on the custom factors alone.
                raise ValueError(f"Could not load {len(factor_expressions)} Qlib factors")
            all_feature_dfs.append(qlib_factors)

        features_df = pd.concat(all_feature_dfs, axis=1)
        features_df = features_df.loc[:, ~features_df.columns.duplicated()]
        logger.debug(f"  Total factor count: {len(features_df.columns)}")

        def _normalize_multiindex(df, df_name):
            """Ensure MultiIndex has standard (datetime, instrument) level names."""
            if not isinstance(df.index, pd.MultiIndex):
                logger.warning(f"  {df_name} index is not MultiIndex: {type(df.index)}")
                return df

            names = list(df.index.names)
            logger.debug(
                f"  {df_name} index levels: {names}, "
                f"dtypes: {[str(df.index.get_level_values(i).dtype) for i in range(len(names))]}, "
                f"len: {len(df)}"
            )

            new_names = list(names)
            for i, name in enumerate(names):
                level_vals = df.index.get_level_values(i)
                if name == "datetime" or name == "date":
                    new_names[i] = "datetime"
                elif name == "instrument" or name == "stock":
                    new_names[i] = "instrument"
                elif name is None:
                    # Infer from dtype
                    if pd.api.types.is_datetime64_any_dtype(level_vals):
                        new_names[i] = "datetime"
                    elif level_vals.dtype == object or pd.api.types.is_string_dtype(level_vals):
                        new_names[i] = "instrument"

            if new_names != names:
                logger.debug(f"  {df_name} index renamed: {names} -> {new_names}")
                df.index = df.index.set_names(new_names)
            actual_names = list(df.index.names)
            if len(actual_names) == 2 and actual_names == ["instrument", "datetime"]:
                df = df.swaplevel()
                df = df.sort_index()
                logger.debug(f"  {df_name} index swapped to (datetime, instrument)")

            return df

        features_df = _normalize_multiindex(features_df, "features")
        label_df = _normalize_multiindex(label_df, "label")

        common_index = features_df.index.intersection(label_df.index)
        if len(common_index) == 0 and len(features_df) > 0 and len(label_df) > 0:
            logger.warning("  Index intersection empty, aligning datetime types...")
            feat_dt = features_df.index.get_level_values("datetime")
            label_dt = label_df.index.get_level_values("datetime")
            logger.debug(
                f"  features datetime dtype={feat_dt.dtype}, sample={feat_dt[:3].tolist()}"
            )
            logger.debug(
                f"  label    datetime dtype={label_dt.dtype}, sample={label_dt[:3].tolist()}"
            )

            feat_inst = features_df.index.get_level_values("instrument")
            label_inst = label_df.index.get_level_values("instrument")
            logger.debug(f"  features instrument sample={feat_inst[:3].tolist()}")
            logger.debug(f"  label    instrument sample={label_inst[:3].tolist()}")

            try:
                if not pd.api.types.is_datetime64_any_dtype(feat_dt):
                    features_df.index = features_df.index.set_levels(
                        pd.to_datetime(feat_dt.unique()), level="datetime"
                    )
                    logger.debug("  features datetime converted to Timestamp")
                if not pd.api.types.is_datetime64_any_dtype(label_dt):
                    label_df.index = label_df.index.set_levels(
                        pd.to_datetime(label_dt.unique()), level="datetime"
                    )
                    logger.debug("  label datetime converted to Timestamp")
            except Exception as e:
                logger.warning(f"  datetime type conversion failed: {e}")
            common_index = features_df.index.intersection(label_df.index)
            logger.debug(f"  Intersection size after align: {len(common_index)}")

        if len(common_index) == 0:
            logger.warning("  Index intersection still empty, trying merge...")
            feat_reset = features_df.reset_index()
            label_reset = label_df.reset_index()
            dt_col = "datetime" if "datetime" in feat_reset.columns else feat_reset.columns[0]
            inst_col = "instrument" if "instrument" in feat_reset.columns else feat_reset.columns[1]

            merged = pd.merge(feat_reset, label_reset, on=[dt_col, inst_col], how="inner")
            logger.debug(f"  Merged rows: {len(merged)}")
            if len(merged) == 0:
                raise ValueError(
                    f"Factor and label data could not be aligned. "
                    f"features: {len(features_df)} rows, index names={list(features_df.index.names)}; "
                    f"label: {len(label_df)} rows, index names={list(label_df.index.names)}"
                )

            merged = merged.set_index([dt_col, inst_col])
            merged.index.names = ["datetime", "instrument"]

            feature_cols = [c for c in features_df.columns if c in merged.columns]
            label_cols = [c for c in label_df.columns if c in merged.columns]
            features_df = merged[feature_cols]
            label_df = merged[label_cols]
        else:
            features_df = features_df.loc[common_index]
            label_df = label_df.loc[common_index]

        logger.debug(f"  Data rows: {len(features_df)}")
        if len(features_df) == 0:
            raise ValueError("No rows after index alignment; cannot run backtest")
        combined_df = pd.concat([features_df, label_df], axis=1)
        feature_cols = list(features_df.columns)
        label_cols = list(label_df.columns)
        combined_df[feature_cols] = combined_df[feature_cols].fillna(0)
        combined_df[feature_cols] = combined_df[feature_cols].replace([np.inf, -np.inf], 0)
        # Keep an unranked copy for SignalRecord.generate_label(data_key="raw").
        # The infer copy below is what the model trains on and what DatasetH
        # returns by default.
        combined_df = combined_df.dropna(subset=label_cols)
        raw_combined_df = combined_df.copy()
        dt_level = combined_df.index.names[0] if combined_df.index.names[0] else 0
        for col in feature_cols:
            combined_df[col] = combined_df.groupby(level=dt_level)[col].transform(
                lambda x: (x.rank(pct=True) - 0.5) if len(x) > 1 else 0
            )
        for col in label_cols:
            combined_df[col] = combined_df.groupby(level=dt_level)[col].transform(
                lambda x: (x.rank(pct=True) - 0.5) if len(x) > 1 else 0
            )

        logger.debug(f"  Rows after preprocessing: {len(combined_df)}")
        feature_tuples = [("feature", col) for col in feature_cols]
        label_tuples = [("label", col) for col in label_cols]

        combined_df_multi = combined_df.copy()
        combined_df_multi.columns = pd.MultiIndex.from_tuples(feature_tuples + label_tuples)
        raw_combined_df_multi = raw_combined_df.copy()
        raw_combined_df_multi.columns = combined_df_multi.columns

        class PrecomputedDataHandler(DataHandler):
            """DataHandler for precomputed data."""

            def __init__(self, data_df, raw_data_df, segments):
                self._data = data_df
                self._raw_data = raw_data_df
                self._segments = segments

            @property
            def data_loader(self):
                return None

            @property
            def instruments(self):
                try:
                    return list(self._data.index.get_level_values("instrument").unique())
                except KeyError:
                    return list(self._data.index.get_level_values(1).unique())

            def fetch(
                self,
                selector=None,
                level="datetime",
                col_set="feature",
                data_key=None,
                squeeze=False,
                proc_func=None,
            ):
                data = self._raw_data if data_key == "raw" else self._data
                if col_set in ("feature", "label"):
                    result = data[col_set].copy()
                elif col_set == "__all" or col_set is None:
                    result = data.copy()
                else:
                    if isinstance(col_set, (list, tuple)):
                        result = data[list(col_set)].copy()
                    else:
                        result = data.copy()
                if selector is not None:
                    result = select_dates(result, selector)

                if squeeze and result.shape[1] == 1:
                    result = result.iloc[:, 0]

                return result

            def get_cols(self, col_set="feature"):
                if col_set in self._data.columns.get_level_values(0):
                    return list(self._data[col_set].columns)
                return list(self._data.columns.get_level_values(1))

            def setup_data(self, **kwargs):
                pass

            def config(self, **kwargs):
                pass

        handler = PrecomputedDataHandler(
            combined_df_multi, raw_combined_df_multi, dataset_config["segments"]
        )
        dataset = DatasetH(handler=handler, segments=dataset_config["segments"])

        logger.debug(
            f"  Custom factor mode: {len(feature_cols)} factors, {len(combined_df)} rows, train={dataset_config['segments']['train']}"
        )

        return dataset

    def _compute_label(self, label_expr: str) -> pd.DataFrame:
        """Compute label using Qlib (label requires look-ahead)."""
        from qlib.data import D

        data_config = self.config["data"]

        logger.debug(f"  Label expr: {label_expr}")

        stock_list = D.instruments(data_config["market"])

        label_df = D.features(
            stock_list,
            [label_expr],
            start_time=data_config["start_time"],
            end_time=data_config["end_time"],
            freq="day",
        )

        label_df.columns = ["LABEL0"]

        logger.debug(f"  Label rows: {len(label_df)}")

        return label_df

    def _compute_ic_manually(self, pred, dataset) -> Dict:
        """Manually compute daily IC metrics: IC, ICIR, Rank IC, Rank ICIR.

        Computes IC per day (cross-sectional Pearson/Spearman correlation between
        prediction and label), then averages.  ICIR = mean(IC) / std(IC).  This
        fallback is used when SigAnaRecord fails (e.g. with PrecomputedDataHandler).

        Label uses DataHandlerLP.DK_R (raw T+2 return), matching Qlib SignalRecord /
        SigAnaRecord and QuantaAlpha Table 1 — not infer-processed CSRankNorm label.
        """
        try:
            from .fast_ic import compute_fast_ic
            from qlib.data.dataset.handler import DataHandlerLP

            # Raw label for IC (same as qlib.workflow.record_temp.SignalRecord.generate_label)
            try:
                label_data = dataset.prepare("test", col_set="label", data_key=DataHandlerLP.DK_R)
            except (TypeError, AttributeError):
                label_data = dataset.prepare("test", col_set="label")
            if hasattr(label_data, "iloc"):
                lbl_series = label_data.iloc[:, 0] if label_data.shape[1] > 0 else label_data
            else:
                lbl_series = label_data

            # Get prediction — align index with label
            if isinstance(pred, pd.DataFrame):
                pred_series = pred.iloc[:, 0]
            elif isinstance(pred, pd.Series):
                pred_series = pred
            else:
                pred_series = pd.Series(pred, index=lbl_series.index)

            metrics = compute_fast_ic(pred_series, lbl_series)
            if not metrics:
                logger.warning("No valid daily IC samples in manual fallback")
                return {}

            print(
                f"  [Fast daily IC] IC={metrics['IC']:.6f}, ICIR={metrics['ICIR']:.6f}, "
                f"Rank IC={metrics['Rank IC']:.6f}, Rank ICIR={metrics['Rank ICIR']:.6f}"
            )
            return metrics
        except Exception as e:
            logger.warning(f"Manual IC computation failed: {e}")
            import traceback

            traceback.print_exc()
            return {}

    def _load_qlib_factors(self, factor_expressions: Dict[str, str]) -> Optional[pd.DataFrame]:
        """Load Qlib-compatible factors."""
        from qlib.data import D

        data_config = self.config["data"]

        try:
            stock_list = D.instruments(data_config["market"])

            expressions = list(factor_expressions.values())
            names = list(factor_expressions.keys())

            df = D.features(
                stock_list,
                expressions,
                start_time=data_config["start_time"],
                end_time=data_config["end_time"],
                freq="day",
            )

            df.columns = names
            return df
        except Exception as e:
            logger.warning(f"Failed to load Qlib factors: {e}")
            return None

    def _train_and_backtest(
        self, dataset, exp_name: str, rec_name: str, output_name: Optional[str] = None
    ) -> Dict:
        """Train model and run backtest."""
        from qlib.contrib.model.gbdt import LGBModel
        from qlib.data import D
        from qlib.workflow import R
        from qlib.workflow.record_temp import SignalRecord, SigAnaRecord
        from qlib.backtest import backtest as qlib_backtest
        from qlib.contrib.evaluate import risk_analysis

        model_config = self.config["model"]
        backtest_config = self.config["backtest"]["backtest"]
        strategy_config = self.config["backtest"]["strategy"]

        metrics = {}

        with R.start(experiment_name=exp_name, recorder_name=rec_name):
            # Train model
            train_start = time.time()

            if model_config["type"] == "lgb":
                model = LGBModel(**model_config["params"])
            else:
                raise ValueError(f"Unsupported model type: {model_config['type']}")

            model.fit(dataset)
            print(f"[4/4] Train LightGBM done ({time.time() - train_start:.1f}s)")

            # Generate prediction
            pred = model.predict(dataset)
            logger.debug(f"  Pred shape: {pred.shape}")

            # Save prediction
            sr = SignalRecord(recorder=R.get_recorder(), model=model, dataset=dataset)
            sr.generate()

            # IC metrics: fast local path first, using the same raw DK_R label as
            # Qlib SigAnaRecord / QuantaAlpha. Fall back to SigAnaRecord if needed.
            try:
                fast_metrics = self._compute_ic_manually(pred, dataset)
                if fast_metrics:
                    metrics.update(fast_metrics)
                else:
                    raise RuntimeError("fast IC returned empty metrics")
            except Exception as fast_exc:
                logger.warning(
                    "Fast IC analysis failed; falling back to Qlib SigAnaRecord: %s", fast_exc
                )
                try:
                    sar = SigAnaRecord(
                        recorder=R.get_recorder(), ana_long_short=False, ann_scaler=252
                    )
                    sar.generate()

                    recorder = R.get_recorder()
                    ic_series = recorder.load_object("sig_analysis/ic.pkl")
                    ric_series = recorder.load_object("sig_analysis/ric.pkl")

                    if isinstance(ic_series, pd.Series) and len(ic_series) > 0:
                        metrics["IC"] = float(ic_series.mean())
                        metrics["ICIR"] = (
                            float(ic_series.mean() / ic_series.std())
                            if ic_series.std() > 0
                            else 0.0
                        )

                    if isinstance(ric_series, pd.Series) and len(ric_series) > 0:
                        metrics["Rank IC"] = float(ric_series.mean())
                        metrics["Rank ICIR"] = (
                            float(ric_series.mean() / ric_series.std())
                            if ric_series.std() > 0
                            else 0.0
                        )

                    print(
                        f"  [SigAnaRecord] IC={metrics.get('IC', 0):.6f}, ICIR={metrics.get('ICIR', 0):.6f}, "
                        f"Rank IC={metrics.get('Rank IC', 0):.6f}, Rank ICIR={metrics.get('Rank ICIR', 0):.6f}"
                    )
                except Exception as sig_exc:
                    logger.warning("IC analysis failed: %s", sig_exc)
            # Portfolio backtest
            try:
                bt_start = time.time()

                market = self.config["data"]["market"]
                instruments = D.instruments(market)
                stock_list = D.list_instruments(
                    instruments,
                    start_time=backtest_config["start_time"],
                    end_time=backtest_config["end_time"],
                    as_list=True,
                )
                if len(stock_list) == 0 and isinstance(pred, (pd.Series, pd.DataFrame)):
                    try:
                        pred_index = pred.index
                        pred_dates = pred_index.get_level_values("datetime")
                        pred_inst = pred_index.get_level_values("instrument")
                        mask = (pred_dates >= pd.Timestamp(backtest_config["start_time"])) & (
                            pred_dates <= pd.Timestamp(backtest_config["end_time"])
                        )
                        stock_list = sorted(pd.Index(pred_inst[mask]).dropna().unique().tolist())
                        if stock_list:
                            logger.warning(
                                "Market stock pool empty; fallback to %d instruments from prediction index",
                                len(stock_list),
                            )
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("Prediction-index stock pool fallback failed: %s", exc)
                logger.debug(f"  Stock count: {len(stock_list)}")
                if len(stock_list) < 10:
                    logger.warning(
                        f"Stock pool too small ({len(stock_list)}), results may be unreliable"
                    )
                # Filter invalid price signals
                try:
                    price_data = D.features(
                        stock_list,
                        ["$close"],
                        start_time=backtest_config["start_time"],
                        end_time=backtest_config["end_time"],
                        freq="day",
                    )
                    invalid_mask = (price_data["$close"] == 0) | (price_data["$close"].isna())
                    invalid_count = invalid_mask.sum()

                    if invalid_count > 0:
                        logger.debug(f"  Found {invalid_count} zero/NaN price records")
                        if isinstance(pred, pd.Series):
                            invalid_indices = invalid_mask[invalid_mask].index
                            invalid_set = set()
                            for idx in invalid_indices:
                                instrument, datetime = idx
                                invalid_set.add((datetime, instrument))

                            filtered_count = 0
                            for idx in pred.index:
                                if idx in invalid_set:
                                    pred.loc[idx] = np.nan
                                    filtered_count += 1

                            if filtered_count > 0:
                                logger.debug(f"  Filtered {filtered_count} invalid price signals")
                except Exception as filter_err:
                    logger.warning(f"Price filter failed: {filter_err}")

                portfolio_metric_dict, indicator_dict = qlib_backtest(
                    executor={
                        "class": "SimulatorExecutor",
                        "module_path": "qlib.backtest.executor",
                        "kwargs": {
                            "time_per_step": "day",
                            "generate_portfolio_metrics": True,
                            "verbose": False,
                            "indicator_config": {"show_indicator": False},
                        },
                    },
                    strategy={
                        "class": strategy_config["class"],
                        "module_path": strategy_config["module_path"],
                        "kwargs": {
                            "signal": pred,
                            "topk": strategy_config["kwargs"]["topk"],
                            "n_drop": strategy_config["kwargs"]["n_drop"],
                        },
                    },
                    start_time=backtest_config["start_time"],
                    end_time=backtest_config["end_time"],
                    account=backtest_config["account"],
                    benchmark=backtest_config["benchmark"],
                    exchange_kwargs={"codes": stock_list, **backtest_config["exchange_kwargs"]},
                )

                print(f"  Portfolio backtest done ({time.time() - bt_start:.1f}s)")
                # Extract portfolio metrics
                if portfolio_metric_dict and "1day" in portfolio_metric_dict:
                    report_df, positions_df = portfolio_metric_dict["1day"]

                    if isinstance(report_df, pd.DataFrame) and "return" in report_df.columns:
                        portfolio_return = (
                            report_df["return"].replace([np.inf, -np.inf], np.nan).fillna(0)
                        )
                        bench_return = (
                            report_df["bench"].replace([np.inf, -np.inf], np.nan).fillna(0)
                            if "bench" in report_df.columns
                            else 0
                        )
                        cost = (
                            report_df["cost"].replace([np.inf, -np.inf], np.nan).fillna(0)
                            if "cost" in report_df.columns
                            else 0
                        )

                        analyzed_excess_return = (portfolio_return - bench_return - cost).dropna()

                        if len(analyzed_excess_return) > 0:
                            try:
                                daily_df = report_df.copy()
                                daily_df["portfolio_return"] = portfolio_return
                                daily_df["benchmark_return"] = bench_return
                                daily_df["transaction_cost"] = cost
                                daily_df["excess_return"] = analyzed_excess_return

                                output_dir = Path(
                                    self.config["experiment"].get(
                                        "output_dir", "./backtest_v2_results"
                                    )
                                )
                                output_dir.mkdir(parents=True, exist_ok=True)

                                file_prefix = output_name if output_name else exp_name
                                csv_path = output_dir / f"{file_prefix}_cumulative_excess.csv"
                                save_df = daily_df[
                                    [
                                        "portfolio_return",
                                        "benchmark_return",
                                        "transaction_cost",
                                        "excess_return",
                                    ]
                                ].copy()
                                save_df.columns = [
                                    "daily_portfolio_return",
                                    "daily_benchmark_return",
                                    "daily_transaction_cost",
                                    "daily_excess_return",
                                ]
                                save_df["cumulative_excess_return"] = save_df[
                                    "daily_excess_return"
                                ].cumsum()

                                save_df.index.name = "date"
                                save_df.to_csv(csv_path)
                                logger.debug(f"  Daily excess return saved: {csv_path}")
                            except Exception as csv_err:
                                logger.warning(f"Failed to save daily CSV: {csv_err}")

                            # QuantaAlpha Appendix A.1 annualizes strategy
                            # metrics with 252 trading days, rather than
                            # Qlib's region-specific default of 238.
                            analysis = risk_analysis(analyzed_excess_return, N=252, freq=None)

                            if isinstance(analysis, pd.DataFrame):
                                analysis = (
                                    analysis["risk"]
                                    if "risk" in analysis.columns
                                    else analysis.iloc[:, 0]
                                )

                            # Qlib risk_analysis returns decimals (0.12 = 12%); store as percent points.
                            ann_ret = float(analysis.get("annualized_return", 0))
                            info_ratio = float(analysis.get("information_ratio", 0))
                            max_dd = float(analysis.get("max_drawdown", 0))

                            if not np.isnan(ann_ret) and not np.isinf(ann_ret):
                                metrics["ARR (%)"] = ann_ret * 100.0
                            if not np.isnan(info_ratio) and not np.isinf(info_ratio):
                                metrics["IR (SHR*)"] = info_ratio
                            if not np.isnan(max_dd) and not np.isinf(max_dd):
                                metrics["MDD (%)"] = abs(max_dd) * 100.0

                            if max_dd != 0 and not np.isnan(ann_ret) and not np.isinf(ann_ret):
                                calmar = ann_ret / abs(max_dd)
                                if not np.isnan(calmar) and not np.isinf(calmar):
                                    metrics["calmar_ratio"] = calmar

            except Exception as e:
                logger.warning(f"Portfolio backtest failed: {e}")
                import traceback

                traceback.print_exc()

        return metrics

    def _print_results(self, metrics: Dict, total_time: float):
        """Print result summary."""

        def _f(val, fmt=".6f"):
            return format(val, fmt) if isinstance(val, (int, float)) else "N/A"

        print(f"\n{'=' * 50}")
        print("Backtest Results")
        print(f"{'=' * 50}")
        print("[IC Metrics]")
        print(f"  IC: {_f(metrics.get('IC'))}  ICIR: {_f(metrics.get('ICIR'))}")
        print(f"  Rank IC: {_f(metrics.get('Rank IC'))}  Rank ICIR: {_f(metrics.get('Rank ICIR'))}")
        print("[Strategy Metrics]")
        print(
            f"  ARR (%): {_f(metrics.get('ARR (%)'), '.4f')}  MDD (%): {_f(metrics.get('MDD (%)'), '.4f')}"
        )
        print(
            f"  IR (SHR*): {_f(metrics.get('IR (SHR*)'), '.4f')}  Calmar: {_f(metrics.get('calmar_ratio'), '.4f')}"
        )
        print(f"Total time: {total_time:.1f}s")
        print(f"{'=' * 50}")

    def _save_results(
        self,
        metrics: Dict,
        exp_name: str,
        factor_source: str,
        num_factors: int,
        elapsed: float,
        output_name: Optional[str] = None,
    ):
        """Save results."""
        output_dir = Path(self.config["experiment"].get("output_dir", "./backtest_v2_results"))
        output_dir.mkdir(parents=True, exist_ok=True)
        if output_name:
            output_file = f"{output_name}_backtest_metrics.json"
        else:
            output_file = self.config["experiment"]["output_metrics_file"]
        output_path = output_dir / output_file

        result_data = {
            "experiment_name": exp_name,
            "factor_source": factor_source,
            "num_factors": num_factors,
            "metrics": metrics,
            "config": {
                "data_range": f"{self.config['data']['start_time']} ~ {self.config['data']['end_time']}",
                "test_range": f"{self.config['dataset']['segments']['test'][0]} ~ {self.config['dataset']['segments']['test'][1]}",
                "backtest_range": f"{self.config['backtest']['backtest']['start_time']} ~ {self.config['backtest']['backtest']['end_time']}",
                "market": self.config["data"]["market"],
                "benchmark": self.config["backtest"]["backtest"]["benchmark"],
            },
            "elapsed_seconds": elapsed,
        }

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(result_data, f, ensure_ascii=False, indent=2)

        print(f"Results saved: {output_path}")
        summary_file = output_dir / "batch_summary.json"
        summary_data = []
        if summary_file.exists():
            try:
                with open(summary_file, "r", encoding="utf-8") as f:
                    summary_data = json.load(f)
            except Exception:
                summary_data = []

        ann_ret = metrics.get("ARR (%)")
        mdd = metrics.get("MDD (%)")
        calmar_ratio = None
        if ann_ret is not None and mdd is not None and mdd != 0:
            calmar_ratio = ann_ret / abs(mdd)

        summary_entry = {
            "name": output_name or exp_name,
            "num_factors": num_factors,
            "IC": metrics.get("IC"),
            "ICIR": metrics.get("ICIR"),
            "Rank_IC": metrics.get("Rank IC"),
            "Rank_ICIR": metrics.get("Rank ICIR"),
            "ARR (%)": ann_ret,
            "IR (SHR*)": metrics.get("IR (SHR*)"),
            "MDD (%)": mdd,
            "calmar_ratio": calmar_ratio,
            "elapsed_seconds": elapsed,
        }
        summary_data.append(summary_entry)

        with open(summary_file, "w", encoding="utf-8") as f:
            json.dump(summary_data, f, ensure_ascii=False, indent=2)

        logger.debug(f"Appended to summary: {summary_file}")
