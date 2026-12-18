"""
阶段二-C：Backtest Adapter — 封装 BacktestRunner，支持三种回测模式
"""

import json
import logging
import re
import uuid
from pathlib import Path
from typing import Dict, List


from .runner import BacktestRunner
from .factor_loader import FactorLoader

logger = logging.getLogger(__name__)

# Default metrics columns (aligned with paper Table 1)
BACKTEST_METRICS_COLS = [
    "IC",
    "ICIR",
    "Rank IC",
    "Rank ICIR",
    "IR (SHR*)",
    "ARR (%)",
    "MDD (%)",
    "calmar_ratio",
]


class BacktestAdapter:
    """
    封装 BacktestRunner，提供三种回测模式：
    1. 全量因子库测试：所有挖掘因子作为一个因子库整体回测
    2. 增量测试：alpha158 + 1个挖掘因子，测试边际贡献
    3. 单因子测试：每个因子单独回测
    """

    def __init__(self, backtest_config_path: str, output_dir: str):
        """
        Args:
            backtest_config_path: backtest.yaml 配置文件路径
            output_dir: 回测结果输出目录
        """
        self.config_path = backtest_config_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def run_full_library(
        self,
        expressions: List[Dict[str, str]],
        model_name: str,
    ) -> Dict:
        """
        全量因子库测试：将所有挖掘因子作为一个因子库整体回测。

        Args:
            expressions: [{"name": ..., "expression": ...}, ...] 提取出的因子列表
            model_name: 模型名称（用于输出命名）

        Returns:
            metrics dict
        """
        logger.info(f"[{model_name}] 全量因子库测试: {len(expressions)} 个因子")

        if not expressions:
            return self._empty_metrics()

        # Create temp factor JSON
        json_path = self._create_factor_json(expressions, f"{model_name}_full_library")

        try:
            runner = BacktestRunner(self.config_path, output_dir=self.output_dir)
            metrics = runner.run(
                factor_source="custom",
                factor_json=[json_path],
                experiment_name=f"{model_name}_full_library",
                output_name=f"{model_name}_full_library",
                skip_uncached=False,
            )
            return self._extract_metrics(metrics)
        except Exception as e:
            logger.error(f"Full library backtest failed for {model_name}: {e}")
            return self._empty_metrics(error=str(e))

    def run_incremental(
        self,
        expressions: List[Dict[str, str]],
        model_name: str,
    ) -> List[Dict]:
        """
        增量测试：以官方 alpha158（158 个因子）为基础因子库，每次加入 1 个
        挖掘因子进行回测（共 159 个因子）。官方因子走 Qlib，挖掘因子走
        CustomFactorCalculator。

        结果列表第一行为 alpha158_baseline（仅 alpha158，不含任何自定义因子），
        之后每行对应 1 个自定义因子的增量结果。

        Args:
            expressions: [{"name": ..., "expression": ...}, ...]
            model_name: 模型名称

        Returns:
            [{"factor_name": ..., "metrics": {...}}, ...] 第一行为基线，后续为每个挖掘因子
        """
        logger.info(
            f"[{model_name}] 增量测试: {len(expressions)} 个因子（official alpha158 + 1 custom）"
        )

        # --- Step 1: Alpha158 baseline ---
        baseline_result = None
        try:
            runner = BacktestRunner(self.config_path, output_dir=self.output_dir)
            baseline_metrics = runner.run(
                factor_source="alpha158",
                experiment_name=f"{model_name}_inc_alpha158_baseline",
                output_name=f"{model_name}_inc_alpha158_baseline",
                skip_uncached=False,
                # Same preprocessing as the Alpha158 + 1 runs below, so the
                # deltas measure the added factor and not the data path.
                precomputed_path=True,
            )
            baseline_result = {
                "factor_name": "alpha158_baseline",
                "expression": "Alpha158 (158 factors)",
                "metrics": self._extract_metrics(baseline_metrics),
            }
            logger.info(
                f"  alpha158 baseline: IC={baseline_metrics.get('IC', 'N/A')}, "
                f"IR={baseline_metrics.get('IR (SHR*)', 'N/A')}, "
                f"ARR={baseline_metrics.get('ARR (%)', 'N/A')}"
            )
        except Exception as e:
            logger.error(f"alpha158 baseline backtest failed: {e}")
            import traceback

            traceback.print_exc()
            baseline_result = {
                "factor_name": "alpha158_baseline",
                "expression": "Alpha158 (158 factors)",
                "metrics": self._empty_metrics(error=str(e)),
            }

        results = [baseline_result]

        # --- Step 2: official Alpha158 + 1 custom factor each ---
        for i, expr_info in enumerate(expressions):
            factor_name = expr_info.get("name", f"factor_{i}")
            expr = expr_info.get("expression", "")
            run_name = self._safe_name(f"{model_name}_inc_{factor_name}")
            logger.info(f"  [{i + 1}/{len(expressions)}] 增量测试: {factor_name}")

            if not expr or expr == "NO_EXPRESSION_FOUND":
                results.append(
                    {
                        "factor_name": factor_name,
                        "expression": expr,
                        **self._factor_metadata(expr_info),
                        "metrics": self._empty_metrics(error="No expression"),
                    }
                )
                continue

            try:
                # Keep Alpha158 on Qlib's official path and calculate only the
                # mined factor through the custom-factor path.
                json_path = self._create_factor_json(
                    [{"name": factor_name, "expression": expr}], run_name
                )

                runner = BacktestRunner(self.config_path, output_dir=self.output_dir)
                # The baseline above is the full Alpha158, so each incremental
                # run must be the full Alpha158 plus this one factor too, or
                # the deltas compare models built on different factor sets.
                runner.config["factor_source"].setdefault("combined", {})["official_source"] = (
                    "alpha158"
                )
                metrics = runner.run(
                    factor_source="combined",
                    factor_json=[json_path],
                    experiment_name=run_name,
                    output_name=run_name,
                    skip_uncached=False,
                )
                results.append(
                    {
                        "factor_name": factor_name,
                        "expression": expr,
                        **self._factor_metadata(expr_info),
                        "metrics": self._extract_metrics(metrics),
                    }
                )
            except Exception as e:
                logger.error(f"Incremental backtest failed for {factor_name}: {e}")
                import traceback

                traceback.print_exc()
                results.append(
                    {
                        "factor_name": factor_name,
                        "expression": expr,
                        **self._factor_metadata(expr_info),
                        "metrics": self._empty_metrics(error=str(e)),
                    }
                )

        return results

    def run_single_factor(
        self,
        expressions: List[Dict[str, str]],
        model_name: str,
    ) -> List[Dict]:
        """
        单因子测试：每个因子单独回测。

        Args:
            expressions: [{"name": ..., "expression": ...}, ...]
            model_name: 模型名称

        Returns:
            [{"factor_name": ..., "metrics": {...}}, ...]
        """
        logger.info(f"[{model_name}] 单因子测试: {len(expressions)} 个因子")

        results = []
        for i, expr_info in enumerate(expressions):
            factor_name = expr_info.get("name", f"factor_{i}")
            expr = expr_info.get("expression", "")
            run_name = self._safe_name(f"{model_name}_single_{factor_name}")
            logger.info(f"  [{i + 1}/{len(expressions)}] 单因子: {factor_name}")

            if not expr or expr == "NO_EXPRESSION_FOUND":
                results.append(
                    {
                        "factor_name": factor_name,
                        "expression": expr,
                        **self._factor_metadata(expr_info),
                        "metrics": self._empty_metrics(error="No expression"),
                    }
                )
                continue

            try:
                json_path = self._create_factor_json(
                    [{"name": factor_name, "expression": expr}], run_name
                )

                runner = BacktestRunner(self.config_path, output_dir=self.output_dir)
                metrics = runner.run(
                    factor_source="custom",
                    factor_json=[json_path],
                    experiment_name=run_name,
                    output_name=run_name,
                    skip_uncached=False,
                )
                results.append(
                    {
                        "factor_name": factor_name,
                        "expression": expr,
                        **self._factor_metadata(expr_info),
                        "metrics": self._extract_metrics(metrics),
                    }
                )
            except Exception as e:
                logger.error(f"Single factor backtest failed for {factor_name}: {e}")
                results.append(
                    {
                        "factor_name": factor_name,
                        "expression": expr,
                        **self._factor_metadata(expr_info),
                        "metrics": self._empty_metrics(error=str(e)),
                    }
                )

        return results

    def _create_factor_json(self, expressions: List[Dict[str, str]], name: str) -> str:
        """Create a temporary factor JSON file for backtest."""
        factors = {}
        for i, expr_info in enumerate(expressions):
            factor_name = expr_info.get("name", f"factor_{i}")
            expr = expr_info.get("expression", "")

            # Normalize expression: replace TS_ functions with qlib-compatible ones
            normalized_expr = self._normalize_expression(expr)

            factors[f"factor_{i}"] = {
                "factor_id": f"factor_{i}",
                "factor_name": factor_name,
                "factor_expression": normalized_expr,
                "factor_description": "",
            }
            fallback_expr = expr_info.get("fallback_expression", "")
            if fallback_expr and fallback_expr != expr:
                factors[f"factor_{i}"]["fallback_expression"] = self._normalize_expression(
                    fallback_expr
                )

        json_data = {
            "library_name": name,
            "factors": factors,
        }

        # Save to temp dir within output_dir
        json_dir = self.output_dir / "factor_libraries"
        json_dir.mkdir(parents=True, exist_ok=True)
        safe_name = self._safe_name(name)
        json_path = json_dir / f"{safe_name}_{uuid.uuid4().hex[:8]}.json"

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(json_data, f, ensure_ascii=False, indent=2)

        logger.debug(f"  Factor JSON created: {json_path}")
        return str(json_path)

    @staticmethod
    def _safe_name(name: str, max_len: int = 120) -> str:
        """Return a filesystem-safe run/file stem while keeping it readable."""
        safe = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', "_", str(name))
        safe = re.sub(r"\s+", " ", safe).strip(" ._")
        return (safe or "factor")[:max_len]

    def _create_alpha158_json(self, name: str) -> str:
        """Create a factor JSON containing all 158 alpha158 factors (no custom factors)."""
        factors = {}
        for i, (fname, fexpr) in enumerate(FactorLoader.ALPHA158_FACTORS.items()):
            factors[f"alpha158_{i}"] = {
                "factor_id": f"alpha158_{i}",
                "factor_name": fname,
                "factor_expression": self._normalize_expression(fexpr),
                "factor_description": f"Alpha158 factor: {fname}",
            }

        json_data = {"library_name": name, "factors": factors}
        json_dir = self.output_dir / "factor_libraries"
        json_dir.mkdir(parents=True, exist_ok=True)
        safe_name = self._safe_name(name)
        json_path = json_dir / f"{safe_name}_{uuid.uuid4().hex[:8]}.json"

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(json_data, f, ensure_ascii=False, indent=2)

        logger.info(f"  Alpha158 JSON (158 factors) created: {json_path}")
        return str(json_path)

    def _create_alpha158_plus_custom_json(
        self, custom_name: str, custom_expr: str, name: str
    ) -> str:
        """Create a factor JSON containing all 158 alpha158 factors + 1 custom factor (159 total)."""
        factors = {}
        for i, (fname, fexpr) in enumerate(FactorLoader.ALPHA158_FACTORS.items()):
            factors[f"alpha158_{i}"] = {
                "factor_id": f"alpha158_{i}",
                "factor_name": fname,
                "factor_expression": self._normalize_expression(fexpr),
                "factor_description": f"Alpha158 factor: {fname}",
            }

        # Add the single custom factor as the last one
        factors["custom_factor"] = {
            "factor_id": "custom_factor",
            "factor_name": custom_name,
            "factor_expression": self._normalize_expression(custom_expr),
            "factor_description": f"Custom mined factor: {custom_name}",
        }

        json_data = {"library_name": name, "factors": factors}
        json_dir = self.output_dir / "factor_libraries"
        json_dir.mkdir(parents=True, exist_ok=True)
        safe_name = self._safe_name(name)
        json_path = json_dir / f"{safe_name}_{uuid.uuid4().hex[:8]}.json"

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(json_data, f, ensure_ascii=False, indent=2)

        logger.debug(f"  Alpha158+1 JSON ({len(factors)} factors) created: {json_path}")
        return str(json_path)

    def _normalize_expression(self, expr: str) -> str:
        """Normalize expression to be compatible with CustomFactorCalculator."""
        if not expr:
            return expr
        expr = str(expr).strip()

        # LLMs often return "name = expression"; the calculator expects only expression.
        if "=" in expr and "==" not in expr:
            lhs, rhs = expr.split("=", 1)
            if re.fullmatch(r"[\w\s\-.()]+", lhs.strip()) and rhs.strip():
                expr = rhs.strip()

        # Field aliases without "$" are common in generated answers.
        for raw, qlib_name in {
            "open": "$open",
            "high": "$high",
            "low": "$low",
            "close": "$close",
            "volume": "$volume",
            "vwap": "$vwap",
            "return": "$return",
        }.items():
            expr = re.sub(rf"(?<![$\w]){raw}(?!\w)", qlib_name, expr, flags=re.IGNORECASE)

        # Canonicalize common TS function spellings.
        for old, new in {
            "TS_Mean": "TS_MEAN",
            "TSMean": "TS_MEAN",
            "TSStd": "TS_STD",
            "TS_STDDEV": "TS_STD",
            "TSSum": "TS_SUM",
            "TSMax": "TS_MAX",
            "TSMin": "TS_MIN",
            "TS_Rank": "TS_RANK",
            "TSRank": "TS_RANK",
            "TS_Quantile": "TS_QUANTILE",
            "ABSOLUTE": "ABS",
        }.items():
            expr = re.sub(rf"\b{re.escape(old)}\s*\(", f"{new}(", expr)

        # Replace common symbolic windows with conservative defaults.
        for name, value in {"Window": 20, "Nm": 20, "N_m": 20, "N": 20, "T": 20, "d": 20}.items():
            expr = re.sub(rf"\b{name}\b", str(value), expr)

        return expr

    def _extract_metrics(self, raw_metrics: Dict) -> Dict:
        """Extract standard metrics from raw backtest output (paper Table 1 names)."""
        metrics = {
            "IC": raw_metrics.get("IC"),
            "ICIR": raw_metrics.get("ICIR"),
            "Rank IC": raw_metrics.get("Rank IC"),
            "Rank ICIR": raw_metrics.get("Rank ICIR"),
            "IR (SHR*)": raw_metrics.get("IR (SHR*)"),
            "ARR (%)": raw_metrics.get("ARR (%)"),
            "MDD (%)": raw_metrics.get("MDD (%)"),
            "calmar_ratio": raw_metrics.get("calmar_ratio"),
        }
        if raw_metrics.get("_error"):
            metrics["_error"] = raw_metrics["_error"]
        return metrics

    @staticmethod
    def _factor_metadata(expr_info: Dict[str, str]) -> Dict[str, str | int]:
        """Carry the originating Hard question into factor-level results."""
        metadata: Dict[str, str | int] = {}
        for key in (
            "hard_question_index",
            "sample_id",
            "model_expression",
            "expression_source",
            "fallback_reason",
        ):
            if key in expr_info and expr_info[key] is not None:
                metadata[key] = expr_info[key]
        return metadata

    def _empty_metrics(self, error: str = "") -> Dict:
        """Return empty metrics with NaN values."""
        return {
            "IC": None,
            "ICIR": None,
            "Rank IC": None,
            "Rank ICIR": None,
            "IR (SHR*)": None,
            "ARR (%)": None,
            "MDD (%)": None,
            "calmar_ratio": None,
            "_error": error,
        }
