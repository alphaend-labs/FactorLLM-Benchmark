"""Factor values from alpha-kernel (``factor_kernel.api``).

Expressions are read with the kernel's ``qlib_formula_v1`` source profile:
Qlib spellings (``Ref``, ``Corr``, ``IdxMax``, ``Greater``, ``Add`` / ``Sub`` /
``Mul`` / ``Div``, rolling ``Mean`` / ``Std`` / ``Max`` / ``Rank`` ...) and the
kernel's canonical names (``DELAY``, ``TS_MEAN``, ``RANK`` ...) are accepted with
their documented definitions. Any other name, a wrong argument count or a
non-literal window is rejected with a reason instead of being guessed at.
"""

from __future__ import annotations

import json
import os
import re
from importlib import metadata
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Tuple

import pandas as pd

SOURCE_PROFILE = "qlib_formula_v1"

# The Qlib cn_data bundle has no $return field; the questions define it as the
# close-to-close daily return.
_RETURN_FIELD = re.compile(r"\$return\b")
RETURN_EXPRESSION = "($close / Ref($close, 1) - 1)"


def to_kernel_expression(expression: str) -> str:
    """Expand ``$return`` into its definition; leave the rest to the kernel."""
    return _RETURN_FIELD.sub(RETURN_EXPRESSION, expression)


def provider_uri_from_config(config: Mapping[str, Any]) -> str:
    """Same lookup order as the backtest runner: env first, then ``data.provider_uri``."""
    data = config.get("data", {})
    uri = (
        os.environ.get("QLIB_DATA_DIR")
        or os.environ.get("QLIB_PROVIDER_URI")
        or data.get("provider_uri", "~/.qlib/qlib_data/cn_data")
    )
    return os.path.expanduser(uri)


def run_spec_from_config(config: Mapping[str, Any]):
    """Kernel run window from ``backtest.yaml``'s ``data`` section."""
    import factor_kernel.api as fk

    data = config.get("data", {})
    return fk.FactorRunSpec(
        provider_uri=provider_uri_from_config(config),
        market=data.get("market", "csi300"),
        start_time=str(data.get("start_time", "2016-01-01")),
        end_time=str(data.get("end_time", "2025-12-26")),
        region=data.get("region", "cn"),
    )


def kernel_build() -> str:
    """The installed alpha-kernel build: its git commit, else the package version.

    The kernel reports version 0.1.0 for every commit, and its registry
    fingerprint only covers operator metadata, so neither changes when a fix
    changes how an operator is computed.
    """
    dist = metadata.distribution("factor-kernel")
    try:
        commit = json.loads(dist.read_text("direct_url.json") or "{}")["vcs_info"]["commit_id"]
    except (KeyError, TypeError, ValueError):
        return dist.version
    return f"{dist.version}+g{commit}"


def cache_identity(config: Mapping[str, Any]) -> Dict[str, Any]:
    """What a cached factor value depends on besides its expression."""
    import factor_kernel.api as fk

    spec = run_spec_from_config(config)
    return {
        "source_profile": SOURCE_PROFILE,
        "kernel_build": kernel_build(),
        "registry_fingerprint": fk.registry_fingerprint(),
        "market": spec.market,
        "start_time": spec.start_time,
        "end_time": spec.end_time,
    }


def check_expression(expression: str) -> Optional[str]:
    """``None`` if the kernel can plan the expression, else the reason it cannot."""
    import factor_kernel.api as fk

    plan = fk.build_execution_plan(to_kernel_expression(expression), source_profile=SOURCE_PROFILE)
    if plan.evaluation_status == "blocked":
        return f"{plan.evaluation_reason_code}: {plan.evaluation_reason_detail}"
    return None


@dataclass
class KernelBatch:
    """Per-factor outcome of one kernel batch."""

    values: Dict[str, pd.Series] = field(default_factory=dict)
    errors: Dict[str, str] = field(default_factory=dict)


def evaluate_expressions(factors: List[Tuple[str, str]], config: Mapping[str, Any]) -> KernelBatch:
    """Compute ``[(name, expression), ...]`` in one kernel batch.

    Values come back as float64 Series indexed by ``(datetime, instrument)``;
    a factor the kernel rejects or fails on is reported in ``errors`` with the
    kernel's status and message.
    """
    import factor_kernel.api as fk

    out = KernelBatch()
    if not factors:
        return out
    specs = [
        fk.FactorSpec(
            factor_id=f"f{i}", factor_name=name, expression=to_kernel_expression(expression)
        )
        for i, (name, expression) in enumerate(factors)
    ]
    batch = fk.evaluate_factor_batch(
        specs, run_spec_from_config(config), source_profile=SOURCE_PROFILE
    )
    for (name, _), result in zip(factors, batch.results):
        if result.status != "success" or result.panel is None or result.panel.empty:
            out.errors[name] = f"{result.status}: {result.error or 'no values'}"
            continue
        panel = result.panel
        series = panel.set_index(["datetime", "instrument"])["factor_value"].astype("float64")
        series.name = name
        out.values[name] = series
    return out
