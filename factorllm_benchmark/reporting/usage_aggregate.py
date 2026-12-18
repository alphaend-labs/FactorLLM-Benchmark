"""Aggregate experiment usage logs and estimate API costs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from ..utils.config import project_root

STAGE_LABELS: dict[str, str] = {
    "easy": "Easy",
    "medium": "Medium",
    "hard_stage1": "Hard Stage1",
    "hard_completeness": "Hard Completeness (Judge)",
    "hard_explainability": "Hard Explainability (Judge)",
}

_PRICING_CACHE: dict[str, Any] | None = None


def load_api_pricing(path: str | Path | None = None) -> dict[str, Any]:
    global _PRICING_CACHE
    if _PRICING_CACHE is not None and path is None:
        return _PRICING_CACHE
    p = Path(path) if path else project_root() / "configs" / "api_pricing.yaml"
    if not p.exists():
        data: dict[str, Any] = {"fx_usd_to_cny": 7.25, "bailian": {}, "deepseek": {}}
    else:
        with p.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
    if path is None:
        _PRICING_CACHE = data
    return data


def load_experiment_usage_records(logs_dir: str | Path) -> list[dict[str, Any]]:
    logs_dir = Path(logs_dir)
    path = logs_dir / "usage_all.jsonl"
    if not path.exists():
        paths = sorted(logs_dir.glob("usage_*.jsonl"))
        path = paths[0] if paths else None
    if path is None or not path.exists():
        return []
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def _normalize_model_id(model_id: str) -> str:
    return (model_id or "").strip().lower()


def _lookup_price(
    pricing: dict[str, Any],
    *,
    backend: str,
    model_id: str,
    model_name: str,
) -> tuple[dict[str, float] | None, str | None, str | None]:
    """Return ({input, output} per million), currency, provider name."""
    if backend == "local":
        return None, None, None

    mid = _normalize_model_id(model_id)
    mname = _normalize_model_id(model_name.replace("_", "-"))

    for provider in ("bailian", "deepseek"):
        block = pricing.get(provider) or {}
        table = (block.get("per_million_tokens") or {}) if isinstance(block, dict) else {}
        currency = block.get("currency", "CNY")
        for key, rates in table.items():
            k = _normalize_model_id(key)
            if mid == k or mid.startswith(k) or mname == k or mname.replace(".", "-") == k:
                if isinstance(rates, dict) and "input" in rates and "output" in rates:
                    return (
                        {"input": float(rates["input"]), "output": float(rates["output"])},
                        str(currency),
                        provider,
                    )

    # Heuristic: DashScope-compatible IDs → bailian table miss → no cost
    if "deepseek" in mid or "deepseek" in mname:
        block = pricing.get("deepseek") or {}
        table = block.get("per_million_tokens") or {}
        default = table.get("deepseek-v4-pro")
        if isinstance(default, dict):
            return (
                {"input": float(default["input"]), "output": float(default["output"])},
                block.get("currency", "USD"),
                "deepseek",
            )
    return None, None, None


def _estimate_cost(
    prompt_tokens: int,
    completion_tokens: int,
    rates: dict[str, float],
    currency: str,
    fx_usd_to_cny: float,
) -> dict[str, Any]:
    native = (prompt_tokens / 1_000_000) * rates["input"] + (completion_tokens / 1_000_000) * rates[
        "output"
    ]
    out: dict[str, Any] = {
        "cost_native": round(native, 6),
        "cost_currency": currency,
    }
    if currency.upper() == "USD":
        out["cost_cny_est"] = round(native * fx_usd_to_cny, 4)
    else:
        out["cost_cny_est"] = round(native, 4)
    return out


def build_experiment_usage_report(
    logs_dir: str | Path,
    pricing: dict[str, Any] | None = None,
) -> dict[str, Any]:
    pricing = pricing or load_api_pricing()
    fx = float(pricing.get("fx_usd_to_cny") or 7.25)
    records = load_experiment_usage_records(logs_dir)

    # stage -> model_key -> aggregates
    buckets: dict[str, dict[str, dict[str, Any]]] = {}
    for rec in records:
        if not rec.get("success", True):
            continue
        stage = str(rec.get("stage") or "unknown")
        model_name = str(rec.get("model_name") or "")
        model_id = str(rec.get("model_id") or model_name)
        backend = str(rec.get("backend") or "api")
        key = f"{model_name}|{model_id}|{backend}"
        stage_bucket = buckets.setdefault(stage, {})
        row = stage_bucket.setdefault(
            key,
            {
                "stage": stage,
                "stage_label": STAGE_LABELS.get(stage, stage),
                "model_name": model_name,
                "model_id": model_id,
                "backend": backend,
                "request_count": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
            },
        )
        row["request_count"] += 1
        row["prompt_tokens"] += int(rec.get("prompt_tokens") or 0)
        row["completion_tokens"] += int(rec.get("completion_tokens") or 0)
        row["total_tokens"] += int(rec.get("total_tokens") or 0)

    by_stage: list[dict[str, Any]] = []
    totals = {
        "request_count": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "cost_cny_est": 0.0,
    }

    for stage in sorted(
        buckets.keys(),
        key=lambda s: list(STAGE_LABELS.keys()).index(s) if s in STAGE_LABELS else 999,
    ):
        for row in buckets[stage].values():
            rates, currency, provider = _lookup_price(
                pricing,
                backend=row["backend"],
                model_id=row["model_id"],
                model_name=row["model_name"],
            )
            if rates and currency:
                cost = _estimate_cost(
                    row["prompt_tokens"],
                    row["completion_tokens"],
                    rates,
                    currency,
                    fx,
                )
                row["pricing_provider"] = provider
                row["pricing_currency"] = currency
                row["unit_input_per_million"] = rates["input"]
                row["unit_output_per_million"] = rates["output"]
                row.update(cost)
            else:
                row["pricing_provider"] = None
                row["pricing_currency"] = None
                row["cost_native"] = None
                row["cost_cny_est"] = None

            totals["request_count"] += row["request_count"]
            totals["prompt_tokens"] += row["prompt_tokens"]
            totals["completion_tokens"] += row["completion_tokens"]
            totals["total_tokens"] += row["total_tokens"]
            if row.get("cost_cny_est") is not None:
                totals["cost_cny_est"] = round(
                    totals["cost_cny_est"] + float(row["cost_cny_est"]), 4
                )

            by_stage.append(dict(row))

    totals["cost_cny_est"] = round(totals["cost_cny_est"], 4)
    pricing_path = project_root() / "configs" / "api_pricing.yaml"
    try:
        pricing_display = str(pricing_path.relative_to(project_root()))
    except ValueError:
        pricing_display = str(pricing_path)
    return {
        "pricing_config": pricing_display,
        "fx_usd_to_cny": fx,
        "note": "Costs are estimates from list prices (cache-miss input); local models have no cost row.",
        "by_stage": by_stage,
        "totals": totals,
    }


def usage_rows_for_excel(usage_report: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for r in usage_report.get("by_stage", []):
        rows.append(
            {
                "stage": r.get("stage_label") or r.get("stage"),
                "model_name": r.get("model_name"),
                "model_id": r.get("model_id"),
                "backend": r.get("backend"),
                "requests": r.get("request_count"),
                "prompt_tokens": r.get("prompt_tokens"),
                "completion_tokens": r.get("completion_tokens"),
                "total_tokens": r.get("total_tokens"),
                "cost_native": r.get("cost_native"),
                "cost_currency": r.get("cost_currency"),
                "cost_cny_est": r.get("cost_cny_est"),
            }
        )
    t = usage_report.get("totals") or {}
    if rows:
        rows.append(
            {
                "stage": "TOTAL",
                "model_name": "",
                "model_id": "",
                "backend": "",
                "requests": t.get("request_count"),
                "prompt_tokens": t.get("prompt_tokens"),
                "completion_tokens": t.get("completion_tokens"),
                "total_tokens": t.get("total_tokens"),
                "cost_native": None,
                "cost_currency": "",
                "cost_cny_est": t.get("cost_cny_est"),
            }
        )
    return rows


JUDGE_STAGES = {
    "hard_completeness",
    "hard_explainability",
}


def api_usage_totals_payload(usage_report: dict[str, Any]) -> dict[str, int | float | None]:
    """Return the four-field per-experiment billing snapshot.

    ``other_*`` covers evaluated-model calls (Easy and Hard Stage1), while
    ``judge_*`` covers the three Hard judge/extraction stages. Local-model
    usage is deliberately represented as null in the final compact file.
    """
    other_tokens = 0
    other_cost = 0.0
    judge_tokens = 0
    judge_cost = 0.0
    other_api_seen = False
    judge_api_seen = False
    other_cost_known = True
    judge_cost_known = True

    for row in usage_report.get("by_stage", []):
        tokens = int(row.get("total_tokens") or 0)
        cost = row.get("cost_cny_est")
        is_api = str(row.get("backend") or "api").lower() != "local"
        if str(row.get("stage") or "") in JUDGE_STAGES:
            judge_tokens += tokens
            if is_api:
                judge_api_seen = True
                if cost is not None:
                    judge_cost += float(cost)
                else:
                    judge_cost_known = False
        else:
            if is_api:
                other_api_seen = True
                other_tokens += tokens
                if cost is not None:
                    other_cost += float(cost)
                else:
                    other_cost_known = False

    return {
        "other_tokens": other_tokens if other_api_seen else None,
        "other_cost_cny": (round(other_cost, 4) if other_api_seen and other_cost_known else None),
        "deepseek_v4_pro_judge_tokens": judge_tokens if judge_api_seen else None,
        "deepseek_v4_pro_judge_cost_cny": (
            round(judge_cost, 4) if judge_api_seen and judge_cost_known else None
        ),
    }


def write_api_usage_totals(path: str | Path, usage_report: dict[str, Any]) -> Path:
    """Write ``api_usage_totals.json`` with only total_tokens and cost_cny."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(api_usage_totals_payload(usage_report), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return out
