#!/usr/bin/env python3
"""Rebuild summary.xlsx / summary.md / run_summary.json from an experiment directory."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from factorllm_benchmark.utils.experiment import ExperimentSession
from factorllm_benchmark.reporting.summary_excel import write_experiment_summary, write_summary_md
from factorllm_benchmark.reporting.usage_aggregate import (
    build_experiment_usage_report,
    usage_rows_for_excel,
    write_api_usage_totals,
)


def main() -> int:
    p = argparse.ArgumentParser(description="Refresh experiment summaries (usage/cost from logs).")
    p.add_argument("experiment_dir", type=Path, help="outputs/<run_id>/")
    p.add_argument(
        "--results-json",
        type=Path,
        default=None,
        help="Optional run_summary.json to preserve benchmark results (default: load if exists)",
    )
    args = p.parse_args()
    exp_dir = args.experiment_dir.expanduser().resolve()
    session = ExperimentSession.resume(exp_dir)
    run_json = args.results_json or exp_dir / ExperimentSession.SUMMARY_JSON
    if run_json.exists():
        data = json.loads(run_json.read_text(encoding="utf-8"))
        results = data.get("results") or {
            "models": session.meta.models,
            "task": session.meta.task,
            "parts": {},
        }
    else:
        results = {"models": session.meta.models, "task": session.meta.task, "parts": {}}

    usage_report = build_experiment_usage_report(session.logs_dir)
    results["usage"] = usage_report
    usage_rows = usage_rows_for_excel(usage_report)

    session.write_run_summary(results)
    write_api_usage_totals(
        session.path(ExperimentSession.API_USAGE_TOTALS_JSON),
        usage_report,
    )
    write_summary_md(
        session.path(ExperimentSession.SUMMARY_MD),
        meta=session.meta.to_dict(),
        run_results=results,
        usage_report=usage_report,
    )
    write_experiment_summary(
        session.path(ExperimentSession.SUMMARY_XLSX),
        models=list(session.meta.models),
        run_results=results,
        usage_report=usage_report,
        usage_rows=usage_rows,
    )
    print(f"Updated summaries under {exp_dir}")
    t = usage_report.get("totals") or {}
    print(f"  tokens={t.get('total_tokens', 0):,}  est_cost_cny≈{t.get('cost_cny_est')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
