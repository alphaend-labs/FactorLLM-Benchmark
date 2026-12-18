"""Single summary workbook per experiment run."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from ..scoring.hard_metrics import completeness_to_pct


def write_experiment_summary(
    path: str | Path,
    *,
    models: list[str],
    run_results: dict[str, Any],
    usage_report: dict[str, Any] | None = None,
    usage_rows: list[dict[str, Any]] | None = None,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    overview_rows = []
    for model in models:
        row: dict[str, Any] = {"model": model}
        easy_part = run_results.get("parts", {}).get("easy", {})
        em = easy_part.get("models", {}).get(model, {})
        if em:
            row["easy_accuracy_pct"] = round(float(em.get("accuracy", 0) or 0), 2)
            row["easy_evaluated"] = em.get("evaluated", 0)
            row["easy_errors"] = em.get("errors", 0)

        medium_part = run_results.get("parts", {}).get("medium", {})
        mm = medium_part.get("models", {}).get(model, {})
        if mm:
            row["medium_accuracy_pct"] = round(float(mm.get("accuracy", 0) or 0), 2)
            row["medium_evaluated"] = mm.get("evaluated", 0)
            row["medium_errors"] = mm.get("errors", 0)

        hard = run_results.get("parts", {}).get("hard", {})
        comp = hard.get("completeness", {}).get("models", {}).get(model, {})
        if comp:
            pct = comp.get("avg_pct")
            if pct is None and comp.get("avg_score") is not None:
                pct = completeness_to_pct(float(comp.get("avg_score", 0) or 0))
            if pct is None and comp.get("avg_total") is not None:
                # Legacy run summaries stored a 0–35 raw total.
                pct = completeness_to_pct(float(comp.get("avg_total", 0) or 0), max_score=35)
            row["completeness_avg_pct"] = round(float(pct or 0), 2)
        expl = hard.get("explainability", {}).get("models", {}).get(model, {})
        if expl:
            row["explainability_avg_score"] = round(float(expl.get("avg_score", 0) or 0), 2)
        prof = hard.get("profitability", {})
        pm = prof.get("models", {}).get(model, {}) if prof else {}
        if "valid_factors" in pm:
            row["valid_factors"] = pm["valid_factors"]
            row["answered"] = pm.get("answered", 0)
        if prof:
            bt = prof.get("backtest_summary", {}).get(model, {})
            for k, v in bt.items():
                if k != "model":
                    row[f"backtest_{k}"] = v
        overview_rows.append(row)

    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        pd.DataFrame(overview_rows).to_excel(writer, sheet_name="overview", index=False)
        if usage_rows:
            pd.DataFrame(usage_rows).to_excel(writer, sheet_name="usage_by_stage", index=False)
        elif usage_report:
            from .usage_aggregate import usage_rows_for_excel

            pd.DataFrame(usage_rows_for_excel(usage_report)).to_excel(
                writer, sheet_name="usage_by_stage", index=False
            )

        hard = run_results.get("parts", {}).get("hard", {})
        bt_rows = hard.get("profitability", {}).get("backtest_rows", {})
        if bt_rows.get("full_library"):
            pd.DataFrame(bt_rows["full_library"]).to_excel(
                writer, sheet_name="bt_full_library", index=False
            )
        if bt_rows.get("incremental"):
            pd.DataFrame(bt_rows["incremental"]).to_excel(
                writer, sheet_name="bt_incremental", index=False
            )
        if bt_rows.get("single_factor"):
            pd.DataFrame(bt_rows["single_factor"]).to_excel(
                writer, sheet_name="bt_single_factor", index=False
            )

    return path


def _scored_suffix(s: dict[str, Any]) -> str:
    """``, scored=N`` plus the rows left unscored, for judge stages."""
    if "scored" not in s:  # run summaries written before full-file averages
        return ""
    parts = [f"scored={s['scored']}"]
    for key in ("answer_errors", "judge_errors", "pending"):
        if s.get(key):
            parts.append(f"{key}={s[key]}")
    return ", " + ", ".join(parts)


def write_summary_md(
    path: str | Path,
    *,
    meta: dict[str, Any],
    run_results: dict[str, Any],
    usage_report: dict[str, Any] | None = None,
) -> Path:
    path = Path(path)
    lines = [
        f"# Run `{meta.get('run_id', '')}`",
        "",
        f"- **Task**: {meta.get('task')} / hard_stage={meta.get('hard_stage')}",
        f"- **Models**: {', '.join(meta.get('models', []))}",
        f"- **Created**: {meta.get('created_at')}",
        "",
        "## Easy",
        "",
    ]
    easy = run_results.get("parts", {}).get("easy", {})
    for model, s in easy.get("models", {}).items():
        lines.append(
            f"- **{model}**: accuracy={s.get('accuracy', 0):.1f}%, "
            f"evaluated={s.get('evaluated', 0)}, errors={s.get('errors', 0)}"
        )
    medium = run_results.get("parts", {}).get("medium", {})
    if medium:
        lines.extend(["", "## Medium", ""])
        for model, s in medium.get("models", {}).items():
            lines.append(
                f"- **{model}**: accuracy={s.get('accuracy', 0):.1f}%, "
                f"evaluated={s.get('evaluated', 0)}, errors={s.get('errors', 0)}"
            )
    hard = run_results.get("parts", {}).get("hard", {})
    if hard:
        lines.extend(["", "## Hard", ""])
        if "stage1" in hard:
            lines.append("### Stage1 (answers collected)")
            for model, s in hard["stage1"].get("models", {}).items():
                lines.append(
                    f"- **{model}**: new={s.get('new', 0)}, skipped={s.get('skipped', 0)}, "
                    f"errors={s.get('errors', 0)}"
                )
        if "completeness" in hard:
            lines.append("### Completeness")
            for model, s in hard["completeness"].get("models", {}).items():
                pct = s.get("avg_pct")
                if pct is None and s.get("avg_score") is not None:
                    pct = completeness_to_pct(float(s.get("avg_score", 0) or 0))
                if pct is None and s.get("avg_total") is not None:
                    # Legacy run summaries stored a 0–35 raw total.
                    pct = completeness_to_pct(float(s.get("avg_total", 0) or 0), max_score=35)
                lines.append(
                    f"- **{model}**: completeness={float(pct or 0):.2f}%" + _scored_suffix(s)
                )
        if "explainability" in hard:
            lines.append("### Explainability")
            for model, s in hard["explainability"].get("models", {}).items():
                lines.append(
                    f"- **{model}**: avg_score={s.get('avg_score', 0):.2f}/100" + _scored_suffix(s)
                )
        if "profitability" in hard:
            lines.append("### Profitability")
            for model, s in hard["profitability"].get("models", {}).items():
                if "valid_factors" not in s:  # run summaries written before the status column
                    lines.append(
                        f"- **{model}**: extract_new={s.get('new', 0)}, "
                        f"skipped={s.get('skipped', 0)}"
                    )
                    continue
                statuses = ", ".join(f"{k}={v}" for k, v in s.get("by_status", {}).items())
                lines.append(
                    f"- **{model}**: valid_factors={s['valid_factors']}/{s.get('answered', 0)}"
                    + (f" ({statuses})" if statuses else "")
                )
    usage_report = usage_report or run_results.get("usage")
    if usage_report and usage_report.get("by_stage"):
        lines.extend(["", "## Usage & estimated cost", ""])
        lines.append(f"- Pricing: `{usage_report.get('pricing_config', '')}`")
        if usage_report.get("note"):
            lines.append(f"- Note: {usage_report['note']}")
        lines.append("")
        lines.append("| Stage | Model | Tokens (in/out/total) | Est. cost (CNY) |")
        lines.append("|-------|-------|------------------------|-----------------|")
        for r in usage_report["by_stage"]:
            if r.get("backend") == "local":
                continue
            cost = r.get("cost_cny_est")
            cost_s = f"≈ {cost}" if cost is not None else "—"
            if r.get("cost_currency") == "USD" and r.get("cost_native") is not None:
                cost_s = f"≈ {r['cost_native']} USD (≈ {cost} CNY)"
            lines.append(
                f"| {r.get('stage_label', r.get('stage'))} | {r.get('model_name')} | "
                f"{r.get('prompt_tokens', 0):,} / {r.get('completion_tokens', 0):,} / "
                f"{r.get('total_tokens', 0):,} | {cost_s} |"
            )
        t = usage_report.get("totals") or {}
        lines.append(
            f"| **TOTAL** | | {t.get('prompt_tokens', 0):,} / {t.get('completion_tokens', 0):,} / "
            f"{t.get('total_tokens', 0):,} | **≈ {t.get('cost_cny_est', 0)} CNY** |"
        )
    lines.extend(["", "See `summary.xlsx` (sheet `usage_by_stage`) for tabular metrics.", ""])
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
