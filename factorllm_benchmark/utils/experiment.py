"""Per-run experiment directory under outputs/."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any


def _slug_models(models: list[str], max_len: int = 96) -> str:
    """Filesystem-safe slug from model aliases (used in outputs/<run_id>/)."""
    if not models:
        return "0models"
    parts = [m.replace("/", "-").replace("\\", "-").strip() for m in models]
    if len(parts) == 1:
        return parts[0][:max_len]
    joined = "_".join(parts)
    if len(joined) <= max_len:
        return joined
    head = parts[0]
    return f"{head}+{len(parts) - 1}"[:max_len]


def make_run_id(*, task: str, models: list[str], ts: str | None = None) -> str:
    ts = ts or datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{ts}_{task}_{_slug_models(models)}"


@dataclass
class ExperimentMeta:
    run_id: str
    created_at: str
    task: str
    hard_stage: str
    models: list[str]
    judge_model: str | None = None
    user: str | None = None
    dry_run: bool = False
    skip_backtest: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ExperimentSession:
    """One CLI invocation -> one timestamped directory under outputs/."""

    MANIFEST = "manifest.json"
    SUMMARY_JSON = "run_summary.json"
    SUMMARY_MD = "summary.md"
    SUMMARY_XLSX = "summary.xlsx"
    API_USAGE_TOTALS_JSON = "api_usage_totals.json"

    def __init__(self, root: Path, meta: ExperimentMeta):
        self.root = root.resolve()
        self.meta = meta

    @classmethod
    def create(
        cls,
        outputs_root: str | Path,
        *,
        task: str,
        hard_stage: str,
        models: list[str],
        judge_model: str | None = None,
        user: str | None = None,
        dry_run: bool = False,
        skip_backtest: bool = False,
        extra: dict[str, Any] | None = None,
    ) -> "ExperimentSession":
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_id = make_run_id(task=task, models=models, ts=ts)
        root = Path(outputs_root) / run_id
        root.mkdir(parents=True, exist_ok=False)
        meta = ExperimentMeta(
            run_id=run_id,
            created_at=datetime.now().isoformat(timespec="seconds"),
            task=task,
            hard_stage=hard_stage,
            models=list(models),
            judge_model=judge_model,
            user=user,
            dry_run=dry_run,
            skip_backtest=skip_backtest,
            extra=extra or {},
        )
        session = cls(root, meta)
        session._write_manifest()
        session._write_readme_stub()
        return session

    @classmethod
    def resume(cls, path: str | Path) -> "ExperimentSession":
        root = Path(path).expanduser().resolve()
        manifest = root / cls.MANIFEST
        if not manifest.exists():
            raise FileNotFoundError(
                f"Not a valid experiment directory (missing manifest.json): {root}"
            )
        data = json.loads(manifest.read_text(encoding="utf-8"))
        meta = ExperimentMeta(
            **{k: data[k] for k in ExperimentMeta.__dataclass_fields__ if k in data}
        )
        return cls(root, meta)

    def _write_manifest(self) -> None:
        path = self.root / self.MANIFEST
        path.write_text(
            json.dumps(self.meta.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def _write_readme_stub(self) -> None:
        lines = [
            f"# Experiment `{self.meta.run_id}`",
            "",
            f"- Created: {self.meta.created_at}",
            f"- Task: `{self.meta.task}` (hard_stage=`{self.meta.hard_stage}`)",
            f"- Models: {', '.join(self.meta.models)}",
            "",
            "Artifacts in this folder belong **only** to this run.",
            "",
            "| File | Description |",
            "|------|-------------|",
            "| `summary.xlsx` | Single spreadsheet: per-model metrics + `usage_by_stage` |",
            "| `summary.md` | Human-readable summary |",
            "| `run_summary.json` | Machine-readable summary |",
            "| `api_usage_totals.json` | Total API tokens and estimated cost (CNY) |",
            "| `easy/details.json` | Easy task details |",
            "| `medium/details.json` | Medium task details |",
            "| `hard/stage1/answers.json` | Hard stage-1 answers |",
            "| `logs/usage.jsonl` | API usage log (optional) |",
            "| `console/*.log` | Per-invocation terminal capture (for debug) |",
            "",
        ]
        (self.root / "README.md").write_text("\n".join(lines), encoding="utf-8")

    @property
    def logs_dir(self) -> Path:
        d = self.root / "logs"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def path(self, *parts: str) -> Path:
        p = self.root.joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def write_run_summary(self, results: dict[str, Any]) -> Path:
        out = self.path(self.SUMMARY_JSON)
        payload = {
            "meta": self.meta.to_dict(),
            "results": results,
        }
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return out
