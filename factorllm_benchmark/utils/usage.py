"""Usage / token logging."""

from __future__ import annotations

import csv
import getpass
import json
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any


@dataclass
class UsageRecord:
    timestamp: str
    user: str
    stage: str
    model_name: str
    model_id: str
    sample_id: str
    question_index: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: int
    success: bool
    backend: str = "api"
    error: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class UsageSummary:
    model_name: str
    model_id: str
    request_count: int = 0
    success_count: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: int = 0

    def add(self, record: UsageRecord) -> None:
        self.request_count += 1
        if record.success:
            self.success_count += 1
        self.prompt_tokens += record.prompt_tokens
        self.completion_tokens += record.completion_tokens
        self.total_tokens += record.total_tokens
        self.latency_ms += record.latency_ms


class UsageLogger:
    def __init__(
        self,
        log_dir: str | Path,
        user: str | None = None,
        session_tag: str | None = None,
    ):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.user = user or os.getenv("BENCHMARK_USER") or getpass.getuser()
        self.session_tag = session_tag or datetime.now().strftime("%Y%m%d_%H%M%S")
        self.detail_path = self.log_dir / f"usage_{self.session_tag}.jsonl"
        self.summary_path = self.log_dir / f"summary_{self.session_tag}.csv"
        self.rolling_path = self.log_dir / "usage_all.jsonl"
        self._summaries: dict[str, UsageSummary] = {}

    def log(self, record: UsageRecord) -> None:
        line = json.dumps(asdict(record), ensure_ascii=False)
        with self.detail_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
        with self.rolling_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
        key = f"{record.stage}:{record.model_name}:{record.model_id}"
        if key not in self._summaries:
            self._summaries[key] = UsageSummary(
                model_name=record.model_name,
                model_id=record.model_id,
            )
        self._summaries[key].add(record)

    def write_summary(self, meta: dict[str, Any] | None = None) -> Path:
        rows = []
        for s in self._summaries.values():
            rows.append(
                {
                    "session": self.session_tag,
                    "user": self.user,
                    "model_name": s.model_name,
                    "model_id": s.model_id,
                    "request_count": s.request_count,
                    "success_count": s.success_count,
                    "prompt_tokens": s.prompt_tokens,
                    "completion_tokens": s.completion_tokens,
                    "total_tokens": s.total_tokens,
                    "latency_ms": s.latency_ms,
                }
            )
        if meta:
            for r in rows:
                r.update(meta)
        fieldnames = list(rows[0].keys()) if rows else ["session", "user"]
        with self.summary_path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        rollup = self.log_dir / "usage_rollup.csv"
        write_header = not rollup.exists()
        with rollup.open("a", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if write_header:
                writer.writeheader()
            writer.writerows(rows)
        return self.summary_path

    def print_summary(self) -> None:
        if not self._summaries:
            print("  用量: 本次无调用记录")
            return
        print("\n=== 用量统计 ===")
        print(f"  操作人: {self.user}")
        print(f"  明细: {self.detail_path.name}")
        print(f"  汇总: {self.summary_path.name}")
        grand = 0
        for s in self._summaries.values():
            print(
                f"  {s.model_name} ({s.model_id}): "
                f"{s.request_count} 次, "
                f"tokens={s.total_tokens:,} "
                f"(in={s.prompt_tokens:,}, out={s.completion_tokens:,}), "
                f"latency={s.latency_ms:,} ms"
            )
            grand += s.total_tokens
        print(f"  本次总计 tokens: {grand:,}")
        print(f"  Rollup (optional): {self.log_dir / 'usage_rollup.csv'}")
