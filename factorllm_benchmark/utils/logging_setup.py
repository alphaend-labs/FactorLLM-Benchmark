"""Logging setup."""

from __future__ import annotations

import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Sequence, TextIO


_CONSOLE_FILE: TextIO | None = None


class _TeeStream:
    """Write to multiple text streams (terminal + console log file)."""

    def __init__(self, *streams: TextIO):
        self.streams = streams

    def write(self, data: str) -> int:
        for stream in self.streams:
            try:
                stream.write(data)
                stream.flush()
            except Exception:  # noqa: BLE001
                pass
        return len(data) if isinstance(data, str) else 0

    def flush(self) -> None:
        for stream in self.streams:
            try:
                stream.flush()
            except Exception:  # noqa: BLE001
                pass

    def isatty(self) -> bool:
        primary = self.streams[0] if self.streams else None
        return bool(primary and getattr(primary, "isatty", lambda: False)())

    @property
    def encoding(self) -> str:
        primary = self.streams[0] if self.streams else None
        return getattr(primary, "encoding", "utf-8") or "utf-8"


def setup_logging(level: str = "INFO") -> None:
    root = logging.getLogger()
    if root.handlers:
        root.setLevel(getattr(logging, level.upper(), logging.INFO))
        return
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        stream=sys.stdout,
    )


def attach_experiment_console_log(
    experiment_root: str | Path,
    *,
    task: str = "all",
    hard_stage: str = "all",
    models: Sequence[str] | None = None,
    level: str = "INFO",
    argv: Sequence[str] | None = None,
) -> Path:
    """Create ``console/<timestamp>_....log`` under the experiment dir and tee output.

    - Each CLI invocation creates a **new** file.
    - Within that process, further prints/logs are **appended** to the same file.
    - Terminal output is unchanged (tee to both stdout/stderr and the file).
    """
    global _CONSOLE_FILE

    root = Path(experiment_root).expanduser().resolve()
    console_dir = root / "console"
    console_dir.mkdir(parents=True, exist_ok=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    models = list(models or [])
    if not models:
        model_slug = "0models"
    elif len(models) == 1:
        model_slug = models[0].replace("/", "-")
    else:
        model_slug = f"{models[0].replace('/', '-')}+{len(models) - 1}"
    # Keep filename filesystem-friendly
    stage = str(hard_stage).replace("/", "-")
    filename = f"{ts}_{task}_{stage}_{model_slug}.log"
    path = console_dir / filename

    fh = path.open("a", encoding="utf-8")
    argv_list = list(argv) if argv is not None else list(sys.argv)
    header = [
        "# FactorLLM-Benchmark console capture",
        f"# started: {datetime.now().isoformat(timespec='seconds')}",
        f"# experiment: {root}",
        f"# task={task} hard_stage={hard_stage} models={','.join(models)}",
        f"# argv: {' '.join(argv_list)}",
        "#" + "-" * 60,
        "",
    ]
    fh.write("\n".join(header))
    fh.flush()

    # Capture logging via dedicated FileHandler (StreamHandler still uses original stdout)
    log_level = getattr(logging, level.upper(), logging.INFO)
    file_handler = logging.FileHandler(path, mode="a", encoding="utf-8")
    file_handler.setLevel(log_level)
    file_handler.setFormatter(
        logging.Formatter(
            "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    root = logging.getLogger()
    root.setLevel(log_level)
    # Avoid duplicate file handlers if attach is called twice
    for h in list(root.handlers):
        if isinstance(h, logging.FileHandler) and Path(getattr(h, "baseFilename", "")) == path:
            root.removeHandler(h)
            h.close()
    root.addHandler(file_handler)

    # Tee print() / raw stdout from libraries (qlib etc.)
    # Keep references to original streams so logging StreamHandler is unaffected.
    if not isinstance(sys.stdout, _TeeStream):
        sys.stdout = _TeeStream(sys.__stdout__, fh)  # type: ignore[assignment]
    if not isinstance(sys.stderr, _TeeStream):
        sys.stderr = _TeeStream(sys.__stderr__, fh)  # type: ignore[assignment]

    _CONSOLE_FILE = fh
    print(f"控制台日志: {path}")
    return path
