"""Golden-file regression tests for the runners.

Runs the real CLI end to end (Easy, Medium, Hard stage 1, both judges,
profitability) with fake model clients and a fake backtest adapter, then
compares every output file against tests/golden/runner_regression/.

The fakes are deterministic and exercise each branch the runners have:
correct / reformatted / wrong / failing answers, answers with and without a
<factor> tag, judge replies that are valid, out of range or not JSON, an API
judge (chat_json) and a local judge (chat + extract_json).

The goldens pin down current behaviour, including the scoring rules settled
in issue #7: failed calls are retried on resume and never scored, and
averages cover the whole result file. A change that alters any output must
update the goldens on purpose:

    UPDATE_GOLDEN=1 uv run pytest tests/test_runner_regression.py
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import openpyxl
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from factorllm_benchmark import cli
from factorllm_benchmark.data.easy import load_easy_benchmark
from factorllm_benchmark.data.hard import load_hard_benchmark
from factorllm_benchmark.data.medium import load_medium_benchmark
from factorllm_benchmark.llm.api_client import APIModelClient
from factorllm_benchmark.llm.base import BaseModelClient, ChatResult
from factorllm_benchmark.prompts.medium import build_medium_prompt
from factorllm_benchmark.runners import (
    formula_runner,
    hard_completeness,
    hard_explainability,
    hard_profitability,
    hard_stage1,
)

GOLDEN_DIR = ROOT / "tests" / "golden" / "runner_regression"
UPDATE = os.environ.get("UPDATE_GOLDEN") == "1"

SUBSET_ROWS = 10  # questions kept from each workbook
MODELS = ["fake-a", "fake-b"]
API_JUDGE = "fake-judge"
LOCAL_JUDGE = "fake-local-judge"


def _h(text: str) -> int:
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest(), 16)


def _number(sample_id: str) -> int:
    return int(re.findall(r"\d+", sample_id)[-1])


# --------------------------------------------------------------------------- fakes


class Responder:
    """Maps a request to a scripted reply; raises to simulate an API failure."""

    def __init__(self, data: dict[str, Path]) -> None:
        easy = load_easy_benchmark(data["easy_data"])
        medium = load_medium_benchmark(data["medium_data"])
        hard = load_hard_benchmark(data["hard_data"])
        self.formula: dict[str, tuple[int, str]] = {}
        for _, row in easy.iterrows():
            key = str(row["query"]).strip()
            self.formula[key] = (_number(str(row["sample_id"])), str(row["reference_expression"]))
        for _, row in medium.iterrows():
            key = build_medium_prompt(row["query"])
            self.formula[key] = (_number(str(row["sample_id"])), str(row["reference_expression"]))
        self.hard = {
            str(row["query"]).strip(): pos + 1 for pos, (_, row) in enumerate(hard.iterrows())
        }

    def reply(self, model: str, messages: list[dict[str, str]]) -> str:
        user = messages[-1]["content"]
        system = messages[0]["content"] if messages[0]["role"] == "system" else ""
        shift = MODELS.index(model) if model in MODELS else 0

        if user in self.formula:
            n, reference = self.formula[user]
            case = (n + shift) % 4
            if case == 0:
                return f"思考过程略。\n最终答案：{reference}"
            if case == 1:
                return f"<think>先写一个草稿 $close</think>\n答案：({reference})"
            if case == 2:
                return "答案：Rank($volume, 5) - $open"
            raise RuntimeError(f"fake API failure for {model}")

        if user.strip() in self.hard:
            q = self.hard[user.strip()]
            case = (q + shift) % 4
            if case == 0:
                return (
                    f"<think>草稿</think>因子思路……\n"
                    f"<factor>Mean($close, {q + 2}) / $close</factor>"
                )
            if case == 1:
                return f"只给出了思路，没有表达式（题 {q}）。"
            if case == 2:
                return f"<factor>Rank(Corr($close, $volume, {q + 5}), 1)</factor>\n解释略。"
            raise RuntimeError(f"fake API failure for {model}")

        # Judges: the system prompt tells completeness from explainability.
        kind = "completeness" if "completeness" in system else "explainability"
        h = _h(user)
        if h % 9 == 0:
            return "抱歉，我无法按 JSON 输出。"
        score = h % 130 - 10  # includes out-of-range values to exercise clamping
        return json.dumps(
            {
                "row_id": h % 1000,
                f"{kind}_score": score,
                f"{kind}_short_analysis": f"{kind} 评语 {h % 97}",
            },
            ensure_ascii=False,
        )


def _usage(messages: list[dict[str, str]], content: str) -> dict[str, int]:
    prompt = sum(len(m["content"]) for m in messages) // 4
    completion = len(content) // 4
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "latency_ms": 7,
    }


class FakeAPIClient(APIModelClient):
    """Takes the APIModelClient branches (chat_json) without any network."""

    def __init__(self, name: str, responder: Responder):  # noqa: D107 - no super().__init__
        self.name = name
        self.model_id = f"fake-id/{name}"
        self.backend = "api"
        self.temperature = 0.0
        self.max_tokens = 16384
        self.force_temperature = False
        self.cache_dir = None
        self._responder = responder

    def chat(self, messages, temperature=None, max_tokens=None, **kwargs) -> ChatResult:
        content = self._responder.reply(self.name, messages)
        return ChatResult(content=content, finish_reason="stop", **_usage(messages, content))


class FakeLocalClient(BaseModelClient):
    """Takes the non-API branches (chat + extract_json)."""

    def __init__(self, name: str, responder: Responder):
        self.name = name
        self.model_id = f"fake-local-id/{name}"
        self.backend = "local"
        self._responder = responder

    def chat(self, messages, **kwargs) -> ChatResult:
        content = self._responder.reply(self.name, messages)
        return ChatResult(content=content, finish_reason="stop", **_usage(messages, content))


class FakeBacktestAdapter:
    """Returns metrics derived from the expressions it receives."""

    def __init__(self, backtest_config_path=None, output_dir=None):
        pass

    @staticmethod
    def _metrics(key: str) -> dict[str, float]:
        h = _h(key)
        return {"IC": (h % 1000) / 10000, "ICIR": (h % 777) / 1000, "ARR (%)": (h % 300) / 10}

    def run_full_library(self, expressions, model):
        joined = "|".join(e["expression"] for e in expressions)
        return self._metrics(f"{model}:{joined}")

    def _per_factor(self, expressions, model, tag):
        return [
            {
                "hard_question_index": e["hard_question_index"],
                "sample_id": e["sample_id"],
                "factor_name": e["name"],
                "expression": e["expression"],
                "model_expression": e["model_expression"],
                "expression_source": e["expression_source"],
                "fallback_reason": e["fallback_reason"],
                "metrics": self._metrics(f"{tag}:{model}:{e['expression']}"),
            }
            for e in expressions
        ]

    def run_incremental(self, expressions, model):
        return self._per_factor(expressions, model, "incremental")

    def run_single_factor(self, expressions, model):
        return self._per_factor(expressions, model, "single")


# --------------------------------------------------------------------------- harness


@pytest.fixture(scope="module")
def subset_data(tmp_path_factory) -> dict[str, Path]:
    """The benchmark files cut to their first SUBSET_ROWS questions."""
    out = tmp_path_factory.mktemp("data")
    paths = {}
    for tier in ("easy", "medium", "hard"):
        lines = (ROOT / "data" / f"{tier}.jsonl").read_text(encoding="utf-8").splitlines()
        paths[f"{tier}_data"] = out / f"{tier}.jsonl"
        paths[f"{tier}_data"].write_text("\n".join(lines[:SUBSET_ROWS]) + "\n", encoding="utf-8")
    return paths


@pytest.fixture
def bench(tmp_path, monkeypatch, subset_data):
    """Isolated config, outputs dir, fakes and restored global state."""
    env_before = dict(os.environ)
    handlers_before = list(logging.getLogger().handlers)
    level_before = logging.getLogger().level
    monkeypatch.setattr(sys, "stdout", sys.stdout)
    monkeypatch.setattr(sys, "stderr", sys.stderr)
    monkeypatch.setenv("FACTORLLM_CACHE_ROOT", str(tmp_path / "cache_root"))
    monkeypatch.setenv("BENCHMARK_USER", "regression")

    config = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    base = {"backend": "api", "api_key": "unused", "api_base": "http://fake.invalid"}
    for alias in [*MODELS, API_JUDGE, LOCAL_JUDGE]:
        config["llm"][alias] = {**base, "name": alias, "model": f"fake-id/{alias}"}
    config["models"] = list(MODELS)
    config["judge_model"] = API_JUDGE
    config["paths"]["output_dir"] = str(tmp_path / "outputs")
    config["paths"]["cache_dir"] = str(tmp_path / "cache")
    config["paths"]["log_dir"] = str(tmp_path / "logs")
    config["paths"].update({k: str(v) for k, v in subset_data.items()})
    for tier in ("easy", "medium"):
        config[tier]["delay"] = 0  # per-call API rate limiting
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")

    responder = Responder(subset_data)

    def fake_create_client(config, model_name, cache_subdir=None):
        cls = FakeLocalClient if model_name == LOCAL_JUDGE else FakeAPIClient
        return cls(model_name, responder)

    for module in (formula_runner, hard_stage1, hard_completeness, hard_explainability):
        monkeypatch.setattr(module, "create_client", fake_create_client)
    monkeypatch.setattr(hard_profitability, "BacktestAdapter", FakeBacktestAdapter)

    def run(*args: str) -> Path:
        assert cli.main(["--config", str(config_path), "--user", "regression", *args]) == 0
        (run_dir,) = (tmp_path / "outputs").iterdir()
        return run_dir

    yield run, tmp_path

    root = logging.getLogger()
    for h in list(root.handlers):
        if h not in handlers_before:
            root.removeHandler(h)
            h.close()
    root.setLevel(level_before)
    os.environ.clear()
    os.environ.update(env_before)


_TIME_PATTERNS = [
    (re.compile(r"\d{8}_\d{6}"), "<TS>"),
    (re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(\.\d+)?"), "<TIME>"),
]


def _normalise(value: Any, roots: list[tuple[str, str]]) -> Any:
    if isinstance(value, dict):
        return {k: _normalise(v, roots) for k, v in value.items()}
    if isinstance(value, list):
        return [_normalise(v, roots) for v in value]
    if isinstance(value, str):
        for root, label in roots:
            value = value.replace(root, label)
        for pattern, repl in _TIME_PATTERNS:
            value = pattern.sub(repl, value)
        if len(value) > 160:  # benchmark text: keep a digest, not the prose
            digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]
            return f"<{len(value)} chars sha256:{digest}>"
        return value
    if isinstance(value, float) and value != value:
        return "NaN"
    return value


def _read(path: Path) -> Any:
    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if path.suffix == ".xlsx":
        wb = openpyxl.load_workbook(path, read_only=True)
        return {ws.title: [list(r) for r in ws.iter_rows(values_only=True)] for ws in wb}
    return path.read_text(encoding="utf-8").splitlines()


def snapshot(run_dir: Path, tmp_path: Path) -> dict[str, Any]:
    files = sorted(
        p
        for p in run_dir.rglob("*")
        if p.is_file() and "console" not in p.relative_to(run_dir).parts
    )
    rel = {str(p.relative_to(run_dir)): p for p in files}
    roots = [(str(tmp_path), "<TMP>"), (str(tmp_path.parent), "<PYTEST_TMP>")]
    return {name: _normalise(_read(p), roots) for name, p in rel.items()}


def check_golden(name: str, snap: dict[str, Any]) -> None:
    path = GOLDEN_DIR / f"{name}.json"
    text = json.dumps(snap, ensure_ascii=False, indent=1, sort_keys=True, default=str) + "\n"
    if UPDATE or not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        if not UPDATE:
            pytest.fail(f"golden file created: {path}; rerun to compare")
        return
    expected = json.loads(path.read_text(encoding="utf-8"))
    actual = json.loads(text)
    problems = [
        f"{key}: {_first_difference(expected.get(key), actual.get(key))}"
        for key in sorted(set(expected) | set(actual))
        if expected.get(key) != actual.get(key)
    ]
    if problems:
        pytest.fail(
            f"outputs differ from {path.relative_to(ROOT)} "
            "(UPDATE_GOLDEN=1 to accept on purpose):\n  " + "\n  ".join(problems),
            pytrace=False,
        )


def _first_difference(expected: Any, actual: Any, where: str = "") -> str:
    if isinstance(expected, dict) and isinstance(actual, dict):
        for k in sorted(set(expected) | set(actual), key=str):
            if expected.get(k, "<missing>") != actual.get(k, "<missing>"):
                return _first_difference(
                    expected.get(k, "<missing>"), actual.get(k, "<missing>"), f"{where}/{k}"
                )
    if isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            return f"{where or '/'}: length {len(expected)} -> {len(actual)}"
        for i, (x, y) in enumerate(zip(expected, actual)):
            if x != y:
                return _first_difference(x, y, f"{where}[{i}]")
    return f"{where or '/'}: {str(expected)[:80]!r} -> {str(actual)[:80]!r}"


# --------------------------------------------------------------------------- tests


def test_all_tiers_fresh_run(bench):
    """One invocation over questions 1-8 of every tier, API judge, fake backtest."""
    run, tmp = bench
    run_dir = run("--task", "all", "--start", "1", "--end", "8")
    check_golden("all_fresh", snapshot(run_dir, tmp))


def test_hard_local_judge(bench):
    """Hard tier with a non-API judge (chat + extract_json branch), backtest skipped."""
    run, tmp = bench
    run_dir = run(
        "--task", "hard", "--start", "1", "--end", "8",
        "--judge-model", LOCAL_JUDGE, "--skip-backtest",
    )  # fmt: skip
    check_golden("hard_local_judge", snapshot(run_dir, tmp))


def test_resume_in_two_parts_then_noop(bench):
    """Questions 1-4, then 5-8 with --resume-dir, then 5-8 again (nothing new).

    Pins the issue #7 behaviour: after each invocation the summary averages
    cover only the questions processed in that invocation.
    """
    run, tmp = bench
    run_dir = run("--task", "all", "--start", "1", "--end", "4", "--skip-backtest")
    snaps = {"1_first_half": snapshot(run_dir, tmp)}
    resume = ("--resume-dir", str(run_dir), "--task", "all", "--skip-backtest")
    run(*resume, "--start", "5", "--end", "8")
    snaps["2_second_half"] = snapshot(run_dir, tmp)
    run(*resume, "--start", "5", "--end", "8")
    snaps["3_noop"] = snapshot(run_dir, tmp)
    check_golden("resume_two_parts", snaps)


STAGE_FILES = [
    "easy/details.json",
    "medium/details.json",
    "hard/stage1/answers.json",
    "hard/stage2_completeness/scores.json",
    "hard/stage2_explainability/scores.json",
    "hard/stage2_profitability/extracted.json",
]


def _rows_by_sample(path: Path) -> dict[str, dict[str, Any]]:
    """Rows keyed by sample_id; NaN (a missing value read back by pandas) as None."""

    def clean(v: Any) -> Any:
        return None if isinstance(v, float) and v != v else v

    rows = json.loads(path.read_text(encoding="utf-8"))
    return {str(r["sample_id"]): {k: clean(v) for k, v in r.items()} for r in rows}


def test_resume_one_model_at_a_time_keeps_every_model(bench):
    """Adding models to an experiment one --resume-dir run at a time must give
    the same stage files as running them together: no model's columns dropped."""
    run, tmp = bench
    args = ("--task", "all", "--start", "1", "--end", "4", "--skip-backtest")
    together = run(*args, "--models", ",".join(MODELS))
    together = together.rename(tmp / "together")

    first, *rest = MODELS
    one_by_one = run(*args, "--models", first)
    for model in rest:
        run(*args, "--models", model, "--resume-dir", str(one_by_one))

    for name in STAGE_FILES:
        assert _rows_by_sample(one_by_one / name) == _rows_by_sample(together / name), name


class _ThreadPool(ThreadPoolExecutor):
    """Stands in for the process pool so the fake backtest adapter applies."""

    def __init__(self, max_workers=None, mp_context=None, initializer=None):
        super().__init__(max_workers=max_workers)  # no initializer: same process


def test_parallel_backtests_match_sequential(bench, monkeypatch):
    """--backtest-workers runs models side by side but writes the same results."""
    run, tmp = bench
    args = ("--task", "hard", "--start", "1", "--end", "8")
    sequential = run(*args).rename(tmp / "sequential")
    monkeypatch.setattr(hard_profitability, "ProcessPoolExecutor", _ThreadPool)
    parallel = run(*args, "--backtest-workers", "2")
    for name in ("backtest_metrics.json", "extracted.json"):
        path = Path("hard/stage2_profitability") / name
        assert _read(parallel / path) == _read(sequential / path), name
    metrics = _read(parallel / "hard/stage2_profitability/backtest_metrics.json")
    assert [r["model"] for r in metrics["full_library"]] == MODELS
