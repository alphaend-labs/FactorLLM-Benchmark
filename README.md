# FactorLLM-Benchmark

[![CI](https://github.com/alphaend-labs/factorllm-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/alphaend-labs/factorllm-benchmark/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)](pyproject.toml)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

**English** | [简体中文](README.zh-CN.md)

Evaluation suite for LLM-based quantitative factor mining, released with the
FactorLLM 1.0 technical report. It measures formula knowledge, structured
formula modification and open-ended factor mining with 250 questions in three
tiers:

| Tier | Questions | Content | Scoring |
| --- | --- | --- | --- |
| **Easy** | 100 | Single-library formulas: 73 combination and 27 generation tasks | Formula match (normalized or AST-equivalent), accuracy |
| **Medium** | 100 | Structured modification: 88 field rewrites, 8 parameter rewrites, 4 compositions | Formula match, accuracy |
| **Hard** | 50 | Open-ended factor mining: 22 questions derived from research reports, 28 combining factors from public factor libraries | LLM judge (completeness, explainability) + Qlib backtest (full / incremental / standalone IC) |

Both **OpenAI-compatible APIs** and **local Hugging Face / ModelScope weights**
are supported. The questions and prompts are in Chinese.

## Repository layout

```text
factorllm-benchmark/
├── factorllm_benchmark/   # package: CLI, runners, scoring, backtest, prompts, LLM clients
├── configs/           # default.yaml, backtest.yaml, api_pricing.yaml, .env.example
├── data/              # questions: easy / medium / hard .jsonl (see data/README.md)
├── docs/              # project structure, code provenance, local model guide
├── scripts/           # workspace setup, downloads, summary refresh
├── tests/             # unit and smoke tests
├── LICENSE, NOTICE    # Apache-2.0; third-party attribution
└── pyproject.toml     # dependencies; versions locked in uv.lock
```

See [docs/PROJECT_STRUCTURE.md](docs/PROJECT_STRUCTURE.md) for the module map
and the git-ignored runtime directories (`outputs/`, `open_source_models/`,
`.qlib/`).

## Requirements

- Python 3.11.5–3.12 (3.11 pinned in `.python-version`)
- [uv](https://docs.astral.sh/uv/) (recommended) or pip
- API models: an API key for each provider you evaluate
- Local models: NVIDIA GPU and a `torch` build matching your CUDA version
- Hard profitability: Qlib `cn_data` (download script provided)

## Installation

```bash
git clone https://github.com/alphaend-labs/factorllm-benchmark.git
cd factorllm-benchmark

uv sync                          # core: API models, Easy / Medium / Hard judging
uv sync --extra backtest         # + Qlib and alpha-kernel, for Hard profitability
uv sync --all-extras             # + local open-source models (torch, transformers)
```

`uv sync` installs the exact versions in `uv.lock`. Without uv:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[backtest]"     # or ".[backtest,local]"
```

## Environment configuration

All user-specific values live in `.env`, which is git-ignored:

```bash
cp configs/.env.example .env
# then edit .env
```

| Variable | Purpose |
| --- | --- |
| `QWEN_API_KEY` / `DEEPSEEK_API_KEY` / `KIMI_API_KEY` | API credentials |
| `<PREFIX>_BASE_URL` | OpenAI-compatible endpoint (overrides `api_base`) |
| `<PREFIX>_MODEL` | model id sent to the provider (overrides `model`) |
| `QLIB_DATA_DIR` | Qlib `cn_data` directory, default `.qlib/qlib_data/cn_data` |
| `FACTORLLM_MODEL_ROOT` | root directory of local model weights, default `open_source_models` |
| `FACTORLLM_VLLM_BASE_URL` | vLLM server for `backend: local` aliases, e.g. `http://127.0.0.1:8000/v1`; unset = load in-process with transformers |
| `FACTORLLM_JUDGE_MODEL` | Hard stage-2 judge alias, default from `configs/default.yaml` |
| `FACTORLLM_CACHE_ROOT` | runtime cache directory, default `<project_parent>/tmp` |
| `BENCHMARK_USER` | operator label written to the usage logs |

`<PREFIX>` is the key name without `_API_KEY`, e.g. `QWEN_API_KEY` →
`QWEN_BASE_URL`, `QWEN_MODEL`.

### Model aliases

Models are declared under `llm:` in `configs/default.yaml`. Two backends exist:

```yaml
llm:
  my-api-model:
    backend: api
    model: qwen3.8-max                                   # provider model id
    api_base: https://dashscope.aliyuncs.com/compatible-mode/v1
    api_key_env: QWEN_API_KEY                            # key is read from .env
    extra_body:
      enable_thinking: true

  my-local-model:
    backend: local
    model_path: ${FACTORLLM_MODEL_ROOT:-open_source_models}/qwen3.8-27b
    max_new_tokens: 16384
    temperature: 1.0
    top_p: 0.95
    top_k: 20
```

Any string in the YAML config accepts environment placeholders:
`${VAR}` and `${VAR:-default}`. Relative paths resolve against the project
root, so weights and data can stay outside the repository without editing code.

`judge_model` selects the LLM judge for the Hard stage; it must be one of the
aliases under `llm:`.

## Workspace setup

```bash
# create open_source_models/, .qlib/qlib_data/cn_data/, outputs/, logs/, ...
uv run python scripts/setup_workspace.py
```

### Qlib data (Hard profitability)

```bash
uv run python scripts/download_qlib_data.py
# or point at an existing dump:
export QLIB_DATA_DIR=/path/to/qlib_data/cn_data   # Windows: $env:QLIB_DATA_DIR = "..."
```

### Open-source weights (local backend)

Requires the `local` extra (`uv sync --all-extras`).

```bash
uv run python scripts/download_models.py --models qwen3.8-27b --source modelscope
# or from Hugging Face (optionally through a mirror)
HF_ENDPOINT=https://hf-mirror.com uv run python scripts/download_models.py --models qwen3.8-27b --source hf
```

Weights are written to `open_source_models/<alias>/`, matching the default
`model_path` values in `configs/default.yaml`. The script fetches the base
model; the fine-tuned `factorllm-1.0-qwen3.8-27b-*` checkpoints go to
`open_source_models/<alias>/` the same way (see
[docs/local_models.md](docs/local_models.md)).

### Serving local models with vLLM (recommended)

In-process transformers runs the 27B models at about 8 tok/s; vLLM on the same
4 GPUs with `--concurrency 8` reaches about 180–250 tok/s, a few hours per
model instead of days. Install vLLM in its own environment, then:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 uv run python scripts/serve_vllm.py \
    --model factorllm-1.0-qwen3.8-27b-report --port 8000 --vllm ~/venvs/vllm/bin/vllm
export FACTORLLM_VLLM_BASE_URL=http://127.0.0.1:8000/v1
uv run factorllm-benchmark --task all --models factorllm-1.0-qwen3.8-27b-report --concurrency 8
```

Setup, GPU sizing and switching models: [docs/vllm.md](docs/vllm.md).

## Running

```bash
# API model, Easy tier, questions 1-5
uv run factorllm-benchmark --task easy --models qwen-3.8-max --start 1 --end 5

# local model, Hard tier, skip the backtest
uv run factorllm-benchmark --task hard --hard-stage stage1 --models qwen3.8-27b --skip-backtest

# full suite with the default model list from configs/default.yaml
uv run factorllm-benchmark --task all

# workflow check without calling any model
uv run factorllm-benchmark --task medium --models qwen-3.8-max --start 1 --end 3 --dry-run

# resume an existing experiment directory
uv run factorllm-benchmark --task hard --hard-stage stage2-profitability \
    --resume-dir outputs/<run_id> --skip-backtest
```

### CLI reference

| Option | Meaning |
| --- | --- |
| `--task` | `easy` / `medium` / `hard` / `all` |
| `--hard-stage` | `stage1`, `stage2-completeness`, `stage2-explainability`, `stage2-profitability`, `all` |
| `--models` | comma-separated aliases; default `config.models` |
| `--judge-model` | override the judge alias |
| `--config` | config file (default `configs/default.yaml`) |
| `--start` / `--end` | 1-based question range (`end=0` means all) |
| `--resume-dir` | continue inside an existing `outputs/<run_id>/` |
| `--no-resume` | do not skip finished items |
| `--overwrite` | overwrite results in the current experiment |
| `--dry-run` | run the pipeline without model calls |
| `--concurrency` | model calls in flight at once (API and vLLM backends; default `generation.concurrency`, 1) |
| `--skip-backtest` | Hard profitability: extract expressions only |
| `--ground-truth` / `--ground-truth-column` | backtest the reference expressions in `data/hard.jsonl` |
| `--mode` | backtest mode: `all` / `full_library` / `incremental` / `single_factor` |
| `--user` | operator label for the usage log |
| `--log-level` | `DEBUG` / `INFO` / `WARNING` / `ERROR` |

## Outputs

Each invocation creates `outputs/YYYYMMDD_HHMMSS_<task>_<models>/`:

```text
outputs/<run_id>/
├── manifest.json
├── run_summary.json
├── summary.md
├── summary.xlsx
├── api_usage_totals.json
├── console/                # per-invocation terminal log
├── easy/details.json
├── medium/details.json
├── hard/stage1/answers.json
├── hard/stage2_completeness/scores.json
├── hard/stage2_explainability/scores.json
├── hard/stage2_profitability/
└── logs/usage.jsonl
```

Rebuild the summaries of a finished run after changing pricing:

```bash
uv run python scripts/refresh_experiment_summary.py outputs/<run_id>
```

## Tests

Offline unit tests, no models or data needed:

```bash
uv run pytest
```

Smoke tests require local weights and (for Hard) Qlib data:

```bash
uv run python -m tests.smoke_test_easy
uv run python -m tests.smoke_test_medium
uv run python -m tests.smoke_test_hard
```

## Development

```bash
uv sync --extra backtest
uv run pre-commit install        # ruff check / format and whitespace hooks on commit
uv run pytest
```

The whitespace hooks skip `factorllm_benchmark/prompts/`, because the prompt text is
part of the benchmark.

## Notes

- Never commit `.env`, `outputs/`, or model weights; they are excluded by
  `.gitignore`.
- Cost estimates in `summary.xlsx` use `configs/api_pricing.yaml`; update the
  prices for your own provider contract if needed.

## License

Apache License 2.0, see [LICENSE](LICENSE). Three files of the Qlib backtest under
`factorllm_benchmark/backtest/` are adapted from
[QuantaAlpha](https://github.com/QuantaAlpha/QuantaAlpha) (MIT); see
[NOTICE](NOTICE) and [docs/CODE_PROVENANCE.md](docs/CODE_PROVENANCE.md).
