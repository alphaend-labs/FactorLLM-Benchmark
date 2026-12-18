# Project Structure

```text
factorllm-benchmark/
├── factorllm_benchmark/             # Python package; `factorllm-benchmark` CLI entry point
│   ├── cli.py                   #   Argument parsing and run orchestration
│   ├── data/                    #   Benchmark data loaders (easy / medium / hard) and row schema
│   ├── prompts/                 #   Prompts: easy, medium, hard stage 1, hard judges;
│   │                            #     hard_operators.py is the generated operator list of hard stage 1
│   ├── llm/                     #   Model clients: OpenAI-compatible API, local transformers,
│   │                            #     local aliases served by vLLM, client factory
│   ├── runners/                 #   Per-tier runners and the unified Easy / Medium / Hard orchestration
│   │   ├── easy_runner.py, medium_runner.py, formula_runner.py   # formula-match tiers
│   │   ├── hard_stage1.py       #     Hard stage 1: answer collection
│   │   ├── hard_completeness.py #     Hard stage 2-A: completeness judge
│   │   ├── hard_explainability.py #   Hard stage 2-B: explainability judge
│   │   ├── hard_profitability.py #    Hard stage 2-C: factor extraction + backtest
│   │   ├── concurrency.py       #     Concurrent model calls (--concurrency)
│   │   └── unified.py
│   ├── parsing/                 #   Text parsing of model output: <factor> tags, JSON, think blocks
│   ├── scoring/                 #   Formula normalization and AST-equivalence matching (Easy / Medium),
│   │                            #     Hard score conversion
│   ├── reporting/               #   Run summaries (summary.xlsx / summary.md), usage and cost aggregation
│   ├── backtest/                #   Qlib backtest behind BacktestAdapter (full / incremental / standalone IC),
│   │                            #     factor values from alpha-kernel (kernel_factors.py), fast IC,
│   │                            #     hard stage 1 operator list rules (operator_contract.py)
│   │                            #     (partly adapted from QuantaAlpha, see CODE_PROVENANCE.md)
│   └── utils/                   #   Config loading (${VAR} expansion), experiment directories,
│                                #     usage logging, JSONL / Excel / JSON IO, logging setup
├── configs/
│   ├── default.yaml             #   Models, sampling, judge, paths
│   ├── backtest.yaml            #   Qlib backtest pipeline (universe, periods, LightGBM, portfolio)
│   ├── api_pricing.yaml         #   List prices for cost estimates
│   └── .env.example             #   Environment template: copy to `.env` at the repository root
├── data/                        # Questions easy.jsonl / medium.jsonl / hard.jsonl; fields in data/README.md
├── docs/                        # This file, CODE_PROVENANCE.md, local model guide, vLLM guide (vllm.md)
├── scripts/
│   ├── setup_workspace.py       #   Create runtime directories, print a readiness checklist
│   ├── download_models.py       #   Fetch the open base model weights
│   ├── serve_vllm.py            #   Serve a local alias with vLLM (docs/vllm.md)
│   ├── download_qlib_data.py    #   Fetch Qlib cn_data
│   ├── refresh_experiment_summary.py # Rebuild a finished run's summaries
│   └── render_hard_operators.py #   Regenerate prompts/hard_operators.py after a kernel bump
├── tests/
│   ├── test_three_tier.py       #   Offline unit tests (`pytest`)
│   ├── test_runner_regression.py #  Runners end to end with fake models, compared with golden/
│   ├── golden/                  #   Expected outputs; regenerate with UPDATE_GOLDEN=1 when a change is intended
│   └── smoke_test_*.py          #   Smoke tests needing local weights / Qlib data (`python -m tests.smoke_test_*`)
├── LICENSE                      # Apache-2.0
├── NOTICE                       # Copyright and third-party attribution (QuantaAlpha, MIT)
├── pyproject.toml               # Dependencies and extras: [backtest], [local]
├── uv.lock                      # Locked dependency versions
└── .python-version
```

## Runtime directories

Created by `scripts/setup_workspace.py` and git-ignored. Each default can be
moved with an environment variable in `.env` or a `paths.*` key in
`configs/default.yaml`:

| Directory | Contents | Override |
| --- | --- | --- |
| `outputs/` | One directory per run: `outputs/<run_id>/` | `paths.output_dir` in `configs/default.yaml` |
| `open_source_models/` | Local weights, one directory per alias (see [local_models.md](local_models.md)) | `FACTORLLM_MODEL_ROOT` |
| `.qlib/qlib_data/cn_data/` | Qlib market data for the Hard backtest | `QLIB_DATA_DIR` |
| `logs/`, `data/cache/` | Logs, factor and API caches | `paths.log_dir`, `paths.cache_dir` |
| `<project_parent>/tmp` | torch / HuggingFace / ModelScope caches and temp files | `FACTORLLM_CACHE_ROOT` |
