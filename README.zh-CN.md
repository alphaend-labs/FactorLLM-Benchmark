# FactorLLM-Benchmark

[![CI](https://github.com/alphaend-labs/factorllm-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/alphaend-labs/factorllm-benchmark/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)](pyproject.toml)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

[English](README.md) | **简体中文**

评测大语言模型量化因子挖掘能力的基准，随 FactorLLM 1.0 技术报告发布。共 250 道题，分三档，分别考察公式知识、公式的结构化修改和开放式因子挖掘：

| 难度 | 题数 | 内容 | 评分 |
| --- | --- | --- | --- |
| **Easy** | 100 | 单一因子库的公式：73 道组合题、27 道生成题 | 公式匹配（规范化后相同或 AST 等价），按准确率计 |
| **Medium** | 100 | 结构化修改：88 道字段改写、8 道参数改写、4 道组合 | 公式匹配，按准确率计 |
| **Hard** | 50 | 开放式因子挖掘：22 道来自研报，28 道组合公开因子库中的因子 | LLM 评审（完整性、可解释性）+ Qlib 回测（全量 / 增量 / 单因子 IC） |

同时支持 **OpenAI 兼容 API** 和**本地 Hugging Face / ModelScope 权重**。题目和 prompt 均为中文。

## 目录结构

```text
factorllm-benchmark/
├── factorllm_benchmark/   # 代码包：CLI、各档评测流程、评分、回测、prompt、LLM 客户端
├── configs/           # default.yaml、backtest.yaml、api_pricing.yaml、.env.example
├── data/              # 题目：easy / medium / hard 三个 .jsonl 文件（字段说明见 data/README.md）
├── docs/              # 项目结构、代码来源、本地模型说明
├── scripts/           # 初始化工作目录、下载数据和模型、重新生成汇总
├── tests/             # 单元测试和冒烟测试
├── LICENSE, NOTICE    # Apache-2.0；第三方代码署名
└── pyproject.toml     # 依赖；版本锁定在 uv.lock
```

各模块说明，以及被 git 忽略的运行时目录（`outputs/`、`open_source_models/`、`.qlib/`），见 [docs/PROJECT_STRUCTURE.md](docs/PROJECT_STRUCTURE.md)。

## 环境要求

- Python 3.11.5–3.12（`.python-version` 固定为 3.11）
- [uv](https://docs.astral.sh/uv/)（推荐）或 pip
- API 模型：每个要评测的服务商各需一个 API key
- 本地模型：NVIDIA GPU，以及与 CUDA 版本匹配的 `torch`
- Hard 盈利性回测：Qlib `cn_data`（提供下载脚本）

## 安装

```bash
git clone https://github.com/alphaend-labs/factorllm-benchmark.git
cd factorllm-benchmark

uv sync                          # 核心依赖：API 模型、Easy / Medium、Hard 的 LLM 评审
uv sync --extra backtest         # 加装 Qlib 和 alpha-kernel，用于 Hard 盈利性回测
uv sync --all-extras             # 再加装本地开源模型依赖（torch、transformers）
```

`uv sync` 会安装 `uv.lock` 里锁定的版本。不用 uv 的话：

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[backtest]"     # 或 ".[backtest,local]"
```

## 环境变量

所有因人而异的配置都放在 `.env` 里，这个文件被 git 忽略：

```bash
cp configs/.env.example .env
# 然后编辑 .env
```

| 变量 | 用途 |
| --- | --- |
| `QWEN_API_KEY` / `DEEPSEEK_API_KEY` / `KIMI_API_KEY` | API 密钥 |
| `<PREFIX>_BASE_URL` | OpenAI 兼容接口地址（覆盖 `api_base`） |
| `<PREFIX>_MODEL` | 发给服务商的模型 ID（覆盖 `model`） |
| `QLIB_DATA_DIR` | Qlib `cn_data` 目录，默认 `.qlib/qlib_data/cn_data` |
| `FACTORLLM_MODEL_ROOT` | 本地模型权重的根目录，默认 `open_source_models` |
| `FACTORLLM_VLLM_BASE_URL` | `backend: local` 模型改走的 vLLM 服务地址，如 `http://127.0.0.1:8000/v1`；不设则用 transformers 在进程内加载 |
| `FACTORLLM_JUDGE_MODEL` | Hard 第二阶段的评审模型别名，默认取 `configs/default.yaml` |
| `FACTORLLM_CACHE_ROOT` | 运行时缓存目录，默认 `<项目上级目录>/tmp` |
| `BENCHMARK_USER` | 写入用量日志的操作人标记 |

`<PREFIX>` 是 key 名去掉 `_API_KEY`，例如 `QWEN_API_KEY` 对应 `QWEN_BASE_URL`、`QWEN_MODEL`。

### 模型别名

模型在 `configs/default.yaml` 的 `llm:` 下声明，有两种后端：

```yaml
llm:
  my-api-model:
    backend: api
    model: qwen3.8-max                                   # 服务商的模型 ID
    api_base: https://dashscope.aliyuncs.com/compatible-mode/v1
    api_key_env: QWEN_API_KEY                            # 从 .env 读取 key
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

YAML 里的任何字符串都可以引用环境变量：`${VAR}` 和 `${VAR:-default}`。相对路径按项目根目录解析，所以权重和数据可以放在仓库之外，不用改代码。

`judge_model` 指定 Hard 阶段的 LLM 评审，必须是 `llm:` 下的某个别名。

## 初始化工作目录

```bash
# 创建 open_source_models/、.qlib/qlib_data/cn_data/、outputs/、logs/ 等
uv run python scripts/setup_workspace.py
```

### Qlib 数据（Hard 盈利性回测）

```bash
uv run python scripts/download_qlib_data.py
# 或者指向已有的数据：
export QLIB_DATA_DIR=/path/to/qlib_data/cn_data   # Windows: $env:QLIB_DATA_DIR = "..."
```

### 开源模型权重（local 后端）

需要安装 `local` 依赖组（`uv sync --all-extras`）。

```bash
uv run python scripts/download_models.py --models qwen3.8-27b --source modelscope
# 或者从 Hugging Face 下载（可以配镜像）
HF_ENDPOINT=https://hf-mirror.com uv run python scripts/download_models.py --models qwen3.8-27b --source hf
```

权重下载到 `open_source_models/<别名>/`，和 `configs/default.yaml` 里默认的 `model_path` 一致。脚本只下载基座；微调模型 `factorllm-1.0-qwen3.8-27b-*` 也按同样的方式放到 `open_source_models/<别名>/`，见 [docs/local_models.md](docs/local_models.md)。

### 用 vLLM 跑本地模型（推荐）

用 transformers 在进程内加载 27B 模型，生成速度约 8 token/秒；同样 4 张卡用 vLLM 加 `--concurrency 8`，总吞吐约 180–250 token/秒，一个模型从几天缩短到几小时。vLLM 装在单独的环境里，然后：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 uv run python scripts/serve_vllm.py \
    --model factorllm-1.0-qwen3.8-27b-report --port 8000 --vllm ~/venvs/vllm/bin/vllm
export FACTORLLM_VLLM_BASE_URL=http://127.0.0.1:8000/v1
uv run factorllm-benchmark --task all --models factorllm-1.0-qwen3.8-27b-report --concurrency 8
```

安装、显卡需求和切换模型的方法见 [docs/vllm.md](docs/vllm.md)（英文）。

## 运行

```bash
# API 模型，Easy 档，第 1-5 题
uv run factorllm-benchmark --task easy --models qwen-3.8-max --start 1 --end 5

# 本地模型，Hard 档，跳过回测
uv run factorllm-benchmark --task hard --hard-stage stage1 --models qwen3.8-27b --skip-backtest

# 用 configs/default.yaml 里的默认模型列表跑全部题目
uv run factorllm-benchmark --task all

# 只检查流程，不调用模型
uv run factorllm-benchmark --task medium --models qwen-3.8-max --start 1 --end 3 --dry-run

# 在已有的实验目录里接着跑
uv run factorllm-benchmark --task hard --hard-stage stage2-profitability \
    --resume-dir outputs/<run_id> --skip-backtest
```

### 命令行参数

| 参数 | 含义 |
| --- | --- |
| `--task` | `easy` / `medium` / `hard` / `all` |
| `--hard-stage` | `stage1`、`stage2-completeness`、`stage2-explainability`、`stage2-profitability`、`all` |
| `--models` | 逗号分隔的模型别名；默认取 `config.models` |
| `--judge-model` | 覆盖评审模型别名 |
| `--config` | 配置文件（默认 `configs/default.yaml`） |
| `--start` / `--end` | 题号范围，从 1 开始（`end=0` 表示到最后一题） |
| `--resume-dir` | 在已有的 `outputs/<run_id>/` 里继续 |
| `--no-resume` | 不跳过已完成的题目 |
| `--overwrite` | 覆盖当前实验里的结果 |
| `--dry-run` | 走完流程但不调用模型 |
| `--concurrency` | 同时进行的模型调用数（API 和 vLLM 后端；默认取 `generation.concurrency`，即 1） |
| `--skip-backtest` | Hard 盈利性：只提取表达式，不回测 |
| `--ground-truth` / `--ground-truth-column` | 用题目文件里的参考表达式回测 |
| `--mode` | 回测方式：`all` / `full_library` / `incremental` / `single_factor` |
| `--user` | 写入用量日志的操作人标记 |
| `--log-level` | `DEBUG` / `INFO` / `WARNING` / `ERROR` |

## 输出

每次运行会创建 `outputs/YYYYMMDD_HHMMSS_<task>_<models>/`：

```text
outputs/<run_id>/
├── manifest.json
├── run_summary.json
├── summary.md
├── summary.xlsx
├── api_usage_totals.json
├── console/                # 每次运行的终端日志
├── easy/details.json
├── medium/details.json
├── hard/stage1/answers.json
├── hard/stage2_completeness/scores.json
├── hard/stage2_explainability/scores.json
├── hard/stage2_profitability/
└── logs/usage.jsonl
```

改了价格之后，重新生成已完成实验的汇总：

```bash
uv run python scripts/refresh_experiment_summary.py outputs/<run_id>
```

## 测试

离线单元测试，不需要模型和数据：

```bash
uv run pytest
```

冒烟测试需要本地权重，Hard 还需要 Qlib 数据：

```bash
uv run python -m tests.smoke_test_easy
uv run python -m tests.smoke_test_medium
uv run python -m tests.smoke_test_hard
```

## 开发

```bash
uv sync --extra backtest
uv run pre-commit install        # 提交时运行 ruff check / format 和空白字符检查
uv run pytest
```

空白字符检查不处理 `factorllm_benchmark/prompts/`，因为 prompt 文本是题目的一部分。

## 注意事项

- 不要提交 `.env`、`outputs/` 和模型权重，它们已在 `.gitignore` 里排除。
- `summary.xlsx` 里的费用估算使用 `configs/api_pricing.yaml` 的价格，如有需要请按你自己的合同价修改。

## 许可证

Apache License 2.0，见 [LICENSE](LICENSE)。`factorllm_benchmark/backtest/` 下的 Qlib 回测有 3 个文件改写自 [QuantaAlpha](https://github.com/QuantaAlpha/QuantaAlpha)（MIT），见 [NOTICE](NOTICE) 和 [docs/CODE_PROVENANCE.md](docs/CODE_PROVENANCE.md)。
