# Running local models with vLLM

The `backend: local` aliases (`qwen3.8-27b` and the `factorllm-1.0-qwen3.8-27b-*`
fine-tunes) can be loaded in-process with transformers, but for a full run
serve them with [vLLM](https://docs.vllm.ai) instead. The benchmark then
talks to the vLLM server over its OpenAI-compatible API and can keep several
questions in flight at once.

Measured on 4× RTX 4090 (24 GB) with `qwen3.8-27b`, Easy questions, thinking
on, the default sampling:

| Setup | Per request | Total throughput |
|---|---|---|
| transformers, `device_map=auto` over 4 GPUs | 8.3 tok/s | 8.3 tok/s |
| vLLM, tensor parallel 4, one question at a time | 55 tok/s | 55 tok/s |
| vLLM, tensor parallel 4, `--concurrency 8` | 39–47 tok/s | 178 tok/s |

A model answers the 250 questions with about 2 million output tokens, so the
last row is roughly 3–4 hours per model instead of about 3 days.

## 1. Install vLLM in its own environment

vLLM pins its own torch build, so keep it out of the benchmark environment:

```bash
uv venv ~/venvs/vllm --python 3.12
VIRTUAL_ENV=~/venvs/vllm uv pip install vllm --torch-backend=auto
```

Tested with vLLM 0.35.0 (torch 2.14, CUDA 13.0). Qwen3.8 needs vLLM 0.17.0 or
newer ([recipe](https://recipes.vllm.ai/Qwen/Qwen3.8-27B)).

## 2. Start a server for one alias

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 uv run python scripts/serve_vllm.py \
    --model factorllm-1.0-qwen3.8-27b-report --port 8000 --vllm ~/venvs/vllm/bin/vllm
```

The script reads the alias's `model_path` from `configs/default.yaml` (so
`FACTORLLM_MODEL_ROOT` applies) and runs `vllm serve` with:

- `--served-model-name <alias>`: the server answers only requests for this
  alias, so a run cannot score one model's answers under another's name;
- `--tensor-parallel-size`: the number of GPUs in `CUDA_VISIBLE_DEVICES`
  (override with `--tp`). The 27B weights are about 55 GB in bf16: use 4×24 GB
  or 2×48 GB cards, or one 80 GB card;
- `--max-model-len 32768`: a question plus the 16384-token answer budget;
- `--reasoning-parser qwen3`: the reply comes back without the `<think>` block;
- `--language-model-only`: skips the vision tower, leaving more memory for the
  KV cache.

`--print` shows the command without starting it; arguments after `--` go to
`vllm serve` unchanged. The server is ready when
`curl http://127.0.0.1:8000/v1/models` lists the alias.

**Loading time.** Weights already in the page cache load in seconds. Read cold
from a network or shared disk they can take 10 minutes or more (we saw about
14 s per shard, 28 shards). vLLM stops waiting for the engine after
`VLLM_ENGINE_READY_TIMEOUT_S` seconds (600 by default) and the server exits
with `failed to connect to engine core`, so the script sets it to 3600 unless
it is already set. To switch models faster, read the next model's weights into
the cache while the current one runs:

```bash
cat "$FACTORLLM_MODEL_ROOT"/<next-alias>/*.safetensors > /dev/null &
```

## 3. Run the benchmark against it

```bash
export FACTORLLM_VLLM_BASE_URL=http://127.0.0.1:8000/v1
uv run factorllm-benchmark --task all --models factorllm-1.0-qwen3.8-27b-report --concurrency 8
```

With `FACTORLLM_VLLM_BASE_URL` set (in the shell or in `.env`), every
`backend: local` alias is sent to that server; API models are unaffected.
Requests carry the same sampling as the transformers path: the model block's
temperature, `top_p` and `top_k`, the pipeline `repetition_penalty`, and
thinking switched through the chat template. No frequency or presence penalty
is sent.

**Choosing `--concurrency`.** vLLM logs `Maximum concurrency for 32,768 tokens
per request: N` at start-up; that is the worst case where every answer uses
the full budget. Most answers are shorter, so a value around N works; 8 is a
good start on 4×24 GB. `--concurrency` also applies to API models and to the
Hard judge stages (default `generation.concurrency`, 1).

**Several models.** One server serves one alias. Run a model to the end, stop
the server, start the next alias and run again with `--resume-dir` to add it
to the same experiment, or start one server per GPU group on different ports
and run them separately.

Sampling at temperature 1.0 differs from run to run, so answers will not match
a transformers run token for token.
