# open_source_models/

Local Hugging Face / ModelScope weights for `backend: local` model aliases.
The directory is git-ignored.

```bash
python scripts/setup_workspace.py

# Base model. ModelScope by default; use --source hf outside mainland China
python scripts/download_models.py --models qwen3.8-27b --source modelscope
HF_ENDPOINT=https://hf-mirror.com python scripts/download_models.py --models qwen3.8-27b --source hf
```

Layout convention: one directory per alias, `open_source_models/<alias>/`,
containing `config.json` and the weight files. The default `model_path` values
in `configs/default.yaml` follow this layout.

| Alias | Weights |
|---|---|
| `qwen3.8-27b` | Base model `Qwen/Qwen3.8-27B` (downloaded by the script) |
| `factorllm-1.0-qwen3.8-27b-report` | Fine-tuned on 200 report examples |
| `factorllm-1.0-qwen3.8-27b-library` | Fine-tuned on 200 factor-library examples |
| `factorllm-1.0-qwen3.8-27b-distill` | Fine-tuned on 200 distilled examples |

The fine-tuned checkpoints are not published yet: place them at the matching
paths before evaluating them.

To keep weights elsewhere, set `FACTORLLM_MODEL_ROOT` in `.env`:

```bash
FACTORLLM_MODEL_ROOT=/absolute/path/to/model_root
```

or point an individual `model_path` at any absolute directory.
