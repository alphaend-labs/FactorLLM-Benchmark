# Benchmark data

Three JSON Lines files, UTF-8, one question per line. Questions, references and
key points are in Chinese.

| File | Questions | Scored by |
| --- | ---: | --- |
| `easy.jsonl` | 100 | formula match against `reference_expression` |
| `medium.jsonl` | 100 | formula match against `reference_expression` |
| `hard.jsonl` | 50 | LLM judge (completeness from `query`, explainability against `key_point_of_answer`) and Qlib backtest of the model's `<factor>` expression |

All fields are strings.

## easy.jsonl

| Field | Meaning |
| --- | --- |
| `sample_id` | question id |
| `query` | the question sent to the model |
| `reference_expression` | reference expression |

## medium.jsonl

| Field | Meaning |
| --- | --- |
| `sample_id` | question id |
| `relation_type` | `rewrite_field`, `rewrite_parameter` or `combination` |
| `factor_library` | source library of the given factors (Alpha101, Alpha158, Alpha191, Alpha360, Alpha1049) |
| `source_expressions` | the given factor expressions, as a JSON-encoded list |
| `transformation_instruction` | the requested modification |
| `target_factor_ids` | ids of the factors in `factor_library`, as a JSON-encoded list |
| `query` | the question sent to the model |
| `reference_expression` | reference Qlib expression |

## hard.jsonl

| Field | Meaning |
| --- | --- |
| `segment_id` | question id |
| `expression_i_qlib` | the source factor the question starts from |
| `expression_j_qlib` | the reference target factor; `--ground-truth` backtests this column by default |
| `query` | the question sent to the model |
| `key_point_of_answer` | the key points the explainability judge checks the answer against |

Both expression columns are written in Qlib's expression language plus
alpha-kernel's canonical names (for example cross-sectional `RANK(x)`), and are
computed with alpha-kernel's `qlib_formula_v1` source profile.
`tests/test_kernel_factors.py` checks that the kernel can plan every one of them.

## Reading the files

```python
import json

with open("data/easy.jsonl", encoding="utf-8") as f:
    easy = [json.loads(line) for line in f]
```

or `pandas.read_json("data/easy.jsonl", lines=True, dtype=str)`.
