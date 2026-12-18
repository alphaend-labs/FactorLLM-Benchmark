# Code Provenance

Where the code in `factorllm_benchmark/` comes from, for licensing and
attribution. The license terms are in [LICENSE](../LICENSE) (Apache-2.0, this
project) and [NOTICE](../NOTICE) (third-party attribution and the MIT text for
QuantaAlpha).

## Origins

- **QuantaAlpha** — [QuantaAlpha/QuantaAlpha](https://github.com/QuantaAlpha/QuantaAlpha).
  Declares the MIT License (`pyproject.toml` classifier and README badge) but
  ships no LICENSE file at the time of writing. Three files of the Qlib backtest
  are adapted from it, listed below; each carries a header naming its source.
- **First-party** — written for this benchmark by AlphaEnd Labs: everything
  else in `factorllm_benchmark/`, plus `scripts/` and `tests/`.

The Qlib library itself is a runtime dependency (`pyqlib`, MIT), not copied
code. So is alpha-kernel (`factor-kernel`, Apache-2.0), which computes the
factor values.

The backtest used to carry QuantaAlpha's expression parser and operator
library as well (`expr_parser.py`, `factor_ast.py`, `function_lib.py`); they
were removed when factor computation moved to alpha-kernel.

## QuantaAlpha-derived files

Compared against upstream commit `b7ceb27b1001261d7a95b209a963664ae1f8ab23`.
"Share matched" is the fraction of this file's non-blank, non-comment lines
that occur, in order, in the upstream file (both sides formatted with
`ruff format`, line length 100, before comparing).

| File | Upstream file | Share matched | Changes in this repository |
| --- | --- | --- | --- |
| `backtest/factor_loader.py` | `quantaalpha/backtest/factor_loader.py` | 99% | Formatting |
| `backtest/custom_factor_calculator.py` | `quantaalpha/backtest/custom_factor_calculator.py` | 68% | Factor values computed by alpha-kernel in one batch per run (with fallback expressions), cache key including the kernel version and data window, index realignment (`_reorder_multiindex_to_match`), default cache directory under the project root; log-cache extraction and the label loader removed |
| `backtest/runner.py` | `quantaalpha/backtest/runner.py` | 70% | Config paths resolved against the project root (`_resolve_path`), `output_dir` parameter, MLflow file-store setting, Qlib session restored after alpha-kernel runs |

## First-party files

All other files under `factorllm_benchmark/`, including the backtest's
`adapter.py` (the `BacktestAdapter` behind the full / incremental / standalone
IC views), `kernel_factors.py` (the alpha-kernel call) and `fast_ic.py`. Measured the same way, none of them shares more
than 19% of its lines with any of the upstream files above; the shared lines
are generic (imports, `return`, short boilerplate).

## Reproducing the comparison

```bash
SHA=b7ceb27b1001261d7a95b209a963664ae1f8ab23
for p in quantaalpha/backtest/{custom_factor_calculator,factor_loader,runner}.py; do
  curl -sL "https://raw.githubusercontent.com/QuantaAlpha/QuantaAlpha/$SHA/$p" -o "upstream/$(basename $p)"
done
ruff format --isolated --line-length 100 upstream/
# then compare line sequences, e.g. with difflib.SequenceMatcher on stripped,
# non-blank, non-comment lines
```
