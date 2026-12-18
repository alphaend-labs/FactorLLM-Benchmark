"""BacktestAdapter wiring tests that need no Qlib data."""

import copy

import yaml

from factorllm_benchmark.backtest import adapter as adapter_mod
from factorllm_benchmark.backtest.factor_loader import FactorLoader


def test_incremental_runs_match_their_alpha158_baseline(tmp_path, monkeypatch):
    # A config that asks for the 20-factor subset must not leak into the
    # incremental runs: their baseline is always the full Alpha158.
    config = yaml.safe_load(open("configs/backtest.yaml", encoding="utf-8"))
    config["factor_source"]["combined"]["official_source"] = "alpha158_20"
    config_path = tmp_path / "backtest.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    seen = []

    class FakeRunner:
        def __init__(self, config_path, output_dir=None):
            self.config = yaml.safe_load(open(config_path, encoding="utf-8"))

        def run(self, factor_source=None, factor_json=None, precomputed_path=False, **kwargs):
            if factor_source:
                self.config["factor_source"]["type"] = factor_source
            if factor_json:
                self.config["factor_source"]["custom"]["json_files"] = factor_json
            official, custom = FactorLoader(copy.deepcopy(self.config)).load_factors()
            # Every run must share one preprocessing path, or the deltas
            # partly measure the path rather than the factor.
            assert precomputed_path or custom
            seen.append((kwargs["output_name"], len(official), len(custom)))
            return {"IC": 0.0}

    monkeypatch.setattr(adapter_mod, "BacktestRunner", FakeRunner)
    adapter = adapter_mod.BacktestAdapter(str(config_path), str(tmp_path / "out"))
    adapter.run_incremental(
        [
            {"name": "factor_1", "expression": "Mean($close, 5) / $close"},
            {"name": "factor_2", "expression": "Std($volume, 10)"},
        ],
        "m",
    )

    n_alpha158 = len(FactorLoader.ALPHA158_FACTORS)
    assert n_alpha158 == 158
    assert seen[0] == ("m_inc_alpha158_baseline", n_alpha158, 0)
    for _, official, custom in seen[1:]:
        assert official + custom == n_alpha158 + 1
    assert len(seen) == 3
