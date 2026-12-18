"""vLLM routing for local aliases, and concurrent model calls in the runners."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest

from factorllm_benchmark.llm.factory import create_client
from factorllm_benchmark.llm.local_client import LocalModelClient
from factorllm_benchmark.llm.vllm_client import VLLMModelClient
from factorllm_benchmark.runners.concurrency import effective_concurrency, map_calls
from factorllm_benchmark.utils.config import load_config


def _fake_response(content: str):
    usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15)
    choice = SimpleNamespace(message=SimpleNamespace(content=content), finish_reason="stop")
    return SimpleNamespace(choices=[choice], usage=usage)


@pytest.fixture
def config():
    from pathlib import Path

    return load_config(Path(__file__).resolve().parents[1] / "configs" / "default.yaml")


def test_local_alias_goes_to_vllm_when_url_is_set(config, monkeypatch):
    monkeypatch.delenv("FACTORLLM_VLLM_BASE_URL", raising=False)
    assert isinstance(create_client(config, "qwen3.8-27b"), LocalModelClient)

    monkeypatch.setenv("FACTORLLM_VLLM_BASE_URL", "http://127.0.0.1:8011/v1")
    client = create_client(config, "factorllm-1.0-qwen3.8-27b-report")
    assert isinstance(client, VLLMModelClient)
    assert client.backend == "vllm"
    # The server serves the weights under the alias, so a wrong model cannot answer.
    assert client.model_id == "factorllm-1.0-qwen3.8-27b-report"
    # API models are unaffected.
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    assert not isinstance(create_client(config, "deepseek-v4-pro"), VLLMModelClient)


def test_vllm_request_uses_local_sampling(config, monkeypatch):
    monkeypatch.setenv("FACTORLLM_VLLM_BASE_URL", "http://127.0.0.1:8011/v1")
    client = create_client(config, "qwen3.8-27b")
    sent = {}

    def create(**kwargs):
        sent.update(kwargs)
        return _fake_response("<think>reasoning</think>\n\nfinal answer")

    monkeypatch.setattr(client._client.chat.completions, "create", create)
    chat = client.chat(
        [{"role": "user", "content": "q"}],
        temperature=1.0,
        max_tokens=16384,
        repetition_penalty=1.05,
        frequency_penalty=0.15,
        presence_penalty=0.3,
        enable_thinking=True,
    )
    assert sent["model"] == "qwen3.8-27b"
    assert sent["temperature"] == 1.0
    assert "frequency_penalty" not in sent and "presence_penalty" not in sent
    assert sent["extra_body"] == {
        "top_p": 0.95,
        "top_k": 20,
        "repetition_penalty": 1.05,
        "chat_template_kwargs": {"enable_thinking": True},
    }
    assert chat.content == "final answer"


def test_map_calls_runs_in_parallel_and_returns_every_result():
    active = 0
    peak = 0
    lock = threading.Lock()

    def call(i: int) -> int:
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.05)
        with lock:
            active -= 1
        if i == 3:
            raise ValueError("boom")
        return i * 10

    results = {i: (r, e) for i, r, e in map_calls(range(8), call, concurrency=4)}
    assert peak == 4
    assert sorted(results) == list(range(8))
    assert results[2] == (20, None)
    assert results[3][0] is None and isinstance(results[3][1], ValueError)


def test_map_calls_sequential_keeps_order():
    out = [(i, r) for i, r, _ in map_calls([3, 1, 2], lambda i: i + 1, concurrency=1)]
    assert out == [(3, 4), (1, 2), (2, 3)]


def test_in_process_local_model_never_runs_concurrently():
    local = LocalModelClient(name="x", model_path="/nonexistent")
    assert effective_concurrency(local, 8) == 1
    assert effective_concurrency(SimpleNamespace(supports_concurrency=True), 8) == 8
