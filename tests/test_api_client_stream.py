"""Streamed API requests join into the same ChatResult as plain ones."""

from __future__ import annotations

from types import SimpleNamespace

from factorllm_benchmark.llm.api_client import APIModelClient
from factorllm_benchmark.llm.factory import create_client
from factorllm_benchmark.utils.config import load_config


def _chunk(content=None, finish=None, usage=None):
    choices = (
        []
        if content is None and finish is None
        else [SimpleNamespace(delta=SimpleNamespace(content=content), finish_reason=finish)]
    )
    return SimpleNamespace(choices=choices, usage=usage)


def test_streamed_chat_joins_chunks_and_keeps_usage(monkeypatch):
    client = APIModelClient(
        name="m", model="m-id", api_key="k", api_base="http://127.0.0.1:1/v1", stream=True
    )
    sent = {}
    usage = SimpleNamespace(prompt_tokens=10, completion_tokens=7, total_tokens=17)

    def create(**kwargs):
        sent.update(kwargs)
        return iter(
            [
                _chunk(""),  # reasoning-only deltas carry no content
                _chunk("final "),
                _chunk("answer", finish="stop"),
                _chunk(usage=usage),
            ]
        )

    monkeypatch.setattr(client._client.chat.completions, "create", create)
    chat = client.chat([{"role": "user", "content": "q"}])
    assert sent["stream"] is True
    assert sent["stream_options"] == {"include_usage": True}
    assert chat.content == "final answer"
    assert chat.finish_reason == "stop"
    assert (chat.prompt_tokens, chat.completion_tokens, chat.total_tokens) == (10, 7, 17)


def test_only_qwen_max_streams_and_sdk_does_not_retry(monkeypatch):
    from pathlib import Path

    config = load_config(Path(__file__).resolve().parents[1] / "configs" / "default.yaml")
    for env in ("QWEN_API_KEY", "DEEPSEEK_API_KEY", "KIMI_API_KEY"):
        monkeypatch.setenv(env, "test-key")
    qwen = create_client(config, "qwen-3.8-max")
    assert qwen.stream is True
    assert qwen._client.max_retries == 0
    assert create_client(config, "deepseek-v4-pro").stream is False
