"""Answer text from local (transformers) generations: reasoning must not be scored."""

from __future__ import annotations

from factorllm_benchmark.llm.local_client import LocalModelClient, prompt_opens_think

# Ends of prompts rendered by the Qwen3.8 chat template (add_generation_prompt=True).
THINKING_PROMPT = "<|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\n<think>\n"
NO_THINKING_PROMPT = "<|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def test_prompt_opens_think():
    assert prompt_opens_think(THINKING_PROMPT)
    assert not prompt_opens_think(NO_THINKING_PROMPT)
    assert not prompt_opens_think("<|im_start|>assistant\n")


def test_reasoning_opened_by_the_template_is_dropped():
    generated = "try Mean($close, 5) first...\n</think>\n\nAnswer: Ref($close, 1)<|im_end|>"
    assert LocalModelClient.reply_text(THINKING_PROMPT, generated) == "Answer: Ref($close, 1)"


def test_reply_cut_off_while_reasoning_is_empty():
    generated = "still thinking about Mean($close, 5) and"
    assert LocalModelClient.reply_text(THINKING_PROMPT, generated) == ""


def test_templates_that_let_the_model_open_think_are_unchanged():
    generated = "<think>r</think>\n\nAnswer: x<|im_end|>"
    assert LocalModelClient.reply_text("<|im_start|>assistant\n", generated) == "Answer: x"
    assert LocalModelClient.reply_text(NO_THINKING_PROMPT, "Answer: y") == "Answer: y"
