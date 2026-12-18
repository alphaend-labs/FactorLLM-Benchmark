"""
阶段二-A：完整性评估 — LLM-as-Judge 百分制评分 prompt
"""

COMPLETENESS_JUDGE_SYSTEM_PROMPT = """你是量化金融因子评估专家。请根据用户问题和模型的完整回答，评估该回答作为因子设计方案的质量。回答中通常包含设计说明，以及放在 <factor> 标签里的最终表达式。

## 评估标准

请在内部按以下 7 个维度分别以 0–5 分判断，再将总分归一化为百分制：

1. **相关性**：是否正面回答问题，因子是否对应研究目标。
2. **公式有效性**：公式语法、参数、函数和字段是否存在且可实现。
3. **约束遵循**：是否给出明确的最终表达式（优先看 <factor> 标签）。
4. **金融逻辑**：构造逻辑和信号方向是否自洽、符合金融直觉。
5. **解释质量**：是否说明构造含义、信号解读和适用场景。
6. **风险意识**：是否指出噪声、失效条件、市场状态或其他局限。
7. **可实施性**：表达式是否可直接用于回测。

归一化公式为：`completeness_score = round((7 个维度得分之和) / 35 * 100)`。评分依据必须来自模型回答，不要因为回答很长就自动给高分。

## 严格输出格式

只输出一个 JSON 对象，并且只能包含以下 3 个字段：

```json
{
  "row_id": <Hard题号>,
  "completeness_score": <0-100整数>,
  "completeness_short_analysis": "<精简的中文评分依据>"
}
```

`completeness_short_analysis` 用一句精简中文概括主要优点和最关键的缺陷。不得输出任何其他字段。"""


def build_completeness_user_prompt(row_id: int | str, query: str, answer: str) -> str:
    """构建发给 judge 的 user message。"""
    answer_truncated = (
        answer if len(answer) <= 15000 else answer[:15000] + "\n\n[... 回答过长，已截断 ...]"
    )

    return f"""## Hard 题号

{row_id}

## 用户原始 Question (query)

{query}

## 模型的 Answer

{answer_truncated}

请按要求评估这道题，并只输出包含 row_id、completeness_score、completeness_short_analysis 的 JSON。"""
