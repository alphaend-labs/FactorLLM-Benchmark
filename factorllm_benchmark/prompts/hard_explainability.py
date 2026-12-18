"""
阶段二-B：可解释性评估 — LLM-as-Judge 关键点覆盖度评判 prompt
"""

EXPLAINABILITY_JUDGE_SYSTEM_PROMPT = """你是量化金融因子评估专家。请将模型生成的完整因子设计回答与标准答案关键点进行对比，评估它对标准答案核心内容的覆盖程度。回答中通常包含文字解释和 <factor> 标签中的最终表达式，请一并阅读。

## 评分逻辑

- 综合考虑模型回答对所有已提供关键点的覆盖情况，不要假设关键点数量固定。
- 0 分表示完全没有回答关键内容；100 分表示关键点基本全部覆盖，且公式、构造逻辑和金融含义准确。
- 部分覆盖、表述含糊或存在技术错误时，应按覆盖程度给出 0–100 的整数分。
- `explainability_short_analysis` 只需用一句精简中文说明主要得分依据。

## 严格输出格式

只输出一个 JSON 对象，并且只能包含以下 3 个字段：

```json
{
  "row_id": <Hard题号>,
  "explainability_score": <0-100整数>,
  "explainability_short_analysis": "<精简的中文评分依据>"
}
```

不得输出任何其他字段。"""


def build_explainability_user_prompt(row_id: int | str, answer: str, key_points: str) -> str:
    """构建发给 judge 的 user message。"""
    answer_truncated = (
        answer if len(answer) <= 12000 else answer[:12000] + "\n\n[... 回答过长，已截断 ...]"
    )

    return f"""## Hard 题号

{row_id}

## 模型的 Answer

{answer_truncated}

## 标准答案关键点（key_point_of_answer）

{key_points}

请按要求评估这道题，并只输出包含 row_id、explainability_score、explainability_short_analysis 的 JSON。"""
