from pathlib import Path
import re
import json
from typing import Dict, Any

ACCURACY_PROMPT = Path(__file__).with_name("judge.txt").read_text()


def extract_json(text: str) -> str:
    """从文本中提取JSON内容"""
    # 尝试找到JSON对象
    json_match = re.search(r'\{[^{}]*"label"[^{}]*\}', text, re.DOTALL)
    if json_match:
        return json_match.group(0)
    # 如果没有找到，尝试提取整个JSON
    json_match = re.search(r"\{.*\}", text, re.DOTALL)
    if json_match:
        return json_match.group(0)
    return text


def evaluate_answer_with_llm_judge(
    question: str,
    gold_answer: str,
    generated_answer: str,
    llm_client,
    model: str = "gpt-4o-mini",
    raise_on_error: bool = False,
) -> Dict[str, Any]:
    """
    使用LLM Judge评估答案

    Args:
        question: 问题
        gold_answer: 期望答案（ground truth）
        generated_answer: 生成的答案
        llm_client: LLM客户端
        model: 评估模型（默认gpt-4o-mini）

    Returns:
        Dict包含: label (CORRECT/WRONG), score (1/0), reasoning
    """
    try:
        prompt = ACCURACY_PROMPT.format(
            question=question, gold_answer=gold_answer, generated_answer=generated_answer
        )

        # 调用LLM进行评估
        response = llm_client.call_llm(
            prompt=prompt,
            model=model,
            provider=None,  # 使用配置中的provider
            call_type="judge",
        )

        # 解析JSON响应
        try:
            json_text = extract_json(response)
            result = json.loads(json_text)
            label = result.get("label", "" if raise_on_error else "WRONG").upper()
        except (json.JSONDecodeError, KeyError):
            if raise_on_error:
                labels = set(re.findall(r"\b(?:CORRECT|WRONG)\b", response.upper()))
                if len(labels) != 1:
                    raise ValueError("Judge response has no unambiguous label")
                label = labels.pop()
            # 如果JSON解析失败，尝试从文本中提取
            elif "CORRECT" in response.upper():
                label = "CORRECT"
            else:
                label = "WRONG"

        if raise_on_error and label not in ("CORRECT", "WRONG"):
            raise ValueError(f"Invalid judge label: {label}")
        score = 1 if label == "CORRECT" else 0
        reasoning = response.strip()

        return {"label": label, "score": score, "reasoning": reasoning}
    except Exception as e:
        if raise_on_error:
            raise
        print(f"⚠️  LLM Judge评估失败: {e}")
        return {"label": "WRONG", "score": 0, "reasoning": f"评估失败: {str(e)}"}
