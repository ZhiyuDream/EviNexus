"""Shared answer grading without importing the QA runner or model configuration."""

import json
import re
from typing import Dict, Any

# LLM Judge评估的Prompt
ACCURACY_PROMPT = """
Your task is to label an answer to a question as 'CORRECT' or 'WRONG'. You will be given the following data:
    (1) a question (posed by one user to another user), 
    (2) a 'gold' (ground truth) answer, 
    (3) a generated answer
which you will score as CORRECT/WRONG.

The point of the question is to ask about something one user should know about the other user based on their prior conversations.
The gold answer will usually be a concise and short answer that includes the referenced topic, for example:
Question: Do you remember what I got the last time I went to Hawaii?
Gold answer: A shell necklace
The generated answer might be much longer, but you should be generous with your grading - as long as it touches on the same topic as the gold answer, it should be counted as CORRECT. 

For time related questions, the gold answer will be a specific date, month, year, etc. The generated answer might be much longer or use relative time references (like "last Tuesday" or "next month"), but you should be generous with your grading - as long as it refers to the same date or time period as the gold answer, it should be counted as CORRECT. Even if the format differs (e.g., "May 7th" vs "7 May"), consider it CORRECT if it's the same date.

Now it's time for the real question:
Question: {question}
Gold answer: {gold_answer}
Generated answer: {generated_answer}

First, provide a short (one sentence) explanation of your reasoning, then finish with CORRECT or WRONG. 
Do NOT include both CORRECT and WRONG in your response, or it will break the evaluation script.

Just return the label CORRECT or WRONG in a json format with the key as "label".
"""


def extract_json(text: str) -> str:
    """从文本中提取JSON内容"""
    # 尝试找到JSON对象
    json_match = re.search(r'\{[^{}]*"label"[^{}]*\}', text, re.DOTALL)
    if json_match:
        return json_match.group(0)
    # 如果没有找到，尝试提取整个JSON
    json_match = re.search(r'\{.*\}', text, re.DOTALL)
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
            question=question,
            gold_answer=gold_answer,
            generated_answer=generated_answer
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
        
        return {
            "label": label,
            "score": score,
            "reasoning": reasoning
        }
    except Exception as e:
        if raise_on_error:
            raise
        print(f"⚠️  LLM Judge评估失败: {e}")
        return {
            "label": "WRONG",
            "score": 0,
            "reasoning": f"评估失败: {str(e)}"
        }


