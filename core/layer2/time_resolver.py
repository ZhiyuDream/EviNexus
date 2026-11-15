"""
两步法绝对时间换算（后处理）

主抽取（Layer2Extractor）保持旧prompt不变；本组件作为独立的第二步，
对抽取出的带 relative_time 的节点做一次轻量LLM调用，换算出 absolute_time。
换算规则与主抽取隔离，避免干扰content提取质量。
"""

import json
from typing import Dict, List, Any

from core.infrastructure import LLMClient, parse_llm_json


RESOLVE_PROMPT_TEMPLATE = """Resolve relative time expressions into absolute dates.

Session time (when this conversation happened): {session_time}

Nodes (id | relative_time | content):
{nodes_block}

RESOLUTION RULES:
- "yesterday" = the day BEFORE the session day (natural day boundary)
- "last week" = the week BEFORE the session week -> "the week before <session date>"
- "last month" = the month BEFORE the session month
- "last year" = the year BEFORE the session year
- "N days/weeks/months/years ago" = count back N from the session date
- "since X" = directly take X as the start time
- "this summer/week/month" = the CURRENT period containing the session date (never a future year)
- If the text contains an explicit absolute date, use it as-is
- If not resolvable, use an empty string ""

EXAMPLES:
- "yesterday" + session "8 May 2023" -> "7 May 2023"
- "last week" + session "23 Aug 2023" -> "the week before 23 August 2023"
- "last year" + session "17 August 2023" -> "2022"
- "this summer" + session "17 August 2023" -> "summer 2023"
- "4 years" + session "9 June 2023" -> "since around June 2019"

Respond with JSON only, mapping each node id to its resolved absolute time:
{{
    "node_1": "7 May 2023",
    "node_2": ""
}}"""


class RelativeTimeResolver:
    """相对时间->绝对时间换算器（两步法第二步，独立于主抽取）"""

    def __init__(self, llm_client: LLMClient, default_provider: str = "openai"):
        self.llm_client = llm_client
        self.default_provider = default_provider

    def resolve(
        self,
        nodes: List[Dict[str, Any]],
        session_time: str
    ) -> Dict[str, str]:
        """
        批量换算节点的 absolute_time

        Args:
            nodes: 抽取出的 event/state/context 节点（须含 id、relative_time）
            session_time: 会话时间

        Returns:
            {node_id: absolute_time} 映射；未换算出的节点不在结果中
        """
        targets = [n for n in nodes if n.get('relative_time')]
        if not targets:
            return {}

        nodes_block = "\n".join(
            f"- {n.get('id', '?')} | {n.get('relative_time', '')} | {str(n.get('content', ''))[:120]}"
            for n in targets
        )
        prompt = RESOLVE_PROMPT_TEMPLATE.format(
            session_time=session_time,
            nodes_block=nodes_block
        )

        try:
            response = self.llm_client.call_llm(prompt, provider=self.default_provider, call_type="layer2_time_resolution")
        except Exception as e:
            print(f"  ⚠️  时间换算LLM调用失败: {e}")
            return {}

        result = parse_llm_json(response, expected_keys=None, default=None)
        if not isinstance(result, dict):
            print(f"  ⚠️  时间换算结果解析失败: {str(response)[:100]}")
            return {}

        resolved = {}
        for n in targets:
            nid = n.get('id', '?')
            val = result.get(nid, "")
            if isinstance(val, str) and val.strip():
                resolved[nid] = val.strip()
        print(f"  🕐 换算出 {len(resolved)}/{len(targets)} 个绝对时间")
        return resolved

    def apply_to_extraction_result(
        self,
        extraction_result: Dict[str, Any],
        session_time: str,
        id_prefix: str = ""
    ) -> Dict[str, Any]:
        """
        直接对抽取结果(尚无最终id)做换算，把absolute_time写回各节点。

        抽取结果中的节点在入库时才分配 event_xx/state_xx id，因此这里用
        内容位置做临时key，由调用方按顺序对应回节点。
        """
        all_nodes = (
            extraction_result.get('events', [])
            + extraction_result.get('states', [])
            + extraction_result.get('contexts', [])
        )
        targets = [n for n in all_nodes if n.get('relative_time')]
        if not targets:
            return extraction_result

        nodes_block = "\n".join(
            f"- tmp_{i} | {n.get('relative_time', '')} | {str(n.get('content', ''))[:120]}"
            for i, n in enumerate(targets)
        )
        prompt = RESOLVE_PROMPT_TEMPLATE.format(
            session_time=session_time,
            nodes_block=nodes_block
        )

        try:
            response = self.llm_client.call_llm(prompt, provider=self.default_provider, call_type="layer2_time_resolution")
        except Exception as e:
            print(f"  ⚠️  时间换算LLM调用失败: {e}")
            return extraction_result

        result = parse_llm_json(response, expected_keys=None, default=None)
        if not isinstance(result, dict):
            print(f"  ⚠️  时间换算结果解析失败: {str(response)[:100]}")
            return extraction_result

        resolved_count = 0
        for i, n in enumerate(targets):
            val = result.get(f"tmp_{i}", "")
            if isinstance(val, str) and val.strip():
                n['absolute_time'] = val.strip()
                resolved_count += 1
        print(f"  🕐 换算出 {resolved_count}/{len(targets)} 个绝对时间")
        return extraction_result
