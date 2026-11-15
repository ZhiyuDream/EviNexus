"""
高层抽象提取器（Layer N -> Layer N+1，N>=3）

对每个聚类调用一次LLM，提炼摘要、模式、偏好和行为规则
"""

from typing import Dict, List, Any
from core.infrastructure import LLMClient
from .extractor import Layer3Extractor
from .prompt import build_abstraction_prompt


class HigherLayerExtractor(Layer3Extractor):
    """递归高层抽象提取器"""

    def __init__(self, llm_client: LLMClient, token_tracker=None, default_provider: str = "openai"):
        super().__init__(llm_client, token_tracker, default_provider)

    def abstract_cluster(
        self,
        nodes: List[Dict[str, Any]],
        source_layer: int,
        target_layer: int
    ) -> Dict[str, Any]:
        """
        把一个cluster的Layer N节点抽象为Layer N+1描述

        Args:
            nodes: cluster内的Layer N节点列表
            source_layer: 来源层（N）
            target_layer: 目标层（N+1）

        Returns:
            {"event_cluster": {...}, "patterns": [...], "preferences": [...],
             "behavior_rules": [...]}, using the same schema/parser as L2→L3.
        """
        default_result = self._parse_llm_response('{}')

        if not nodes:
            return default_result

        try:
            prompt = build_abstraction_prompt(source_layer, target_layer, nodes)

            if self.token_tracker:
                response, usage = self.llm_client.call_llm(
                    prompt,
                    provider=self.default_provider,
                    return_usage=True,
                    call_type=f"layer{target_layer}_abstraction"
                )
                self.token_tracker.record_llm_call(
                    f"layer{target_layer}_abstraction", usage, provider=self.default_provider
                )
            else:
                response = self.llm_client.call_llm(
                    prompt,
                    provider=self.default_provider,
                    call_type=f"layer{target_layer}_abstraction"
                )

            return self._parse_llm_response(response)

        except Exception as e:
            print(f"❌ Layer{target_layer}抽象提取失败: {e}")
            return {**default_result, "error": str(e)}
