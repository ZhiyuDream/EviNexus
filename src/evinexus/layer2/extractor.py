"""
Layer2提取器

从fragment中提取时间线信息（事件、状态、上下文）
"""

import logging

logger = logging.getLogger(__name__)

from typing import Dict, List, Any
from evinexus.infrastructure import LLMClient, parse_llm_json
from .prompt import build_layer2_extraction_prompt


class Layer2Extractor:
    """Layer2时间线提取器"""

    def __init__(self, llm_client: LLMClient, default_provider: str = "openai"):
        self.llm_client = llm_client
        self.default_provider = default_provider

    def extract_from_fragment(
        self,
        fragment: Dict[str, Any],
        layer1_entities: List[Dict[str, Any]],
        existing_layer2_nodes: List[Dict[str, Any]] = None,
        provider: str = None,
    ) -> Dict[str, Any]:
        """
        从fragment中提取时间线信息（支持已有节点召回和关联）

        Args:
            fragment: fragment数据 {"id": "...", "content": "...", "time": "..."}
            layer1_entities: Layer1提取的实体列表
            existing_layer2_nodes: 召回的已有Layer2节点列表（用于关联）
            provider: LLM提供商

        Returns:
            提取结果 {"events": [...], "states": [...], "contexts": [...]}
        """
        try:
            fragment_text = fragment.get("content", "")
            session_time = fragment.get("time", "unknown")

            if not fragment_text:
                return {"events": [], "states": [], "contexts": []}

            # 构建prompt（包含已有节点信息）
            prompt = build_layer2_extraction_prompt(
                fragment_text,
                session_time,
                layer1_entities,
                existing_layer2_nodes=existing_layer2_nodes,
            )
            if len(fragment.get("speaker_names") or []) == 2:
                user, assistant = fragment["speaker_names"]
                prompt += f"\nFor unlabeled role markers, [user] is {user} and [assistant] is {assistant}."

            # 调用LLM
            provider = provider or self.default_provider
            response = self.llm_client.call_llm(
                prompt, provider=provider, call_type="layer2_extraction"
            )

            # 解析响应
            result = self._parse_llm_response(response)

            # 添加元数据
            result["fragment_id"] = fragment.get("id", "unknown")
            result["extraction_time"] = session_time

            return result

        except Exception as e:
            if getattr(e, "code", None) != "content_filter":
                raise
            logger.warning(f"❌ Layer2提取失败: {e}")
            return {"events": [], "states": [], "contexts": [], "error": str(e)}

    def _parse_llm_response(self, response: str) -> Dict[str, Any]:
        """
        解析LLM响应（使用JSON修复工具）

        Args:
            response: LLM响应文本

        Returns:
            解析后的结果
        """
        # 使用JSON修复工具解析
        default_result = {"events": [], "states": [], "contexts": []}
        data = parse_llm_json(
            response, expected_keys=["events", "states", "contexts"], default=default_result
        )

        if data is None:
            return default_result

        return {
            "events": data.get("events", []),
            "states": data.get("states", []),
            "contexts": data.get("contexts", []),
        }
