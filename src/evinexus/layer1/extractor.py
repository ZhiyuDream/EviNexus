"""
Layer1实体提取器

从fragment中提取实体和关系
"""

import logging

logger = logging.getLogger(__name__)

from typing import Dict, List, Any
from evinexus.infrastructure import LLMClient, parse_llm_json


class Layer1Extractor:
    """Layer1实体提取器"""

    def __init__(self, llm_client: LLMClient, default_provider: str = "openai"):
        self.llm_client = llm_client
        self.default_provider = default_provider

    def extract_from_fragment(
        self,
        fragment: Dict[str, Any],
        existing_entities: List[Dict[str, Any]] = None,
        provider: str = None,
    ) -> Dict[str, Any]:
        """
        从fragment中提取实体和关系（支持已有实体召回和关联）

        Args:
            fragment: fragment数据 {"id": "...", "content": "...", ...}
            existing_entities: 召回的已有实体列表（用于关联和补充）
            provider: LLM提供商

        Returns:
            提取结果 {"entities": [...], "relationships": [...]}
        """
        try:
            fragment_text = fragment.get("content", "")
            if not fragment_text:
                return {"entities": [], "relationships": []}

            # 构建prompt（包含已有实体信息）
            from .prompt import build_layer1_extraction_prompt

            prompt = build_layer1_extraction_prompt(
                fragment_text, existing_entities=existing_entities
            )
            if len(fragment.get("speaker_names") or []) == 2:
                user, assistant = fragment["speaker_names"]
                prompt += f"\nFor unlabeled role markers, [user] is {user} and [assistant] is {assistant}."

            # 调用LLM
            provider = provider or self.default_provider
            response = self.llm_client.call_llm(
                prompt, provider=provider, call_type="layer1_extraction"
            )

            # 解析响应
            result = self._parse_llm_response(response)
            # 添加元数据
            result["fragment_id"] = fragment.get("id", "unknown")
            result["extraction_time"] = fragment.get("time", "unknown")

            return result

        except Exception as e:
            if getattr(e, "code", None) != "content_filter":
                raise
            logger.warning(f"❌ Layer1提取失败: {e}")
            return {"entities": [], "relationships": [], "error": str(e)}

    def _parse_llm_response(self, response: str) -> Dict[str, Any]:
        """
        解析LLM响应（使用JSON修复工具）

        Args:
            response: LLM响应文本

        Returns:
            解析后的结果
        """
        # 使用JSON修复工具解析
        default_result = {"entities": [], "relationships": []}
        data = parse_llm_json(
            response, expected_keys=["entities", "relationships"], default=default_result
        )

        if data is None:
            return default_result

        # 过滤无效的实体和关系
        entities = data.get("entities", [])
        relationships = data.get("relationships", [])

        # 验证实体：必须有name
        valid_entities = []
        for entity in entities:
            if entity.get("name"):
                links = entity.get("link_to_existing") or []
                links = links if isinstance(links, list) else [links]
                normalized_links = []
                for link in links:
                    endpoints = link.get("existing_entity_id") if isinstance(link, dict) else link
                    endpoints = endpoints if isinstance(endpoints, list) else [endpoints]
                    for endpoint in endpoints:
                        if isinstance(endpoint, str) and endpoint.strip():
                            normalized_links.append(
                                dict(link, existing_entity_id=endpoint.strip())
                                if isinstance(link, dict)
                                else endpoint.strip()
                            )
                        else:
                            logger.warning(f"  ⚠️  LLM提取了无效实体关联端点: {endpoint!r}")
                valid_entities.append(dict(entity, link_to_existing=normalized_links))
            else:
                logger.warning(f"  ⚠️  LLM提取了无效实体（无name）: {entity}")

        # 验证关系：必须有source和target
        valid_relationships = []
        for relation in relationships:
            if relation.get("source") and relation.get("target"):
                # Some responses group endpoints in arrays. Represent each
                # binary relation separately, retaining every named endpoint.
                sources = relation["source"]
                targets = relation["target"]
                sources = sources if isinstance(sources, list) else [sources]
                targets = targets if isinstance(targets, list) else [targets]
                for source in sources:
                    for target in targets:
                        if (
                            isinstance(source, str)
                            and source.strip()
                            and isinstance(target, str)
                            and target.strip()
                        ):
                            valid_relationships.append(
                                dict(relation, source=source.strip(), target=target.strip())
                            )
                        else:
                            logger.warning(f"  ⚠️  LLM提取了无效关系端点: {source!r} -> {target!r}")
            else:
                logger.warning(f"  ⚠️  LLM提取了无效关系（缺少source/target）: {relation}")

        return {"entities": valid_entities, "relationships": valid_relationships}
