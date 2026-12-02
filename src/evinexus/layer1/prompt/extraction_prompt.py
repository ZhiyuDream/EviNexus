"""
Layer1实体和关系提取Prompt
"""

from typing import List, Dict, Any

from pathlib import Path
from string import Template

_TEMPLATE = Template(Path(__file__).with_name("extract.txt").read_text(encoding="utf-8"))
_EXISTING = Template(Path(__file__).with_name("existing.txt").read_text(encoding="utf-8"))


def build_layer1_extraction_prompt(
    fragment_text: str, existing_entities: List[Dict[str, Any]] = None
) -> str:
    """
    构建Layer1提取prompt（支持已有实体召回和关联）

    Args:
        fragment_text: Fragment的对话内容
        existing_entities: 召回的已有实体列表（用于关联和补充）

    Returns:
        提取prompt
    """
    # 格式化已有实体信息
    existing_entities_section = ""
    if existing_entities:
        existing_entities_list = []
        for entity in existing_entities:
            entity_id = entity.get("id", "unknown")
            entity_name = entity.get("name", "")
            entity_content = entity.get("content", "")
            aliases = ", ".join(a["label"] for a in entity.get("aliases") or [])
            existing_entities_list.append(
                f"- ID: {entity_id}, Name: {entity_name}, Kind: {entity.get('entity_kind', '')}, "
                f"Aliases: {aliases}, Content: {entity_content}"
            )
        existing_entities_section = (
            _EXISTING.substitute(items="\n".join(existing_entities_list)) + "    "
        )

    return _TEMPLATE.substitute(
        fragment_text=fragment_text, existing_entities_section=existing_entities_section
    )
