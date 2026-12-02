"""
Layer2 Extraction Prompt

从fragment中提取时间线信息（事件、状态、上下文）
"""

import json
from typing import List, Dict, Any


from pathlib import Path
from string import Template

_TEMPLATE = Template(Path(__file__).with_name("extract.txt").read_text(encoding="utf-8"))
_EXISTING = Template(Path(__file__).with_name("existing.txt").read_text(encoding="utf-8"))


def build_layer2_extraction_prompt(
    fragment_text, session_time, layer1_entities, existing_layer2_nodes: List[Dict[str, Any]] = None
):
    """
    构建Layer2提取prompt

    Args:
        fragment_text: fragment文本内容
        session_time: 会话时间信息
        layer1_entities: Layer1提取的实体列表（用于参考）

    Returns:
        str: 构建的prompt
    """
    # 格式化实体列表
    entities_str = (
        "\n".join(
            [
                f"- {entity.get('id', '')} | {entity.get('name', '')} | {entity.get('entity_kind', '')} | "
                f"aliases: {', '.join(a['label'] for a in entity.get('aliases') or [])}: {entity.get('content', '')}"
                for entity in layer1_entities
            ]
        )
        if layer1_entities
        else "No entities available"
    )

    # 格式化已有Layer2节点信息
    existing_nodes_section = ""
    if existing_layer2_nodes:
        existing_nodes_list = []
        for node in existing_layer2_nodes:
            node_id = node.get("id", "unknown")
            node_type = node.get("type", "unknown")
            node_content = node.get("content", "")
            existing_nodes_list.append(
                f"- ID: {node_id}, Type: {node_type}, Content: {node_content}"
            )
            frames = [
                {
                    key: frame[key]
                    for key in ("predicate", "status", "polarity", "arguments", "outcome")
                    if key in frame
                }
                for frame in (node.get("frames") or [])[:3]
            ]
            if frames:
                existing_nodes_list.append(
                    "  Earlier facts: " + json.dumps(frames, ensure_ascii=False)
                )
        existing_nodes_section = _EXISTING.substitute(items="\n".join(existing_nodes_list))

    return _TEMPLATE.substitute(
        fragment_text=fragment_text,
        session_time=session_time,
        entities_str=entities_str,
        existing_nodes_section=existing_nodes_section,
    )
