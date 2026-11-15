"""Reuse the pattern-extraction task with already extracted memory items."""

from .extraction_prompt import build_pattern_analysis_prompt


def build_abstraction_prompt(source_layer: int, target_layer: int, nodes) -> str:
    """
    构建高层抽象prompt

    Args:
        source_layer: 来源层（N）
        target_layer: 目标层（N+1）
        nodes: 待抽象的 Layer N 节点列表

    Returns:
        str: 构建的prompt
    """
    # Layers determine storage, not the model's instructions. The extraction
    # task and JSON schema are shared with L2→L3; only the input block changes.
    return build_pattern_analysis_prompt([], [], [], memory_items=nodes[:30])
