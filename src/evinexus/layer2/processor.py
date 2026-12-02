"""
Layer2处理器

协调提取、存储和缓存的完整流程
"""

import logging

logger = logging.getLogger(__name__)

from typing import Dict, List, Any
from evinexus.infrastructure import LLMClient, UnifiedCache
from .extractor import Layer2Extractor
from .reference_recall import extend_reference_candidates


from evinexus.memory_schema import entity_names, frame_identity, key, validated_frames


class Layer2Processor:
    """Layer2处理器"""

    def __init__(
        self,
        llm_client: LLMClient,
        cache: UnifiedCache,
        default_provider: str = "openai",
    ):
        self.extractor = Layer2Extractor(llm_client, default_provider=default_provider)
        self.cache = cache
        # 计数器
        self.event_counter = 0
        self.state_counter = 0
        self.context_counter = 0

    def process_fragment(
        self,
        fragment: Dict[str, Any],
        namespace: str,
        layer1_entities: List[Dict[str, Any]],
        existing_layer2_nodes: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        处理单个fragment，提取时间线信息

        Args:
            fragment: fragment数据
            namespace: 命名空间
            layer1_entities: Layer1提取的实体列表

        Returns:
            处理统计信息
        """
        fragment_id = fragment.get("id")

        existing_layer2_nodes = extend_reference_candidates(
            fragment, existing_layer2_nodes, self.cache.cache["nodes"]
        )

        # Phase 1: 提取时间线信息（包含关联判断，一次LLM调用）
        logger.debug("\n🤖 Phase 1: 提取时间线信息（包含关联判断）...")
        extraction_result = self.extractor.extract_from_fragment(
            fragment, layer1_entities, existing_layer2_nodes=existing_layer2_nodes
        )

        events = extraction_result.get("events", [])
        states = extraction_result.get("states", [])
        contexts = extraction_result.get("contexts", [])
        seen_frames = set()
        for item in events + states + contexts:
            stored = []
            for frame in validated_frames(
                item.get("frames"), fragment, layer1_entities, existing_layer2_nodes
            ):
                identity = frame_identity(frame)
                if identity not in seen_frames:
                    stored.append(frame)
                    seen_frames.add(identity)
            item["frames"] = stored

        logger.debug(
            f"✅ 提取了 {len(events)} 个事件, {len(states)} 个状态, {len(contexts)} 个上下文"
        )

        if not events and not states and not contexts:
            logger.debug("ℹ️  无提取结果，跳过Layer2处理")
            return {"events_created": 0, "states_created": 0, "contexts_created": 0}

        # Phase 2: 批量创建节点（处理link_to_existing）
        nodes_to_create = []
        event_records = []
        event_ids = []
        state_records = []
        context_records = []
        fragment_edges = []  # Fragment到Layer2节点的连接边 [(fragment_id, node_id, rel_type)]
        for event in events:
            event["fragment_id"] = fragment_id
            self.event_counter += 1
            event_id = f"event_{self.event_counter}"
            event_ids.append(event_id)
            event_records.append((event_id, event))
            node = {
                "id": event_id,
                "type": "event",
                "content": event.get("content", ""),
                "participants": event.get("participants", []),
                "location": event.get("location"),
                "conversation_time": event.get("conversation_time"),
                "relative_time": event.get("relative_time"),
                "absolute_time": event.get("absolute_time"),
                "frames": event.get("frames", []),
                "layer": 2,
            }
            nodes_to_create.append(node)
            fragment_edges.append((fragment_id, event_id, "contains"))

            link_to_existing = event.get("link_to_existing", [])
            if link_to_existing:
                for existing_node_id in link_to_existing:
                    if isinstance(existing_node_id, str):
                        fragment_edges.append((fragment_id, existing_node_id, "related_to"))
                        logger.debug(f"  🔗 新事件 {event_id} 关联到已有事件 {existing_node_id}")

        # 创建状态节点
        for state in states:
            action = state.get("action", "create_new")  # 默认为create_new

            if action == "create_new":
                self.state_counter += 1
                state_id = f"state_{self.state_counter}"
                state_records.append((state_id, state))

                node = {
                    "id": state_id,
                    "type": "state",
                    "content": state.get("content", ""),
                    "participants": state.get("participants", []),
                    "conversation_time": state.get("conversation_time"),
                    "relative_time": state.get("relative_time"),
                    "absolute_time": state.get("absolute_time"),
                    "duration": state.get("duration"),
                    "frames": state.get("frames", []),
                    "layer": 2,
                }
                nodes_to_create.append(node)

                # 创建fragment → 新状态的连接边
                fragment_edges.append((fragment_id, state_id, "contains"))

                # 处理link_to_existing
                link_to_existing = state.get("link_to_existing", [])
                if link_to_existing:
                    for existing_node_id in link_to_existing:
                        if isinstance(existing_node_id, str):
                            fragment_edges.append((fragment_id, existing_node_id, "related_to"))
                            logger.debug(
                                f"  🔗 新状态 {state_id} 关联到已有状态 {existing_node_id}"
                            )

        # 创建上下文节点
        for context in contexts:
            action = context.get("action", "create_new")  # 默认为create_new

            if action == "create_new":
                self.context_counter += 1
                context_id = f"context_{self.context_counter}"
                context_records.append((context_id, context))

                node = {
                    "id": context_id,
                    "type": "context",
                    "content": context.get("content", ""),
                    "affected_entities": context.get("affected_entities", []),
                    "conversation_time": context.get("conversation_time"),
                    "relative_time": context.get("relative_time"),
                    "absolute_time": context.get("absolute_time"),
                    "impact": context.get("impact"),
                    "frames": context.get("frames", []),
                    "layer": 2,
                }
                nodes_to_create.append(node)

                # 创建fragment → 新上下文的连接边
                fragment_edges.append((fragment_id, context_id, "occurs_in"))

                # 处理link_to_existing
                link_to_existing = context.get("link_to_existing", [])
                if link_to_existing:
                    for existing_node_id in link_to_existing:
                        if isinstance(existing_node_id, str):
                            fragment_edges.append((fragment_id, existing_node_id, "related_to"))
                            logger.debug(
                                f"  🔗 新上下文 {context_id} 关联到已有上下文 {existing_node_id}"
                            )

        # Phase 3: 不立即添加到cache，而是返回节点（供后续统一批量生成embedding和写入Neo4j）
        if nodes_to_create:
            logger.debug(f"\n📦 准备创建 {len(nodes_to_create)} 个时间线节点...")

        # Phase 4: 准备结构性边信息（Layer2节点到Entity的边）
        structural_edges = []  # Layer2节点到Entity的结构性边 [(source_id, target_id, rel_type)]

        # 准备事件到Entity的边
        for event_id, event_data in event_records:
            structural_edges.extend(
                (event_id, entity_id, "involves")
                for entity_id in self._connected_entities(
                    event_data, "participants", layer1_entities
                )
            )
            logger.debug(f"  ✅ 准备事件: {event_data.get('content', '')[:50]}...")

        # 准备状态到Entity的边
        for state_id, state_data in state_records:
            # 创建state -> entity的参与者边
            structural_edges.extend(
                (state_id, entity_id, "describes")
                for entity_id in self._connected_entities(
                    state_data, "participants", layer1_entities
                )
            )

            logger.debug(f"  ✅ 准备状态: {state_data.get('content', '')[:50]}...")

        # 准备上下文到Entity的边
        for context_id, context_data in context_records:
            # 创建context -> entity的影响边
            structural_edges.extend(
                (context_id, entity_id, "affects")
                for entity_id in self._connected_entities(
                    context_data, "affected_entities", layer1_entities
                )
            )

            logger.debug(f"  ✅ 准备上下文: {context_data.get('content', '')[:50]}...")

        logger.debug("\n✅ Layer2处理完成")

        return {
            "events_created": len(event_ids),
            "states_created": len(state_records),
            "contexts_created": len(context_records),
            "created_nodes": nodes_to_create,
            "fragment_edges": fragment_edges,
            "structural_edges": structural_edges,
        }

    def _find_matching_entities(self, entity_name: str, layer1_entities: List[Dict]) -> List[str]:
        """
        根据名称查找匹配的entity ID

        Args:
            entity_name: 实体名称（如 "user", "shopping mall"）
            layer1_entities: Layer1创建的实体列表

        Returns:
            匹配的entity ID列表
        """
        name = key(entity_name)
        matches = list(
            dict.fromkeys(
                entity["id"]
                for entity in layer1_entities
                if entity.get("id") and name in entity_names(entity)
            )
        )
        return matches if len(matches) == 1 else []

    def _connected_entities(self, item, legacy_field, entities):
        references = [
            argument["entity_id"]
            for frame in item.get("frames") or []
            for argument in frame["arguments"]
            if argument.get("entity_id")
        ]
        legacy = [
            eid
            for name in item.get(legacy_field) or []
            for eid in self._find_matching_entities(name, entities)
        ]
        return dict.fromkeys([*references, *legacy])
