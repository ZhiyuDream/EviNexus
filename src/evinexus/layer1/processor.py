"""
Layer1处理器

协调提取、召回、冲突解决和存储的完整流程
"""

import logging

logger = logging.getLogger(__name__)

import json
import re
from typing import List, Dict, Any, Optional
from evinexus.infrastructure import LLMClient, UnifiedCache
from .extractor import Layer1Extractor
from .neo4j_storage import Layer1Neo4jStorage
from ..infrastructure.neo4j_client import Neo4jClient
from evinexus.config import Config
from evinexus.memory_schema import (
    database_json,
    entity_fields,
    entity_names,
    key,
    predicate,
    source_reference,
    speaker_names,
)


class Layer1Processor:
    """Layer1处理器"""

    def __init__(
        self,
        llm_client: LLMClient,
        cache: UnifiedCache,
        neo4j_client: Neo4jClient = None,
        namespace: str = "default",
        config: Optional[Config] = None,
    ):
        self.extractor = Layer1Extractor(llm_client, default_provider=config.llm_provider)

        # 使用Neo4jStorage替代文件存储
        if neo4j_client:
            self.storage = Layer1Neo4jStorage(neo4j_client, namespace)
        else:
            self.storage = None  # 如果没有Neo4j客户端，storage为None（数据将通过统一写入）
        self.cache = cache

        # 计数器
        self.entity_counter = 0
        self.relation_counter = 0

    def process_fragment(
        self, fragment: Dict[str, Any], namespace: str, existing_entities: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        处理单个fragment

        Args:
            fragment: fragment数据
            namespace: 命名空间

        Returns:
            处理统计信息
        """
        known_speakers = speaker_names(fragment)
        store = self.cache.cache["nodes"]
        candidates = {
            entity["id"]: store.get(entity["id"], entity)
            for entity in existing_entities
            if entity.get("id")
        }
        spoken = key(fragment.get("content"))
        exact = []
        anchored = {}
        for entity_id, entity in store.items():
            if entity.get("layer") != 1 or not entity.get("active", True):
                continue
            label = key(entity.get("name"))
            if label in known_speakers and entity.get("entity_kind", "person") == "person":
                anchored.setdefault(label, []).append(entity)
            elif any(
                len(name) >= 3 and re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", spoken)
                for name in entity_names(entity)
            ):
                exact.append(entity)
        for entities_for_name in anchored.values():
            for entity in entities_for_name[:2]:
                candidates.setdefault(entity["id"], entity)
        for entity in exact[-12:]:
            candidates.setdefault(entity["id"], entity)
        existing_entities = list(candidates.values())

        # Phase 1: 提取实体和关系（包含关联和补充判断，一次LLM调用）
        logger.debug("\n🤖 Phase 1: 提取实体和关系（包含关联和补充判断）...")
        extraction_result = self.extractor.extract_from_fragment(
            fragment, existing_entities=existing_entities
        )

        entities = extraction_result.get("entities", [])
        relationships = extraction_result.get("relationships", [])
        for entity in entities:
            name = key(entity.get("name"))
            matches = anchored.get(name, [])
            if name in known_speakers:
                entity["entity_kind"] = "person"
            if name in known_speakers and len(matches) == 1:
                entity.update(
                    action="update_existing",
                    existing_entity_id=matches[0]["id"],
                    entity_kind="person",
                )

        logger.debug(f"✅ 提取了 {len(entities)} 个实体, {len(relationships)} 个关系")

        if not entities and not relationships:
            logger.debug("ℹ️  无提取结果，跳过处理")
            return {
                "entities_created": 0,
                "relations_created": 0,
                "referenced_entities": existing_entities,
            }

        # Phase 2: 执行决策（处理create_new/update_existing/link_to_existing）
        logger.debug("\n⚡ Phase 2: 执行决策...")
        fragment_id = fragment.get("id")  # 获取fragment ID用于创建连接边
        stats = self._execute_decisions_from_extraction(
            entities,
            relationships,
            namespace,
            fragment_id=fragment_id,
            existing_entities=existing_entities,
            fragment=fragment,
        )
        stats["referenced_entities"] = [
            store.get(entity["id"], entity) for entity in existing_entities
        ]

        logger.debug("\n✅ Fragment处理完成:")
        logger.debug(f"  - 创建实体: {stats['entities_created']}")
        logger.debug(f"  - 更新实体: {stats['entities_updated']}")
        logger.debug(f"  - 创建关系: {stats['relations_created']}")
        logger.debug(f"  - 更新关系: {stats['relations_updated']}")

        return stats

    def _execute_decisions_from_extraction(
        self,
        entities: List[Dict[str, Any]],
        relationships: List[Dict[str, Any]],
        namespace: str,
        fragment_id: str = None,
        existing_entities: List[Dict[str, Any]] = None,
        fragment: Dict[str, Any] = None,
    ) -> Dict[str, Any]:
        """
        从提取结果执行决策（处理create_new/update_existing/link_to_existing）

        Args:
            entities: 提取的实体列表（包含action字段）
            relationships: 提取的关系列表（包含action字段）
            namespace: 命名空间
            fragment_id: 源fragment的ID
            existing_entities: 已有实体列表（用于查找existing_entity_id）

        Returns:
            统计信息和创建的节点/边
        """
        fragment = fragment or {"id": fragment_id}
        stats = {
            "entities_created": 0,
            "entities_updated": 0,
            "relations_created": 0,
            "relations_updated": 0,
            "integration_decisions": [],
            "updated_entities": [],
        }

        # 创建已有实体的ID映射（用于查找）
        existing_entity_map = {}
        if existing_entities:
            for entity in existing_entities:
                entity_id = entity.get("id")
                entity_name = key(entity.get("name"))
                if entity_id and entity_name:
                    existing_entity_map[entity_name] = entity_id

        # 收集需要批量创建的实体和关系
        nodes_to_create = []
        edges_to_create = []
        fragment_entity_edges = []  # Fragment到Entity的连接边

        # 处理实体
        for entity in entities:
            action = entity.get("action", "create_new")  # 默认为create_new

            if action == "create_new":
                # 创建新实体
                entity_name = entity.get("name", "").strip()
                entity_content = entity.get("content", "").strip()

                if not entity_name:
                    logger.warning(f"  ⚠️  跳过空name的实体: {entity}")
                    continue

                self.entity_counter += 1
                entity_id = f"entity_{self.entity_counter}"

                node = {
                    "id": entity_id,
                    "type": "entity",
                    "name": entity_name,
                    "content": entity_content,
                    "layer": 1,
                    "active": True,
                    "mention_count": 1,
                    **entity_fields(entity, fragment),
                }
                nodes_to_create.append(node)
                stats["entities_created"] += 1

                # 处理link_to_existing（新实体与已有实体建立关系）
                link_to_existing = entity.get("link_to_existing", [])
                if link_to_existing:
                    for link_info in link_to_existing:
                        if isinstance(link_info, dict):
                            existing_entity_id = link_info.get("existing_entity_id")
                            relation_type = (
                                predicate(link_info.get("relation_type")) or "RELATED_TO"
                            )
                            relation_content = link_info.get("relation_content", "")
                            reference = source_reference(fragment, link_info.get("quotes"))
                        else:
                            # 兼容旧格式（只有entity_id字符串）
                            existing_entity_id = link_info
                            relation_type = "RELATED_TO"
                            relation_content = ""
                            reference = None

                        if existing_entity_id:
                            # 创建新实体到已有实体的关系
                            self.relation_counter += 1
                            edge_id = f"edge_{self.relation_counter}"
                            edge = {
                                "id": edge_id,
                                "source": entity_id,
                                "target": existing_entity_id,
                                "content": relation_content,
                                "type": relation_type,
                                "layer": 1,
                                "active": True,
                            }
                            if reference:
                                edge["properties"] = {
                                    "source_refs_json": database_json([reference])
                                }
                            edges_to_create.append(edge)
                            stats["relations_created"] += 1
                            logger.debug(
                                f"  🔗 新实体 {entity_name} 关联到已有实体 {existing_entity_id}"
                            )

                # 创建fragment → 新实体的连接边
                if fragment_id:
                    fragment_entity_edges.append((fragment_id, entity_id))

            elif action == "update_existing":
                # 更新已有实体
                existing_entity_id = entity.get("existing_entity_id")
                prior_node = self.cache.cache["nodes"].get(existing_entity_id, {})
                updated_content = entity.get("content") or prior_node.get("content", "")

                if existing_entity_id and updated_content:
                    # 验证节点是否存在于cache中
                    if existing_entity_id not in self.cache.cache["nodes"]:
                        logger.warning(
                            f"  ⚠️  节点 {existing_entity_id} 不在cache中，可能来自Neo4j但尚未写入cache"
                        )
                        logger.warning("  ⚠️  跳过更新，改为创建新实体")
                        # 如果节点不在cache中，改为创建新实体
                        self.entity_counter += 1
                        entity_id = f"entity_{self.entity_counter}"
                        node = {
                            "id": entity_id,
                            "type": "entity",
                            "name": entity.get("name", "").strip(),
                            "content": updated_content,
                            "layer": 1,
                            "active": True,
                            **entity_fields(entity, fragment),
                        }
                        nodes_to_create.append(node)
                        stats["entities_created"] += 1
                        if fragment_id:
                            fragment_entity_edges.append((fragment_id, entity_id))
                        logger.debug(f"  ✅ 改为创建新实体 {entity_id}")
                    else:
                        # 节点存在于cache中，正常更新
                        previous_content = self.cache.cache["nodes"][existing_entity_id].get(
                            "content", ""
                        )
                        stats["integration_decisions"].append(
                            {
                                "fragment_id": fragment_id,
                                "entity_name": entity.get("name", ""),
                                "existing_entity_id": existing_entity_id,
                                "previous_content": previous_content,
                                "updated_content": updated_content,
                            }
                        )
                        if self.storage:
                            fields = entity_fields(entity, fragment, prior_node)
                            db_fields = {k: v for k, v in fields.items() if k != "aliases"}
                            if fields.get("aliases"):
                                db_fields["aliases_json"] = database_json(fields["aliases"])
                            self.storage.update_node(
                                existing_entity_id,
                                content=updated_content,
                                namespace=namespace,
                                active=True,
                                **db_fields,
                            )
                        self.cache.update_node(
                            existing_entity_id,
                            new_content=updated_content,
                            **entity_fields(entity, fragment, prior_node),
                        )
                        stats["updated_entities"].append(
                            self.cache.cache["nodes"][existing_entity_id]
                        )
                        stats["entities_updated"] += 1

                        # 创建fragment → 已有实体的连接边
                        if fragment_id:
                            fragment_entity_edges.append((fragment_id, existing_entity_id))
                        logger.debug(f"  ✏️  更新已有实体 {existing_entity_id}")
                else:
                    logger.warning(f"  ⚠️  跳过无效的update_existing实体: {entity}")

        new_entity_map = {}
        for node in nodes_to_create:
            for label in entity_names(node):
                new_entity_map.setdefault(label, node["id"])

        # 处理关系
        for relation in relationships:
            action = relation.get("action", "create_new")  # 默认为create_new

            if action == "create_new":
                # 创建新关系
                source = relation.get("source", "").strip()
                target = relation.get("target", "").strip()
                content = relation.get("content", "").strip()

                if not source or not target:
                    logger.warning(f"  ⚠️  跳过空source/target的关系: {relation}")
                    continue

                # 查找source和target的entity_id（可能是name，需要转换为id）
                source_id = self._find_entity_id_by_name(
                    source, new_entity_map, existing_entity_map
                )
                target_id = self._find_entity_id_by_name(
                    target, new_entity_map, existing_entity_map
                )

                if not source_id or not target_id:
                    logger.warning(f"  ⚠️  跳过无法找到source/target的关系: {source} -> {target}")
                    continue

                self.relation_counter += 1
                edge_id = f"edge_{self.relation_counter}"

                edge = {
                    "id": edge_id,
                    "source": source_id,
                    "target": target_id,
                    "content": content,
                    "layer": 1,
                    "active": True,
                }
                if relation_type := predicate(relation.get("relation_type")):
                    edge["type"] = relation_type
                if reference := source_reference(fragment, relation.get("quotes")):
                    edge["properties"] = {"source_refs_json": database_json([reference])}
                edges_to_create.append(edge)
                stats["relations_created"] += 1

            elif action == "update_existing":
                # 更新已有关系
                existing_relation_id = relation.get("existing_relation_id")
                updated_content = relation.get("content", "")

                if existing_relation_id and updated_content:
                    if self.storage:
                        self.storage.update_edge(
                            existing_relation_id, content=updated_content, namespace=namespace
                        )

                    # 更新cache中的edge
                    if existing_relation_id in self.cache.cache["edges"]:
                        edge = self.cache.cache["edges"][existing_relation_id]
                        new_embedding, new_idx, _ = self.cache.get_or_generate_embedding(
                            updated_content
                        )
                        edge["content"] = updated_content
                        edge["content_hash"] = self.cache._compute_content_hash(updated_content)
                        edge["embedding_idx"] = new_idx

                    stats["relations_updated"] += 1
                    logger.debug(f"  ✏️  更新已有关系 {existing_relation_id}")
                else:
                    logger.warning(f"  ⚠️  跳过无效的update_existing关系: {relation}")

        # 返回统计信息和创建的节点/边列表
        stats["created_entities"] = nodes_to_create
        stats["created_nodes"] = nodes_to_create
        stats["created_edges"] = self._coalesce_sourced_edges(edges_to_create)
        stats["fragment_entity_edges"] = fragment_entity_edges

        return stats

    def _coalesce_sourced_edges(self, edges):
        def relation_key(edge):
            return edge["source"], edge["target"], key(edge.get("type"))

        existing = {
            relation_key(edge): edge
            for edge in self.cache.cache.get("edges", {}).values()
            if edge.get("layer") == 1 and (edge.get("properties") or {}).get("source_refs_json")
        }
        pending = {}
        for incoming in edges:
            refs = (incoming.get("properties") or {}).get("source_refs_json")
            edge = incoming
            if refs:
                identity = relation_key(incoming)
                if previous := existing.get(identity):
                    former = json.loads(previous["properties"]["source_refs_json"])
                    former.extend(ref for ref in json.loads(refs) if ref not in former)
                    edge = {
                        **previous,
                        "properties": {
                            **previous["properties"],
                            "source_refs_json": database_json(former),
                        },
                    }
                existing[identity] = edge
            pending[edge["id"]] = edge
        return list(pending.values())

    def _find_entity_id_by_name(
        self, entity_name: str, new_entity_map: Dict[str, str], existing_entity_map: Dict[str, str]
    ) -> Optional[str]:
        """
        根据实体名称查找entity_id

        Args:
            entity_name: 实体名称
            new_entity_map: 当前片段新实体的名称到ID映射
            existing_entity_map: 已有实体的名称到ID映射

        Returns:
            entity_id或None
        """
        entity_name_lower = key(entity_name)

        # 先检查已有实体
        if entity_name_lower in existing_entity_map:
            return existing_entity_map[entity_name_lower]

        if entity_name_lower in new_entity_map:
            return new_entity_map[entity_name_lower]

        # 最后检查cache中的所有实体
        matches = [
            node_id
            for node_id, node in self.cache.cache["nodes"].items()
            if node.get("layer") == 1 and entity_name_lower in entity_names(node)
        ]
        return matches[0] if len(matches) == 1 else None
