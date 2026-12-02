"""
Layer1 Neo4j 存储管理

管理实体和关系的 Neo4j 存储
"""

from typing import Dict, Any
from ..infrastructure.neo4j_storage_base import Neo4jStorageBase
import logging
from evinexus.memory_schema import database_json

logger = logging.getLogger(__name__)


class Layer1Neo4jStorage(Neo4jStorageBase):
    """Layer1 Neo4j 存储管理器"""

    def save_entity(self, entity: Dict[str, Any], input_filename: str) -> None:
        """
        保存实体到 Neo4j

        Args:
            entity: 实体数据
            input_filename: 输入文件名（namespace）
        """
        # 更新命名空间
        import os

        base_name = os.path.splitext(input_filename)[0]
        self.namespace = base_name

        entity_id = entity.get("id")
        if not entity_id:
            logger.warning("Entity missing id, skipping")
            return

        # 构建节点属性
        properties = {
            "name": entity.get("name", ""),
            "content": entity.get("content", ""),
            "layer": entity.get("layer", 1),
            "active": entity.get("active", True),
            "type": "entity",
        }
        if entity.get("entity_kind"):
            properties["entity_kind"] = entity["entity_kind"]
        if entity.get("aliases"):
            properties["aliases_json"] = database_json(entity["aliases"])

        # 移除 None 值
        properties = {k: v for k, v in properties.items() if v is not None}

        # 创建节点，标签为 Entity 和 Layer1
        self.create_node(node_id=entity_id, labels=["Entity", "Layer1"], properties=properties)

    def update_node(
        self, node_id: str, content: str = None, namespace: str = None, **kwargs
    ) -> None:
        """
        更新节点

        Args:
            node_id: 节点ID
            content: 新的content
            namespace: 命名空间
            **kwargs: 其他要更新的字段
        """
        # 如果提供了 namespace，更新存储的 namespace
        if namespace:
            self.namespace = namespace
        else:
            # 如果没有提供，使用当前的 namespace
            pass

        # 构建更新属性
        properties = {}
        if content is not None:
            properties["content"] = content
        properties.update(kwargs)

        if not properties:
            return

        # 更新节点
        set_clauses = ", ".join([f"n.{k} = ${k}" for k in properties.keys()])
        query = f"""
        MATCH (n {{id: $node_id, namespace: $namespace}})
        SET {set_clauses}
        RETURN n
        """

        params = {"node_id": node_id, "namespace": self.namespace, **properties}
        result = self.client.execute_write(query, params)

        if result:
            logger.info(f"✅ 节点 {node_id} 更新成功")
        else:
            logger.warning(f"⚠️  节点 {node_id} 更新失败或节点不存在")

    def update_edge(
        self, edge_id: str, content: str = None, namespace: str = None, **kwargs
    ) -> None:
        """
        更新边

        Args:
            edge_id: 边ID（格式：edge_source_target）
            content: 新的content
            namespace: 命名空间
            **kwargs: 其他要更新的字段
        """
        if namespace:
            self.namespace = namespace

        # 构建更新属性
        properties = {}
        if content is not None:
            properties["content"] = content
        properties.update(kwargs)

        if not properties:
            return

        # 更新关系（通过 source 和 target 查找）
        # edge_id 格式通常是 "edge_source_target"
        parts = edge_id.split("_", 2)
        if len(parts) >= 3:
            source_id = parts[1]
            target_id = parts[2]

            set_clauses = ", ".join([f"r.{k} = ${k}" for k in properties.keys()])
            query = f"""
            MATCH (a {{id: $source_id, namespace: $namespace}})-[r {{namespace: $namespace}}]->(b {{id: $target_id, namespace: $namespace}})
            SET {set_clauses}
            """

            params = {
                "source_id": source_id,
                "target_id": target_id,
                "namespace": self.namespace,
                **properties,
            }
            self.client.execute_write(query, params)

    def save_relationship(self, relationship: Dict[str, Any], namespace: str) -> None:
        """
        保存关系到 Neo4j

        Args:
            relationship: 关系数据
            namespace: 命名空间
        """
        self.namespace = namespace

        source_id = relationship.get("source")
        target_id = relationship.get("target")
        rel_type = relationship.get("type", "RELATED_TO")

        if not source_id or not target_id:
            logger.warning("Relationship missing source or target, skipping")
            return

        # 构建关系属性
        properties = {
            "content": relationship.get("content", ""),
            "layer": relationship.get("layer", 1),
            "active": relationship.get("active", True),
        }
        if relationship.get("source_refs_json"):
            properties["source_refs_json"] = relationship["source_refs_json"]
            safe_type = (
                "".join(c if c.isalnum() or c == "_" else "_" for c in rel_type.upper())
                or "RELATED_TO"
            )
            if safe_type != "RELATED_TO":
                self.client.execute_write(
                    "MATCH (a {namespace:$namespace,id:$source}), (b {namespace:$namespace,id:$target}) "
                    f"MERGE (a)-[r:`{safe_type}` {{namespace:$namespace}}]->(b) SET r += $properties",
                    {
                        "namespace": namespace,
                        "source": source_id,
                        "target": target_id,
                        "properties": properties,
                    },
                )
                return

        # 移除 None 值
        properties = {k: v for k, v in properties.items() if v is not None}

        # 创建关系
        self.create_relationship(
            source_id=source_id, target_id=target_id, rel_type=rel_type, properties=properties
        )
