"""
Neo4j 存储基类

提供通用的 Neo4j 存储操作方法
"""

from typing import Dict, Any, List, Optional
from .neo4j_client import Neo4jClient
import logging

logger = logging.getLogger(__name__)


class Neo4jStorageBase:
    """Neo4j 存储基类"""

    def __init__(self, neo4j_client: Neo4jClient, namespace: str = "default"):
        """
        初始化存储基类

        Args:
            neo4j_client: Neo4j 客户端
            namespace: 命名空间（用于数据隔离）
        """
        self.client = neo4j_client
        self.namespace = namespace

    def create_node(self, node_id: str, labels: List[str], properties: Dict[str, Any]) -> None:
        """
        创建节点

        Args:
            node_id: 节点ID（作为唯一标识）
            labels: 节点标签列表
            properties: 节点属性
        """
        # 使用 MERGE 确保节点唯一性（基于 id 属性）
        labels_str = ":".join(labels)
        props = properties.copy()

        # 构建 SET 子句（只包含 properties 中的字段）
        set_clauses = ", ".join([f"n.{k} = ${k}" for k in properties.keys()]) if properties else ""

        if set_clauses:
            query = f"""
            MERGE (n:{labels_str} {{id: $node_id, namespace: $namespace}})
            SET {set_clauses}
            """
        else:
            query = f"""
            MERGE (n:{labels_str} {{id: $node_id, namespace: $namespace}})
            """

        # 构建参数字典：包含 node_id, namespace 和所有 properties
        params = {"node_id": node_id, "namespace": self.namespace, **props}

        self.client.execute_write(query, params)

    def create_relationship(
        self,
        source_id: str,
        target_id: str,
        rel_type: str,
        properties: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        创建关系

        Args:
        source_id: 源节点ID
        target_id: 目标节点ID
        rel_type: 关系类型
        properties: 关系属性（可选）
        """
        props = properties or {}
        props["namespace"] = self.namespace

        # Cypher关系类型不允许空格等特殊字符，标准化为大写下划线格式
        safe_type = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in rel_type.upper())
        if not safe_type:
            safe_type = "RELATED_TO"

        # 构建关系属性字符串
        if props:
            rel_props_str = " {" + ", ".join([f"{k}: ${k}" for k in props.keys()]) + "}"
        else:
            rel_props_str = ""

        query = f"""
        MATCH (a {{id: $source_id, namespace: $namespace}})
        MATCH (b {{id: $target_id, namespace: $namespace}})
        MERGE (a)-[r:{safe_type}{rel_props_str}]->(b)
        """

        params = {
            "source_id": source_id,
            "target_id": target_id,
            "namespace": self.namespace,
            **props,
        }

        self.client.execute_write(query, params)
