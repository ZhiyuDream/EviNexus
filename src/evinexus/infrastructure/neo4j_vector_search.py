"""Store graph vectors and expand evidence along source and entity edges."""

import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class Neo4jVectorSearch:
    def __init__(self, neo4j_client, namespace):
        self.client = neo4j_client
        self.namespace = namespace

    def set_node_embedding(
        self, node_id: str, embedding: List[float], labels: Optional[List[str]] = None
    ) -> bool:
        """
        设置节点的 embedding 向量

        Args:
            node_id: 节点ID
            embedding: embedding 向量
            labels: 节点标签（可选，用于优化查询）

        Returns:
            bool: 是否设置成功
        """
        try:
            # 使用 db.create.setNodeVectorProperty 设置向量属性
            if labels:
                labels_str = ":".join(labels)
                query = f"""
                MATCH (n:{labels_str} {{id: $node_id, namespace: $namespace}})
                CALL db.create.setNodeVectorProperty(n, 'embedding', $embedding)
                RETURN n
                """
            else:
                query = """
                MATCH (n {id: $node_id, namespace: $namespace})
                CALL db.create.setNodeVectorProperty(n, 'embedding', $embedding)
                RETURN n
                """

            result = self.client.execute_write(
                query, {"node_id": node_id, "namespace": self.namespace, "embedding": embedding}
            )

            if len(result) > 0:
                logger.debug("✅ 使用向量属性设置 embedding 成功")
                return True
            else:
                logger.warning(f"⚠️  向量属性设置返回空结果，节点可能不存在: {node_id}")
                # 降级到普通属性存储
                return self._set_embedding_fallback(node_id, embedding, labels)
        except Exception as e:
            logger.warning(f"向量属性设置失败，降级到普通属性存储: {e}")
            # 如果 db.create.setNodeVectorProperty 不可用，使用普通属性存储
            return self._set_embedding_fallback(node_id, embedding, labels)

    def _set_embedding_fallback(
        self, node_id: str, embedding: List[float], labels: Optional[List[str]] = None
    ) -> bool:
        """
        降级方法：使用普通属性存储 embedding

        Args:
            node_id: 节点ID
            embedding: embedding 向量
            labels: 节点标签

        Returns:
            bool: 是否设置成功
        """
        try:
            if labels:
                labels_str = ":".join(labels)
                query = f"""
                MATCH (n:{labels_str} {{id: $node_id, namespace: $namespace}})
                SET n.embedding = $embedding
                RETURN n
                """
            else:
                query = """
                MATCH (n {id: $node_id, namespace: $namespace})
                SET n.embedding = $embedding
                RETURN n
                """

            result = self.client.execute_write(
                query, {"node_id": node_id, "namespace": self.namespace, "embedding": embedding}
            )

            if len(result) > 0:
                logger.info(f"✅ 使用普通属性设置 embedding 成功: {node_id}")
                return True
            else:
                logger.error(f"❌ 普通属性设置也失败，节点可能不存在: {node_id}")
                return False
        except Exception as e2:
            logger.error(f"❌ 普通属性设置也失败: {e2}", exc_info=True)
            return False

    def expand_from_nodes(
        self,
        node_ids: List[str],
        max_hops: int = 2,
        relationship_types: Optional[List[str]] = None,
        direction: str = "both",  # 'outgoing', 'incoming', 'both'
        limit: int = 50,
        disable_support_edges: bool = False,
        block_fragment_intermediate: Optional[bool] = None,
        exclude_node_ids: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """
        从初始节点通过边扩展获取更多节点

        Args:
            node_ids: 初始节点ID列表
            max_hops: 最大跳数
            relationship_types: 关系类型过滤（None 表示所有类型）
            direction: 扩展方向
            limit: 返回节点数量限制
            exclude_node_ids: 已见节点；在新邻居数量上限之前过滤，允许路径经过这些节点

        Returns:
            List[Dict]: 扩展后的节点列表（包含初始节点）
        """
        # 单跳关系模式（逐跳BFS用）
        rel_type_filter = f":{'|'.join(relationship_types)}" if relationship_types else ""
        if direction == "outgoing":
            hop_pattern = f"-[rel{rel_type_filter}]->"
        elif direction == "incoming":
            hop_pattern = f"<-[rel{rel_type_filter}]-"
        else:  # 'both'
            hop_pattern = f"-[rel{rel_type_filter}]-"

        qa_max_layer = 2
        block_fragment = block_fragment_intermediate
        node_clause = " AND coalesce(n.layer, -1) <= $qa_max_layer"
        params = {"namespace": self.namespace, "qa_max_layer": qa_max_layer}
        edge_clause = ""

        exclude_set = set(exclude_node_ids) if exclude_node_ids else set()

        # 逐跳BFS：替代 [*1..max_hops] 变长路径枚举。
        # 变长MATCH + min(length(path)) 必须枚举全部路径才能LIMIT，路径数随跳数
        # 指数爆炸（4跳、limit=namespace规模时实测单查询>600s）；逐跳扩展每层一次
        # 受限查询，BFS的hop数即最短路径长度，与原 min(length(path)) 语义等价。
        # exclude_node_ids 可在LIMIT前过滤终点、同时允许作为途经点（与原一致）。
        visited = set(node_ids)
        frontier = list(node_ids)
        result_ids = {}
        remaining = limit
        for hop in range(1, max_hops + 1):
            if remaining <= 0 or not frontier:
                break
            rows = self.client.execute_read(
                f"""
                MATCH (f) WHERE f.namespace = $namespace AND f.id IN $frontier
                MATCH (f){hop_pattern}(n)
                WHERE n.namespace = $namespace AND NOT n.id IN $visited{node_clause}{edge_clause}
                RETURN n.id AS id, coalesce(n.layer, -1) AS layer
                """,
                dict(params, frontier=frontier, visited=sorted(visited)),
            )
            # 同一节点可经多个frontier到达，先去重再消耗remaining配额
            seen_new = set()
            candidates = []
            for r in rows:
                nid, layer = r.get("id"), r.get("layer")
                if nid and nid not in visited and nid not in seen_new:
                    seen_new.add(nid)
                    candidates.append((nid, layer))
            if not candidates:
                break
            candidates.sort(key=lambda x: x[0])  # 对齐原 ORDER BY connected.id
            next_frontier = []
            for nid, layer in candidates:
                visited.add(nid)
                # 途经点约束：block_fragment 禁止 layer=0 节点作为更长路径的中间点
                if not (block_fragment and layer == 0):
                    next_frontier.append(nid)
                if nid not in exclude_set and remaining > 0:
                    result_ids[nid] = hop
                    remaining -= 1
            frontier = next_frontier

        # 批量取回终点属性，保持原返回结构
        result = []
        if result_ids:
            props_rows = self.client.execute_read(
                "MATCH (n) WHERE n.namespace = $namespace AND n.id IN $ids "
                "RETURN properties(n) as props",
                {"namespace": self.namespace, "ids": sorted(result_ids)},
            )
            props_by_id = {}
            for r in props_rows:
                p = r.get("props")
                if p and p.get("id"):
                    props_by_id[p["id"]] = p
            for nid, hops in sorted(result_ids.items(), key=lambda kv: (kv[1], kv[0])):
                if nid in props_by_id:
                    result.append({"props": props_by_id[nid], "hops": hops})

        nodes = {}
        initial_nodes_dict = {nid: True for nid in node_ids}

        # Apply the same mask when hydrating seeds; the stored source graph is untouched.
        seed_where = "WHERE coalesce(n.layer, -1) <= $qa_max_layer"
        for node_id in node_ids:
            node_query = f"""
            MATCH (n {{id: $node_id, namespace: $namespace}})
            {seed_where}
            RETURN properties(n) as props
            """
            seed_params = {"node_id": node_id, "namespace": self.namespace}
            if qa_max_layer > 0:
                seed_params["qa_max_layer"] = qa_max_layer
            node_result = self.client.execute_read(node_query, seed_params)
            if node_result:
                props = node_result[0].get("props", {})
                if props:
                    node = dict(props)  # props已经是字典
                    node["hops"] = 0
                    node["is_initial"] = True
                    nodes[node["id"]] = node

        # 添加扩展节点
        for record in result:
            props = record.get("props", {})
            hops = record.get("hops", 1)
            if props:
                node_dict = dict(props)  # props已经是字典
                node_dict["hops"] = hops
                node_dict["is_initial"] = False
                # 避免重复添加初始节点
                if node_dict.get("id") not in initial_nodes_dict:
                    node_id = node_dict.get("id")
                    if node_id and (node_id not in nodes or hops < nodes[node_id]["hops"]):
                        nodes[node_id] = node_dict

        return list(nodes.values())
