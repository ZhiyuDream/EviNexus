"""
统一缓存管理模块

功能：
1. Embedding去重 - 相同content只计算一次embedding
2. 高性能检索 - FAISS毫秒级查询
3. 持久化 - 跨程序运行保持数据
4. 命名空间隔离 - 不同测试互不干扰
"""

import logging

logger = logging.getLogger(__name__)

import os
import json
import hashlib
import threading
from concurrent.futures import Future
import numpy as np
import faiss
from typing import Dict, List, Any, Tuple
from .embedding import EmbeddingManager


class UnifiedCache:
    """统一的embedding缓存系统"""

    def __init__(self, cache_dir: str, namespace: str, embedding_manager: EmbeddingManager = None):
        """
        初始化缓存

        Args:
            cache_dir: 缓存根目录
            namespace: 命名空间（用于隔离不同测试）
            embedding_manager: Embedding管理器（可选）
        """
        self.cache_dir = os.path.join(cache_dir, namespace)
        self.namespace = namespace
        self.embedding_manager = embedding_manager
        # The two build recall threads share this cache. Protect deduplication
        # and native index mutation together; different namespaces stay parallel.
        self._index_lock = threading.RLock()
        self._embedding_inflight = {}
        self._query_embedding_cache = {}

        # 文件路径
        self.cache_file = os.path.join(self.cache_dir, "cache.json")
        self.embeddings_file = os.path.join(self.cache_dir, "embeddings.npy")
        self.faiss_file = os.path.join(self.cache_dir, "faiss_index.bin")
        self.hash_map_file = os.path.join(self.cache_dir, "content_hash_map.json")

        # 确保目录存在
        os.makedirs(self.cache_dir, exist_ok=True)

        # 内存数据结构
        self.cache = {
            "metadata": {
                "version": "1.0",
                "embedding_model": "text-embedding-3-small",
                "embedding_dim": 1536,
                "namespace": namespace,
            },
            "nodes": {},
            "edges": {},
        }

        # Embedding管理（去重）
        self.content_hash_to_idx = {}  # content_hash → embedding_idx
        self.idx_to_node_id = {}  # embedding_idx → [node_id, ...]
        self.idx_to_edge_id = {}  # embedding_idx → [edge_id, ...]
        self.embeddings = []  # List[np.ndarray]
        self.faiss_index = None  # FAISS索引

        # 加载现有缓存
        self._load_cache()

    def _compute_content_hash(self, content: str) -> str:
        """计算content的hash值"""
        return hashlib.md5(content.encode("utf-8")).hexdigest()

    def _load_cache(self):
        """从磁盘加载缓存到内存"""
        logger.debug(f"📂 正在加载cache: {self.namespace}...")

        # 1. 加载cache.json
        if os.path.exists(self.cache_file):
            with open(self.cache_file, "r", encoding="utf-8") as f:
                self.cache = json.load(f)
            logger.debug(
                f"✅ 加载了 {len(self.cache['nodes'])} 个节点, {len(self.cache['edges'])} 个边"
            )
        else:
            logger.debug("ℹ️  Cache不存在，创建新cache")

        # 2. 加载embeddings.npy
        if os.path.exists(self.embeddings_file):
            embeddings_array = np.load(self.embeddings_file)
            self.embeddings = list(embeddings_array)
            logger.debug(f"✅ 加载了 {len(self.embeddings)} 个embedding向量")

        # 3. 加载FAISS索引
        if os.path.exists(self.faiss_file):
            self.faiss_index = faiss.read_index(self.faiss_file)
            logger.debug(f"✅ 加载了FAISS索引，包含 {self.faiss_index.ntotal} 个向量")

        # 4. 加载content_hash映射
        if os.path.exists(self.hash_map_file):
            with open(self.hash_map_file, "r", encoding="utf-8") as f:
                self.content_hash_to_idx = json.load(f)
            logger.debug(f"✅ 加载了 {len(self.content_hash_to_idx)} 个hash映射")

        # 6. 重建反向索引
        for node_id, node in self.cache["nodes"].items():
            embedding_idx = node.get("embedding_idx")
            if embedding_idx is not None and embedding_idx != -1:
                if embedding_idx not in self.idx_to_node_id:
                    self.idx_to_node_id[embedding_idx] = []
                self.idx_to_node_id[embedding_idx].append(node_id)

        for edge_id, edge in self.cache["edges"].items():
            embedding_idx = edge.get("embedding_idx")
            if embedding_idx is not None and embedding_idx != -1:
                if embedding_idx not in self.idx_to_edge_id:
                    self.idx_to_edge_id[embedding_idx] = []
                self.idx_to_edge_id[embedding_idx].append(edge_id)

        logger.debug("🚀 Cache加载完成！")

    def _get_embedding_dim(self) -> int:
        """从EmbeddingManager推导向量维度（本地模型实测，API模型按配置）。"""
        if getattr(self, "_embedding_dim_cached", None):
            return self._embedding_dim_cached
        dim = 1536
        manager = getattr(self, "embedding_manager", None)
        if manager is not None:
            try:
                dim = manager.embedding_dim()
            except Exception:
                dim = 1536
        self._embedding_dim_cached = dim
        return dim

    def get_query_embedding(self, content: str) -> np.ndarray:
        """Memoize search vectors without adding them to the memory FAISS index."""
        if not content or not content.strip():
            return np.zeros(self._get_embedding_dim(), dtype="float32")
        key = self._compute_content_hash(content)
        with self._index_lock:
            if key in self.content_hash_to_idx:
                return self.embeddings[self.content_hash_to_idx[key]]
            future = self._query_embedding_cache.get(key)
            owner = future is None
            if owner:
                future = Future()
                self._query_embedding_cache[key] = future
        if not owner:
            return future.result()
        try:
            if self.embedding_manager is None:
                raise ValueError("EmbeddingManager未初始化，无法生成query embedding")
            vector = np.asarray(self.embedding_manager.get_embedding(content), dtype="float32")
            if vector.shape != (self._get_embedding_dim(),):
                raise ValueError(
                    f"Query embedding shape {vector.shape}, expected ({self._get_embedding_dim()},)"
                )
            future.set_result(vector)
            return vector
        except BaseException as error:
            with self._index_lock:
                self._query_embedding_cache.pop(key, None)
                future.set_exception(error)
            raise

    def get_or_generate_embedding(self, content: str) -> Tuple[np.ndarray, int, bool]:
        """Coalesce identical inputs; allow distinct remote requests in parallel."""
        if not content or not content.strip():
            # 空内容返回零向量
            zero_embedding = np.zeros(self._get_embedding_dim(), dtype="float32")
            return zero_embedding, -1, False

        # 计算content hash
        content_hash = self._compute_content_hash(content)

        with self._index_lock:
            if content_hash in self.content_hash_to_idx:
                idx = self.content_hash_to_idx[content_hash]
                return self.embeddings[idx], idx, False
            future = self._embedding_inflight.get(content_hash)
            owner = future is None
            if owner:
                future = Future()
                self._embedding_inflight[content_hash] = future
        if not owner:
            embedding_array, idx = future.result()
            return embedding_array, idx, False
        try:
            if self.embedding_manager is None:
                raise ValueError("EmbeddingManager未初始化，无法生成embedding")
            embedding = self.embedding_manager.get_embedding(content)
            embedding_array = np.asarray(embedding, dtype="float32")
            expected_dim = self._get_embedding_dim()
            if embedding_array.shape != (expected_dim,):
                raise ValueError(
                    f"Embedding数组形状错误: {embedding_array.shape}, 期望({expected_dim},)"
                )
            # Only native index mutation and metadata publication need the lock.
            with self._index_lock:
                idx = len(self.embeddings)
                if self.faiss_index is None:
                    self.faiss_index = faiss.IndexFlatIP(self._get_embedding_dim())
                self.faiss_index.add(embedding_array.reshape(1, -1))
                self.embeddings.append(embedding_array)
                self.content_hash_to_idx[content_hash] = idx
                future.set_result((embedding_array, idx))
                self._embedding_inflight.pop(content_hash, None)
            return embedding_array, idx, True
        except BaseException as error:
            with self._index_lock:
                future.set_exception(error)
                self._embedding_inflight.pop(content_hash, None)
            raise

    def batch_add_nodes(self, nodes: List[Dict[str, Any]]) -> None:
        """
        批量添加节点（优化：一次性生成所有embedding）

        Args:
            nodes: 节点列表，每个节点必须包含id和content
        """
        if not nodes:
            return

        # 1. 收集需要生成embedding的content
        contents_to_generate = []
        content_to_nodes = {}  # content -> [nodes]

        for node in nodes:
            node_id = node.get("id")
            if not node_id:
                raise ValueError("节点必须包含id字段")

            content = node.get("content", "")
            content_hash = self._compute_content_hash(content)

            # 检查是否已存在embedding
            if content_hash not in self.content_hash_to_idx:
                if content not in content_to_nodes:
                    contents_to_generate.append(content)
                    content_to_nodes[content] = []
                content_to_nodes[content].append((node, content_hash))

        # 2. 批量生成embedding（一次API调用）
        if contents_to_generate:
            # 过滤和记录空内容
            valid_contents = []
            content_index_map = {}  # 原始索引 → 有效内容索引

            for i, content in enumerate(contents_to_generate):
                if content and content.strip():
                    content_index_map[i] = len(valid_contents)
                    valid_contents.append(content)
                else:
                    logger.warning("⚠️  跳过空内容")

            if not valid_contents:
                logger.warning("⚠️  所有内容为空，跳过embedding生成")
                # 仍需添加节点，但没有embedding
                for node in nodes:
                    node_id = node.get("id")
                    self.cache["nodes"][node_id] = {**node, "embedding_idx": -1, "content_hash": ""}
                return

            logger.debug(f"🚀 批量生成 {len(valid_contents)} 个embedding...")
            embeddings = self.embedding_manager.batch_get_embeddings(valid_contents)

            # 更新embedding索引（只处理有效内容）
            for i, content in enumerate(contents_to_generate):
                if i in content_index_map:
                    # 有效内容，获取对应的embedding
                    valid_idx = content_index_map[i]
                    embedding = embeddings[valid_idx] if valid_idx < len(embeddings) else None
                else:
                    # 空内容，没有embedding
                    embedding = None

                if embedding:  # 确保embedding生成成功
                    embedding_array = np.array(embedding, dtype="float32")
                    idx = len(self.embeddings)
                    self.embeddings.append(embedding_array)

                    content_hash = self._compute_content_hash(content)
                    self.content_hash_to_idx[content_hash] = idx

                    # 添加到FAISS索引
                    if self.faiss_index is None:
                        self.faiss_index = faiss.IndexFlatIP(self._get_embedding_dim())
                    self.faiss_index.add(embedding_array.reshape(1, -1))

                    logger.debug(f"  ✅ 新embedding [{idx}]: {content[:50]}...")

        # 3. 添加所有节点
        for node in nodes:
            node_id = node.get("id")
            content = node.get("content", "")
            content_hash = self._compute_content_hash(content)

            # 获取embedding索引
            embedding_idx = self.content_hash_to_idx.get(content_hash, -1)

            if embedding_idx == -1:
                logger.debug(f"  ℹ️  复用embedding: {content[:50]}...")
                # 查找已存在的embedding
                for existing_hash, idx in self.content_hash_to_idx.items():
                    if existing_hash == content_hash:
                        embedding_idx = idx
                        break

            # 保存节点数据
            self.cache["nodes"][node_id] = {
                **node,
                "embedding_idx": embedding_idx,
                "content_hash": content_hash,
            }

            # 维护反向索引
            if embedding_idx != -1:
                if embedding_idx not in self.idx_to_node_id:
                    self.idx_to_node_id[embedding_idx] = []
                if node_id not in self.idx_to_node_id[embedding_idx]:
                    self.idx_to_node_id[embedding_idx].append(node_id)

    def batch_add_edges(self, edges: List[Dict[str, Any]]) -> None:
        """
        批量添加边（优化：一次性生成所有embedding）

        Args:
            edges: 边列表，每个边必须包含id和content
        """
        if not edges:
            return

        # 1. 收集需要生成embedding的content
        contents_to_generate = []
        content_to_edges = {}

        for edge in edges:
            edge_id = edge.get("id")
            if not edge_id:
                raise ValueError("边必须包含id字段")

            content = edge.get("content", "")
            content_hash = self._compute_content_hash(content)

            # 检查是否已存在embedding
            if content_hash not in self.content_hash_to_idx:
                if content not in content_to_edges:
                    contents_to_generate.append(content)
                    content_to_edges[content] = []
                content_to_edges[content].append((edge, content_hash))

        # 2. 批量生成embedding
        if contents_to_generate:
            # 过滤空内容
            valid_contents = []
            content_index_map = {}

            for i, content in enumerate(contents_to_generate):
                if content and content.strip():
                    content_index_map[i] = len(valid_contents)
                    valid_contents.append(content)
                else:
                    logger.warning("⚠️  跳过空边内容")

            if not valid_contents:
                logger.warning("⚠️  所有边内容为空，跳过embedding生成")
            else:
                logger.debug(f"🚀 批量生成 {len(valid_contents)} 个边embedding...")
                embeddings = self.embedding_manager.batch_get_embeddings(valid_contents)

                # 更新embedding索引
                for i, content in enumerate(contents_to_generate):
                    if i not in content_index_map:
                        continue  # 跳过空内容

                    valid_idx = content_index_map[i]
                    embedding = embeddings[valid_idx] if valid_idx < len(embeddings) else None

                    if not embedding:
                        continue
                    embedding_array = np.array(embedding, dtype="float32")
                    idx = len(self.embeddings)
                    self.embeddings.append(embedding_array)

                    content_hash = self._compute_content_hash(content)
                    self.content_hash_to_idx[content_hash] = idx

                    # 添加到FAISS索引
                    if self.faiss_index is None:
                        self.faiss_index = faiss.IndexFlatIP(self._get_embedding_dim())
                    self.faiss_index.add(embedding_array.reshape(1, -1))

                    logger.debug(f"  ✅ 新边embedding [{idx}]: {content[:50]}...")

        # 3. 添加所有边
        for edge in edges:
            edge_id = edge.get("id")
            content = edge.get("content", "")
            content_hash = self._compute_content_hash(content)

            # 获取embedding索引
            embedding_idx = self.content_hash_to_idx.get(content_hash, -1)

            # 保存边数据
            self.cache["edges"][edge_id] = {
                **edge,
                "embedding_idx": embedding_idx,
                "content_hash": content_hash,
            }

            # 维护反向索引
            if embedding_idx != -1:
                if embedding_idx not in self.idx_to_edge_id:
                    self.idx_to_edge_id[embedding_idx] = []
                if edge_id not in self.idx_to_edge_id[embedding_idx]:
                    self.idx_to_edge_id[embedding_idx].append(edge_id)

    def filter_and_search(
        self, query_embedding: np.ndarray, filters: Dict[str, Any] = None, top_k: int = 10
    ) -> List[Dict[str, Any]]:
        """Widen filtered searches until top-k or index exhaustion."""
        if top_k <= 0:
            return []
        query = np.asarray(query_embedding, dtype="float32").reshape(1, -1)
        with self._index_lock:
            index = self.faiss_index
            if index is None or index.ntotal == 0:
                return []
            # Preserve the unfiltered probe contract used by the global recall adapter.
            oversample = 50 if filters and "layer" in filters else 5
            candidate_count = min(top_k * oversample, index.ntotal)
            while True:
                similarities, indices = index.search(query, k=candidate_count)
                results = []
                seen = set()
                for idx, similarity in zip(indices[0], similarities[0]):
                    if idx == -1:
                        continue
                    for node_id in self.idx_to_node_id.get(int(idx), ()):
                        node = self.cache["nodes"].get(node_id)
                        if not node or node_id in seen or node.get("embedding_idx", idx) != idx:
                            continue
                        if not all(
                            any(
                                participant in node.get("participants", []) for participant in value
                            )
                            if key == "participants"
                            else node.get(key) == value
                            for key, value in (filters or {}).items()
                        ):
                            continue
                        results.append({"node": node, "similarity": float(similarity)})
                        seen.add(node_id)
                        if len(results) == top_k:
                            return results
                if not filters or candidate_count == index.ntotal:
                    return results
                candidate_count = min(candidate_count * 2, index.ntotal)

    def update_node(self, node_id: str, new_content: str = None, **kwargs) -> None:
        """
        更新节点

        Args:
            node_id: 节点ID
            new_content: 新的content（如果提供，会重新生成embedding）
            **kwargs: 其他要更新的字段
        """
        if node_id not in self.cache["nodes"]:
            raise ValueError(f"节点不存在: {node_id}")

        node = self.cache["nodes"][node_id]

        # 如果更新content，需要重新生成embedding
        if new_content is not None and new_content != node.get("content"):
            embedding, embedding_idx, is_new = self.get_or_generate_embedding(new_content)
            content_hash = self._compute_content_hash(new_content)

            node["content"] = new_content
            node["embedding_idx"] = embedding_idx
            node["content_hash"] = content_hash

            # 更新反向索引
            if embedding_idx not in self.idx_to_node_id:
                self.idx_to_node_id[embedding_idx] = []
            if node_id not in self.idx_to_node_id[embedding_idx]:
                self.idx_to_node_id[embedding_idx].append(node_id)

        # 更新其他字段
        for key, value in kwargs.items():
            node[key] = value

    def save(self) -> None:
        """保存缓存到磁盘"""
        logger.debug(f"💾 保存cache到磁盘: {self.namespace}...")

        # 更新metadata
        self.cache["metadata"]["total_nodes"] = len(self.cache["nodes"])
        self.cache["metadata"]["total_edges"] = len(self.cache["edges"])
        self.cache["metadata"]["total_embeddings"] = len(self.embeddings)

        # 1. 保存cache.json
        with open(self.cache_file, "w", encoding="utf-8") as f:
            json.dump(self.cache, f, ensure_ascii=False, indent=2)
        logger.debug(
            f"✅ 保存cache.json: {len(self.cache['nodes'])} 个节点, {len(self.cache['edges'])} 个边"
        )

        # 2. 保存embeddings.npy
        if self.embeddings:
            embeddings_array = np.array(self.embeddings, dtype="float32")
            np.save(self.embeddings_file, embeddings_array)
            logger.debug(f"✅ 保存embeddings.npy: {len(self.embeddings)} 个向量")

        # 3. 保存FAISS索引
        if self.faiss_index and self.faiss_index.ntotal > 0:
            faiss.write_index(self.faiss_index, self.faiss_file)
            logger.debug(f"✅ 保存FAISS索引: {self.faiss_index.ntotal} 个向量")

        # 4. 保存content_hash映射
        with open(self.hash_map_file, "w", encoding="utf-8") as f:
            json.dump(self.content_hash_to_idx, f, indent=2)
        logger.debug(f"✅ 保存content_hash映射: {len(self.content_hash_to_idx)} 个hash")

        logger.debug("💾 Cache保存完成！")
