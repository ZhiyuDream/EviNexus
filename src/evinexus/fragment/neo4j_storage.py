"""
Fragment Neo4j 存储管理

保存 fragment 到 Neo4j
"""

from typing import Dict, Any
from pathlib import Path
from ..infrastructure.neo4j_storage_base import Neo4jStorageBase
import logging

logger = logging.getLogger(__name__)


class FragmentNeo4jStorage(Neo4jStorageBase):
    """Fragment Neo4j 存储管理器"""

    def save_fragment(self, fragment: Dict[str, Any], input_filename: str) -> None:
        """
        保存单个片段

        Args:
            fragment: 片段数据
            input_filename: 输入文件名
        """
        # 更新命名空间
        name_without_ext = Path(input_filename).stem
        self.namespace = name_without_ext

        fragment_id = fragment.get("id")
        if not fragment_id:
            logger.warning("Fragment missing id, skipping")
            return

        # 构建节点属性（保留所有 fragment 的原始属性）
        properties = fragment.copy()
        properties["type"] = "fragment"
        properties["layer"] = properties.get("layer", 0)
        properties["active"] = properties.get("active", True)

        # 移除 id（因为会单独传入）
        if "id" in properties:
            del properties["id"]

        # 移除 None 值
        properties = {k: v for k, v in properties.items() if v is not None}

        # 创建节点，标签为 Fragment 和 Layer0
        self.create_node(node_id=fragment_id, labels=["Fragment", "Layer0"], properties=properties)
