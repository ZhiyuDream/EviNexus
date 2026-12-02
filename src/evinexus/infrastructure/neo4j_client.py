"""
Neo4j 连接管理模块

提供 Neo4j 数据库连接和基本操作
"""

import os
from neo4j import GraphDatabase
from typing import Optional, Dict, Any, List
import logging


class Neo4jClient:
    """Neo4j 客户端"""

    def __init__(
        self,
        uri: Optional[str] = None,
        username: Optional[str] = None,
        password: Optional[str] = None,
        database: Optional[str] = None,
    ):
        """
        初始化 Neo4j 客户端

        Args:
            uri: Neo4j 连接 URI（如果为 None，从环境变量 NEO4J_URI 读取）
            username: 用户名（如果为 None，从环境变量 NEO4J_USERNAME 读取）
            password: 密码（如果为 None，从环境变量 NEO4J_PASSWORD 读取）
            database: 数据库名称（如果为 None，从环境变量 NEO4J_DATABASE 读取，默认 neo4j）
        """
        self.uri = uri or os.getenv("NEO4J_URI", "neo4j://localhost:7687")
        self.username = username or os.getenv("NEO4J_USERNAME", "neo4j")
        self.password = password or os.getenv("NEO4J_PASSWORD", "")
        self.database = database or os.getenv("NEO4J_DATABASE", "neo4j")
        self.driver: Optional[GraphDatabase.driver] = None
        self.logger = logging.getLogger(__name__)

    def connect(self) -> bool:
        """
        连接到 Neo4j 数据库

        Returns:
            bool: 连接是否成功
        """
        try:
            self.driver = GraphDatabase.driver(self.uri, auth=(self.username, self.password))
            # 验证连接
            with self.driver.session(database=self.database) as session:
                session.run("RETURN 1")

            self.logger.debug("Connected to Neo4j")
            return True
        except Exception as e:
            self.logger.error(f"❌ Failed to connect to Neo4j: {e}")
            return False

    def close(self):
        """关闭连接"""
        if self.driver:
            self.driver.close()
            self.logger.info("Neo4j connection closed")

    def execute_write(self, query: str, parameters: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """
        执行写操作（CREATE, UPDATE, DELETE）

        Args:
            query: Cypher 查询语句
            parameters: 查询参数

        Returns:
            List[Dict]: 查询结果
        """
        if not self.driver:
            raise RuntimeError("Neo4j driver not initialized. Call connect() first.")

        with self.driver.session(database=self.database) as session:
            result = session.execute_write(lambda tx: list(tx.run(query, parameters or {})))
        return [record.data() for record in result]

    def execute_read(self, query: str, parameters: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """
        执行读操作（MATCH, RETURN）

        Args:
            query: Cypher 查询语句
            parameters: 查询参数

        Returns:
            List[Dict]: 查询结果
        """
        if not self.driver:
            raise RuntimeError("Neo4j driver not initialized. Call connect() first.")

        with self.driver.session(database=self.database) as session:
            result = session.execute_read(lambda tx: list(tx.run(query, parameters or {})))
            return [record.data() for record in result]
