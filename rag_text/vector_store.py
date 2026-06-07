"""
Milvus 存储模块 (文档 RAG 路)
================================

职责：
  - 定义临时文档库的 collection schema（单一固定 collection + 标量字段隔离）
  - 稠密向量(BGE-M3 1024维) + 稀疏向量(BM25) 双索引，支撑 hybrid 检索
  - 插入 chunk、按 session_id 过滤检索、按 session_id / document_id 清理

关键设计（对应需求确认单 4.3 / 六）：
  - 不再"每会话一 collection"，而是单一固定 collection，靠 session_id 标量字段隔离
  - BM25 用 Milvus 2.5 原生 Function：自动把 text 字段转成 sparse 向量，无需自己算
  - created_at 字段供 TTL 兜底清理

注意：BM25 Function 是 Milvus 2.5+ 特性。本文件按 2.5.15 编写。
"""

from __future__ import annotations

import time
import logging
from typing import List, Dict, Any, Optional

from pymilvus import (
    connections,
    utility,
    Collection,
    CollectionSchema,
    FieldSchema,
    DataType,
    Function,
    FunctionType,
)

logger = logging.getLogger(__name__)

# ----------------------------- 配置 -----------------------------
# 部署时按实际填写（建议集中到统一 config，这里先内置默认便于独立测试）
MILVUS_HOST = "localhost"
MILVUS_PORT = "19530"
MILVUS_USER = "root"
MILVUS_PASSWORD = "Milvus"
CONNECTION_ALIAS = "doc_qa"

COLLECTION_NAME = "temp_doc_chunks"   # 临时文档块的单一固定 collection
EMBEDDING_DIM = 1024                  # BGE-M3 维度

# HNSW 索引参数（数据量在舒适区，HNSW 快且准）
HNSW_INDEX = {
    "index_type": "HNSW",
    "metric_type": "COSINE",          # COSINE：越大越相似（注意与汪工旧代码相反的过滤逻辑）
    "params": {"M": 16, "efConstruction": 200},
}
HNSW_SEARCH = {"metric_type": "COSINE", "params": {"ef": 64}}

# BM25 稀疏索引参数
SPARSE_INDEX = {
    "index_type": "SPARSE_INVERTED_INDEX",
    "metric_type": "BM25",
}


class DocVectorStore:
    def __init__(self, host=MILVUS_HOST, port=MILVUS_PORT,
                 user=MILVUS_USER, password=MILVUS_PASSWORD):
        self._cfg = dict(host=host, port=str(port), user=user, password=password)
        self._connected = False
        self._collection: Optional[Collection] = None

    # ---------- 连接 ----------
    def connect(self) -> None:
        if self._connected:
            return
        connections.connect(alias=CONNECTION_ALIAS, **self._cfg)
        self._connected = True
        logger.info("Milvus connected: %s:%s", self._cfg["host"], self._cfg["port"])

    def close(self) -> None:
        if self._connected:
            try:
                connections.disconnect(CONNECTION_ALIAS)
            except Exception:
                pass
            self._connected = False

    # ---------- 建表 ----------
    def init_collection(self, drop_old: bool = False) -> None:
        """
        创建（或加载）临时文档块 collection。
        drop_old=True 会删除重建（仅用于开发调试，生产慎用）。
        """
        self.connect()

        if utility.has_collection(COLLECTION_NAME, using=CONNECTION_ALIAS):
            if drop_old:
                utility.drop_collection(COLLECTION_NAME, using=CONNECTION_ALIAS)
                logger.warning("已删除旧 collection: %s", COLLECTION_NAME)
            else:
                self._collection = Collection(COLLECTION_NAME, using=CONNECTION_ALIAS)
                self._collection.load()
                logger.info("加载已有 collection: %s", COLLECTION_NAME)
                return

        # --- 字段定义（盖戳）---
        fields = [
            FieldSchema(name="pk", dtype=DataType.INT64, is_primary=True, auto_id=True),
            # 正文：enable_analyzer=True 才能让 BM25 Function 分析它
            FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=65535,
                        enable_analyzer=True),
            # 稠密向量（BGE-M3）
            FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=EMBEDDING_DIM),
            # 稀疏向量（BM25 自动生成，无需手动填）
            FieldSchema(name="sparse_vector", dtype=DataType.SPARSE_FLOAT_VECTOR),
            # --- 隔离 / 管理 / 溯源 标量字段 ---
            FieldSchema(name="session_id", dtype=DataType.VARCHAR, max_length=128),   # 隔离关键
            FieldSchema(name="tenant_id", dtype=DataType.VARCHAR, max_length=128),    # 预留
            FieldSchema(name="document_id", dtype=DataType.VARCHAR, max_length=128),  # 单篇管理
            FieldSchema(name="parent_id", dtype=DataType.VARCHAR, max_length=64),     # small2big
            FieldSchema(name="heading_path", dtype=DataType.VARCHAR, max_length=2048),# 溯源
            FieldSchema(name="chunk_index", dtype=DataType.INT64),                    # 溯源
            FieldSchema(name="level", dtype=DataType.VARCHAR, max_length=16),         # parent/child
            FieldSchema(name="is_table", dtype=DataType.BOOL),
            FieldSchema(name="is_code", dtype=DataType.BOOL),
            FieldSchema(name="created_at", dtype=DataType.INT64),                     # 秒级时间戳，TTL兜底用
        ]

        schema = CollectionSchema(fields, description="临时文档块（会话级隔离 + hybrid 检索）")

        # --- BM25 Function：把 text 自动转成 sparse_vector ---
        bm25 = Function(
            name="bm25_text_to_sparse",
            function_type=FunctionType.BM25,
            input_field_names=["text"],
            output_field_names=["sparse_vector"],
        )
        schema.add_function(bm25)

        self._collection = Collection(
            COLLECTION_NAME, schema=schema, using=CONNECTION_ALIAS
        )

        # --- 建索引 ---
        self._collection.create_index("vector", HNSW_INDEX)
        self._collection.create_index("sparse_vector", SPARSE_INDEX)
        # 给隔离关键字段建标量索引，加速过滤
        self._collection.create_index("session_id", index_name="idx_session")

        self._collection.load()
        logger.info("已创建并加载 collection: %s", COLLECTION_NAME)

    def _ensure(self) -> Collection:
        if self._collection is None:
            self.init_collection(drop_old=False)
        return self._collection

    # ---------- 插入 ----------
    def insert_chunks(self, chunks: List[Any], vectors: List[List[float]],
                      session_id: str, document_id: str, tenant_id: str = "") -> int:
        """
        把切好的 chunk（来自 chunker.Chunk）+ 它们的稠密向量，写入 collection。
        注意：只给 child 级（建向量做检索的单位）插入；parent 级单独存取见说明。

        参数:
          chunks   : Chunk 列表（建议只传 level=='child' 的）
          vectors  : 与 chunks 等长的稠密向量（child 文本的 BGE-M3 向量）
          session_id / document_id / tenant_id : 盖戳
        返回: 实际插入条数
        """
        col = self._ensure()
        if not chunks:
            return 0
        assert len(chunks) == len(vectors), "chunks 与 vectors 数量不一致"

        now = int(time.time())
        # 注意字段顺序要与 schema 对齐（除 pk 自增、sparse_vector 由 Function 生成外）
        data = [
            [c.text for c in chunks],                       # text
            vectors,                                        # vector
            [session_id] * len(chunks),                     # session_id
            [tenant_id] * len(chunks),                      # tenant_id
            [document_id] * len(chunks),                    # document_id
            [(c.parent_id or "") for c in chunks],          # parent_id
            [c.heading_path for c in chunks],               # heading_path
            [c.chunk_index for c in chunks],                # chunk_index
            [c.level for c in chunks],                      # level
            [c.is_table for c in chunks],                   # is_table
            [c.is_code for c in chunks],                    # is_code
            [now] * len(chunks),                            # created_at
        ]
        # 字段名列表（与 data 对应；sparse_vector / pk 不在此列）
        field_names = ["text", "vector", "session_id", "tenant_id", "document_id",
                       "parent_id", "heading_path", "chunk_index", "level",
                       "is_table", "is_code", "created_at"]
        col.insert([dict(zip(field_names, row)) for row in zip(*data)])
        col.flush()
        logger.info("插入 %d 个 child chunk (session=%s, doc=%s)",
                    len(chunks), session_id, document_id)
        return len(chunks)

    # ---------- 清理 ----------
    def delete_by_session(self, session_id: str) -> None:
        """清除某个对话框的全部块（主动删除：/cleanup 调用）。"""
        col = self._ensure()
        col.delete(f'session_id == "{session_id}"')
        col.flush()
        logger.info("已删除 session=%s 的全部块", session_id)

    def delete_by_document(self, session_id: str, document_id: str) -> None:
        """删除某会话中某一篇文档的块（用户重传/删某篇）。"""
        col = self._ensure()
        col.delete(f'session_id == "{session_id}" and document_id == "{document_id}"')
        col.flush()
        logger.info("已删除 session=%s document=%s 的块", session_id, document_id)

    def cleanup_expired(self, ttl_seconds: int = 7 * 24 * 3600) -> None:
        """TTL 兜底清理：删除超过 ttl 的块（防前端漏调 /cleanup）。"""
        col = self._ensure()
        cutoff = int(time.time()) - ttl_seconds
        col.delete(f"created_at < {cutoff}")
        col.flush()
        logger.info("TTL 清理：删除 created_at < %d 的块", cutoff)


if __name__ == "__main__":
    # 仅在能连到 Milvus 的环境运行；沙箱无 Milvus 会连接失败，属正常。
    logging.basicConfig(level=logging.INFO)
    store = DocVectorStore()
    try:
        store.init_collection(drop_old=True)
        print("collection 初始化成功")
    except Exception as e:
        print(f"（沙箱无 Milvus，连接失败属正常）: {e}")
    finally:
        store.close()
