"""Chroma 向量库封装：同一份文件重复上传时先删旧向量再写入。"""
from __future__ import annotations

import logging
from collections import defaultdict
from threading import RLock
from typing import Any, Optional

from langchain_chroma import Chroma
from langchain_core.documents import Document

from .bm25 import BM25Index
from .config import CHROMA_DIR, Settings
from .embeddings import build_embeddings

logger = logging.getLogger("rag.store")


class KnowledgeBase:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.embeddings, self.provider = build_embeddings(settings)
        self.collection_name = f"kb_{self.provider}"
        self.store = Chroma(
            collection_name=self.collection_name,
            embedding_function=self.embeddings,
            persist_directory=str(CHROMA_DIR),
        )
        self._index_lock = RLock()
        self._bm25: BM25Index | None = None
        logger.info("向量库就绪：collection=%s, dir=%s", self.collection_name, CHROMA_DIR)

    def add(self, docs: list[Document], file_id: str) -> int:
        if not docs:
            return 0
        with self._index_lock:
            self.delete_file(file_id)
            self._bm25 = None
            self.store.add_documents(docs)
        return len(docs)

    def delete_file(self, file_id: str) -> int:
        with self._index_lock:
            existing = self.store.get(where={"file_id": file_id}, include=[])
            ids = existing.get("ids") or []
            if ids:
                self._bm25 = None
                self.store.delete(ids=ids)
        return len(ids)

    def search(
        self, query: str, k: Optional[int] = None, file_id: Optional[str] = None
    ) -> list[tuple[Document, float]]:
        k = k or self.settings.top_k
        if not self.count():
            return []
        where = {"file_id": file_id} if file_id else None
        results = self.store.similarity_search_with_score(query, k=k, filter=where)

        threshold = self.settings.score_threshold
        if threshold > 0:
            results = [item for item in results if 1 / (1 + float(item[1])) >= threshold]
        return results

    def hybrid_search(self, query: str, k: int, file_id: str | None = None) -> list[tuple[Document, float]]:
        with self._index_lock:
            if self._bm25 is None:
                data = self.store.get(include=["documents", "metadatas"])
                self._bm25 = BM25Index(
                    Document(id=doc_id, page_content=content, metadata=metadata or {})
                    for doc_id, content, metadata in zip(
                        data["ids"], data["documents"], data["metadatas"]
                    )
                )
            index = self._bm25
            vector_hits = self.search(query, k=k, file_id=file_id)

        keyword_hits = index.search(query, k=k, file_id=file_id)
        # RRF 合并两路排名，避免直接比较向量距离和 BM25 分数。
        documents: dict[str, Document] = {}
        scores: dict[str, float] = defaultdict(float)
        for hits in ([doc for doc, _ in vector_hits], keyword_hits):
            for rank, doc in enumerate(hits, 1):
                documents[doc.id] = doc
                scores[doc.id] += 1 / (60 + rank)

        ranked = sorted(scores, key=scores.__getitem__, reverse=True)
        return [(documents[doc_id], scores[doc_id]) for doc_id in ranked]

    def count(self) -> int:
        return int(self.store._collection.count())

    def list_files(self) -> list[dict[str, Any]]:
        data = self.store.get(include=["metadatas"])
        files: dict[str, dict[str, Any]] = {}
        for meta in data.get("metadatas") or []:
            if not meta:
                continue
            file_id = meta.get("file_id")
            if not file_id:
                continue
            item = files.setdefault(
                file_id,
                {"file_id": file_id, "filename": meta.get("filename", file_id), "chunks": 0},
            )
            item["chunks"] += 1
        return sorted(files.values(), key=lambda x: x["filename"])
