"""Chroma 向量库封装：同一份文件重复上传时先删旧向量再写入。"""
from __future__ import annotations

import logging
from collections import defaultdict
from threading import RLock
from typing import Any, Optional

from langchain_chroma import Chroma
from langchain_core.documents import Document

from .bm25 import BM25Index, technical_identifiers
from .cleaning import hamming, jaccard, simhash, token_set
from .config import CHROMA_DIR, Settings
from .embeddings import build_embeddings
from .ingest import MARKDOWN_HEADING, has_chunk_content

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
        self._markdown_chunks: dict[tuple[str, int], Document] = {}
        self._noncontent_chunks = 0
        self._fingerprints: list[tuple[int, set[str]]] | None = None
        logger.info("向量库就绪：collection=%s, dir=%s", self.collection_name, CHROMA_DIR)

    def add(self, docs: list[Document], file_id: str) -> int:
        """兼容旧调用，只返回实际写入数量。"""
        return int(self.add_with_report(docs, file_id).get("added", 0))

    def add_with_report(
        self, docs: list[Document], file_id: str, source_hash: str = ""
    ) -> dict[str, Any]:
        """增量入库：同指纹跳过；新块与已有块做 SimHash + Jaccard 双重近重复判定。"""
        report: dict[str, Any] = {
            "added": 0,
            "removed": 0,
            "near_duplicates": 0,
            "unchanged": False,
        }
        if not docs:
            return report
        with self._index_lock:
            existing = self.store.get(where={"file_id": file_id}, include=["metadatas"])
            metadatas = existing.get("metadatas") or []
            if (
                self.settings.clean_incremental
                and source_hash
                and metadatas
                and all(meta.get("source_hash") == source_hash for meta in metadatas if meta)
            ):
                report["unchanged"] = True
                return report

            report["removed"] = self.delete_file(file_id)
            self._load_retrieval_index()
            fingerprints = list(self._fingerprints or [])
            accepted: list[Document] = []
            for doc in docs:
                body = doc.page_content
                signature = simhash(body)
                tokens = token_set(body)
                duplicate = False
                if self.settings.clean_dedup_near:
                    for old_signature, old_tokens in fingerprints:
                        if hamming(signature, old_signature) <= self.settings.clean_simhash_distance:
                            if jaccard(tokens, old_tokens) >= self.settings.clean_jaccard_threshold:
                                duplicate = True
                                break
                if duplicate:
                    report["near_duplicates"] += 1
                    continue
                accepted.append(doc)
                fingerprints.append((signature, tokens))
            if accepted:
                self.store.add_documents(accepted)
                self._fingerprints = fingerprints
                self._bm25 = None
            report["added"] = len(accepted)
        logger.info(
            "入库 %s：新增 %d，移除 %d，近重复跳过 %d，未变更=%s",
            file_id, report["added"], report["removed"], report["near_duplicates"], report["unchanged"],
        )
        return report

    def delete_file(self, file_id: str) -> int:
        with self._index_lock:
            existing = self.store.get(where={"file_id": file_id}, include=[])
            ids = existing.get("ids") or []
            if ids:
                self._bm25 = None
                self._fingerprints = None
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
        results = [item for item in results if has_chunk_content(item[0].page_content)]

        threshold = self.settings.score_threshold
        if threshold > 0:
            results = [item for item in results if 1 / (1 + float(item[1])) >= threshold]
        return results

    def hybrid_search(
        self, query: str, k: int, file_id: str | None = None, *,
        request_id: str | None = None, attempt: int = 1,
    ) -> list[tuple[Document, float]]:
        with self._index_lock:
            if self._bm25 is None:
                self._load_retrieval_index()
            index = self._bm25
            markdown_chunks = self._markdown_chunks
            # 旧索引可能含无正文分块。多取同等数量，过滤后仍保留足够的候选。
            vector_hits = self.search(query, k=k + self._noncontent_chunks, file_id=file_id)[:k]

        keyword_hits = index.search_with_scores(query, k=k, file_id=file_id)
        # RRF 合并两路排名，避免直接比较向量距离和 BM25 分数。
        documents: dict[str, Document] = {}
        scores: dict[str, float] = defaultdict(float)
        for hits in (vector_hits, keyword_hits):
            for rank, (doc, _) in enumerate(hits, 1):
                documents[doc.id] = doc
                scores[doc.id] += 1 / (60 + rank)

        identifiers = technical_identifiers(query)
        specific = {identifier for identifier in identifiers if len(identifier) >= 8}
        ranked = sorted(
            scores,
            key=lambda doc_id: (
                -len(specific & index.explained[doc_id]),
                -len(identifiers & index.identifiers[doc_id]),
                -scores[doc_id],
            ),
        )
        fused_hits = [(documents[doc_id], scores[doc_id]) for doc_id in ranked[:k]]
        if request_id is not None:
            for route, hits in (
                ("vector_distance", vector_hits), ("bm25", keyword_hits), ("rrf", fused_hits)
            ):
                logger.info(
                    "request_id=%s attempt=%d stage=recall route=%s candidates=%r",
                    request_id, attempt, route,
                    [
                        {
                            "rank": rank, "chunk_id": doc.id,
                            "filename": doc.metadata.get("filename"),
                            "file_id": doc.metadata.get("file_id"),
                            "chunk": doc.metadata.get("chunk"), "score": round(float(score), 6),
                        }
                        for rank, (doc, score) in enumerate(hits, 1)
                    ],
                )
        hits = []
        for doc, score in fused_hits:
            expanded = self._expand_markdown(doc, markdown_chunks)
            if specific and specific <= index.explained[doc.id]:
                expanded = Document(
                    id=expanded.id, page_content=expanded.page_content,
                    metadata={**expanded.metadata, "explains_identifiers": True},
                )
            hits.append((expanded, score))
        return hits

    def _load_retrieval_index(self) -> None:
        data = self.store.get(include=["documents", "metadatas"])
        docs = [
            Document(id=doc_id, page_content=content, metadata=metadata or {})
            for doc_id, content, metadata in zip(data["ids"], data["documents"], data["metadatas"])
            if has_chunk_content(content)
        ]
        self._markdown_chunks = {
            (doc.metadata["file_id"], doc.metadata["chunk"]): doc
            for doc in docs
            if doc.metadata.get("filename", "").lower().endswith((".md", ".markdown"))
            and doc.metadata.get("file_id")
            and isinstance(doc.metadata.get("chunk"), int)
        }
        self._noncontent_chunks = len(data["ids"]) - len(docs)
        self._fingerprints = [
            (simhash(doc.page_content), token_set(doc.page_content)) for doc in docs
        ]
        self._bm25 = BM25Index(docs)

    @staticmethod
    def _expand_markdown(doc: Document, chunks: dict[tuple[str, int], Document]) -> Document:
        file_id = doc.metadata.get("file_id")
        chunk = doc.metadata.get("chunk")
        if (file_id, chunk) not in chunks:
            return doc
        previous = chunks.get((file_id, chunk - 1))
        parts = [doc]
        if previous and not MARKDOWN_HEADING.match(doc.page_content):
            parts.insert(0, previous)
        for number in range(chunk + 1, chunk + 3):
            following = chunks.get((file_id, number))
            if following is None or MARKDOWN_HEADING.match(following.page_content):
                break
            parts.append(following)
        if len(parts) == 1:
            return doc
        return Document(
            id=doc.id,
            page_content="\n\n".join(part.page_content for part in parts),
            metadata={
                **doc.metadata,
                "chunk_start": parts[0].metadata["chunk"],
                "chunk_end": parts[-1].metadata["chunk"],
            },
        )

    def count(self) -> int:
        return int(self.store._collection.count())

    def has_file(self, file_id: str) -> bool:
        return bool(self.store.get(where={"file_id": file_id}, limit=1, include=[])["ids"])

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
