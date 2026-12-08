"""针对中英文文档分块的内存 BM25 索引。"""
from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from heapq import nsmallest
from string import punctuation

from langchain_core.documents import Document

_TOKEN_RE = re.compile(r"([\u3400-\u4dbf\u4e00-\u9fff]+)|([a-z0-9]+)")


_IDENTIFIER_RE = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:[_-][A-Za-z0-9]+)+|[A-Za-z][A-Za-z0-9]*")


def technical_identifiers(text: str) -> set[str]:
    return {
        token.casefold()
        for token in _IDENTIFIER_RE.findall(text)
        if "_" in token
        or re.search(r"[a-z][A-Z]", token)
        or (len(token) >= 3 and token.isupper())
    }


def explained_identifiers(text: str) -> set[str]:
    identifiers: set[str] = set()
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("#") or line.endswith(("?", "？")):
            continue
        for match in re.finditer(r"`([^`]+)`", line):
            explanation = line[match.end():].strip(punctuation + " \t")
            if len(explanation) >= 8:
                identifiers.update(technical_identifiers(match[1]))
    return identifiers


def _tokens(text: str, *, include_han_unigrams: bool = False) -> Iterator[str]:
    text = unicodedata.normalize("NFKC", text).casefold()
    for match in _TOKEN_RE.finditer(text):
        han, word = match.groups()
        if han is None:
            yield word
            continue
        if include_han_unigrams or len(han) == 1:
            yield from han
        for i in range(len(han) - 1):
            yield han[i : i + 2]


class BM25Index:
    def __init__(self, documents: Iterable[Document]):
        self.documents: dict[str, Document] = {}
        self.identifiers: dict[str, set[str]] = {}
        self.explained: dict[str, set[str]] = {}
        self._postings: dict[str, list[tuple[str, int]]] = defaultdict(list)
        lengths: dict[str, int] = {}
        for doc in documents:
            if doc.id is None:
                raise ValueError("BM25 文档缺少分块 ID")
            self.documents[doc.id] = doc
            self.identifiers[doc.id] = technical_identifiers(doc.page_content)
            self.explained[doc.id] = explained_identifiers(doc.page_content)
            counts = Counter(_tokens(doc.page_content, include_han_unigrams=True))
            lengths[doc.id] = sum(counts.values())
            for term, count in counts.items():
                self._postings[term].append((doc.id, count))

        average_length = sum(lengths.values()) / max(len(lengths), 1) or 1.0
        self._k1 = 1.2
        b = 0.75
        self._norm = {
            doc_id: self._k1 * (1 - b + b * length / average_length)
            for doc_id, length in lengths.items()
        }

    def search(self, query: str, k: int, file_id: str | None = None) -> list[Document]:
        return [doc for doc, _ in self.search_with_scores(query, k, file_id)]

    def search_with_scores(
        self, query: str, k: int, file_id: str | None = None
    ) -> list[tuple[Document, float]]:
        scores: dict[str, float] = defaultdict(float)
        for term in dict.fromkeys(_tokens(query)):
            postings = self._postings.get(term, ())
            df = len(postings)
            idf = math.log1p((len(self.documents) - df + 0.5) / (df + 0.5))
            for doc_id, frequency in postings:
                doc = self.documents[doc_id]
                if file_id is not None and doc.metadata.get("file_id") != file_id:
                    continue
                scores[doc_id] += idf * frequency * (self._k1 + 1) / (frequency + self._norm[doc_id])

        identifiers = technical_identifiers(query)
        specific = {identifier for identifier in identifiers if len(identifier) >= 8}
        ranked = nsmallest(
            k, scores,
            key=lambda doc_id: (
                -len(specific & self.explained[doc_id]),
                -len(identifiers & self.identifiers[doc_id]),
                -scores[doc_id], doc_id,
            ),
        )
        return [(self.documents[doc_id], scores[doc_id]) for doc_id in ranked]
