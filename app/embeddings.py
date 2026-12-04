"""可插拔的嵌入层。

provider 取值：
  auto    优先使用 OpenAI 兼容的 /embeddings，探测失败自动回退到本地哈希向量（默认）
  api     只使用 /embeddings
  hashing 只使用本地哈希向量，完全离线，无需下载模型
  local   使用 fastembed 本地模型（需要能访问 Hugging Face 下载权重）

注意：不同 provider 生成的向量不能混在同一个 collection 里，
因此 KnowledgeBase 会把 provider 编入 collection 名称。
"""
from __future__ import annotations

import hashlib
import logging
import math
import re
from typing import Iterable

from langchain_core.embeddings import Embeddings

from .config import Settings

logger = logging.getLogger("rag.embeddings")

_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]+|[a-z0-9]+")


class HashingEmbeddings(Embeddings):
    """无需模型、无需网络的字符 n-gram 特征哈希向量。

    适合作为开箱即用的兜底方案：中文按 1/2/3-gram 切分，英文按词与字符 n-gram，
    再做 L2 归一化，可直接用余弦相似度比较。
    """

    def __init__(self, dim: int = 1024):
        self.dim = dim

    def _features(self, text: str) -> set[str]:
        text = text.lower()
        grams: set[str] = set()
        for token in _TOKEN_RE.findall(text):
            grams.add(token)
            for n in (2, 3):
                if len(token) > n:
                    grams.update(token[i : i + n] for i in range(len(token) - n + 1))
        return grams

    def embed(self, texts: Iterable[str]) -> list[list[float]]:
        result: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self.dim
            for gram in self._features(text):
                digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest()
                idx = int.from_bytes(digest[:4], "big") % self.dim
                sign = 1.0 if digest[4] & 1 else -1.0
                vec[idx] += sign
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            result.append([v / norm for v in vec])
        return result

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.embed(texts)

    def embed_query(self, text: str) -> list[float]:
        return self.embed([text])[0]


class FastEmbedEmbeddings(Embeddings):
    """fastembed / ONNX 本地模型，需要预先能下载模型权重。"""

    def __init__(self, model_name: str):
        from fastembed import TextEmbedding

        logger.info("加载本地嵌入模型 %s（首次使用需要下载权重）", model_name)
        self._model = TextEmbedding(model_name=model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self._model.embed(list(texts))]

    def embed_query(self, text: str) -> list[float]:
        return next(self._model.embed([text])).tolist()


def _api_embeddings(settings: Settings) -> Embeddings:
    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(
        model=settings.embedding_model,
        base_url=settings.embedding_base_url,
        api_key=settings.embedding_api_key or "EMPTY",
        timeout=settings.request_timeout,
        max_retries=1,
        check_embedding_ctx_length=False,
    )


def build_embeddings(settings: Settings) -> tuple[Embeddings, str]:
    """返回 (embeddings, provider)，provider 会写入 collection 名称。"""
    provider = settings.embedding_provider

    if provider in ("auto", "api"):
        if not settings.embedding_api_key or not settings.embedding_base_url:
            if provider == "api":
                raise RuntimeError("EMBEDDING_PROVIDER=api 需要配置嵌入网关地址和 API Key")
            logger.warning("未配置嵌入网关地址或 API Key，嵌入层回退到本地 hashing 方案")
        else:
            try:
                emb = _api_embeddings(settings)
                emb.embed_query("连通性测试")
                logger.info("嵌入接口可用：%s (%s)", settings.embedding_base_url, settings.embedding_model)
                return emb, "api"
            except Exception as exc:  # 网关不支持该模型 / 网络不通
                if provider == "api":
                    raise RuntimeError(f"嵌入接口不可用：{exc}") from exc
                logger.warning("嵌入接口不可用（%s），回退到本地 hashing 方案", exc)

    if provider == "local":
        try:
            return FastEmbedEmbeddings(settings.embedding_model), "local"
        except Exception as exc:
            raise RuntimeError(f"本地嵌入模型加载失败：{exc}") from exc

    return HashingEmbeddings(), "hashing"
