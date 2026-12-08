"""文档解析与切片。支持 txt / md / pdf / docx / csv。"""
from __future__ import annotations

import logging
import re
import uuid
from pathlib import Path

from langchain_community.document_loaders import (
    CSVLoader,
    Docx2txtLoader,
    PyPDFLoader,
    TextLoader,
)
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import Settings, UPLOAD_DIR

logger = logging.getLogger("rag.ingest")

SUPPORTED_EXT = {".txt", ".md", ".markdown", ".log", ".pdf", ".docx", ".csv"}
MAX_UPLOAD_BYTES = 30 * 1024 * 1024
MARKDOWN_RULE = re.compile(r"(?:-(?:[ \t]*-){2,}|\*(?:[ \t]*\*){2,}|_(?:[ \t]*_){2,})")
MARKDOWN_HEADING = re.compile(r"^ {0,3}#{1,6}(?:[ \t]|$)")
MARKDOWN_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")


def has_chunk_content(text: str) -> bool:
    return any(line.strip() and not MARKDOWN_RULE.fullmatch(line.strip()) for line in text.splitlines())


def safe_filename(name: str) -> str:
    basename = Path(name.replace("\\", "/")).name
    suffix = Path(basename).suffix
    stem = re.sub(r"[\x00-\x1f\x7f]", "_", Path(basename).stem)
    return (stem[:120] or "upload") + suffix[:16]


def save_upload(content: bytes, original_name: str) -> tuple[str, Path]:
    """返回 (file_id, 落盘路径)。同名文件以新 id 保存，避免相互覆盖。"""
    if len(content) > MAX_UPLOAD_BYTES:
        raise ValueError("文件超过 30 MB 上限")
    suffix = Path(safe_filename(original_name)).suffix.lower()
    if suffix not in SUPPORTED_EXT:
        raise ValueError(f"不支持的文件类型：{suffix or '无后缀'}；支持 {sorted(SUPPORTED_EXT)}")
    file_id = uuid.uuid4().hex
    path = UPLOAD_DIR / f"{file_id}{suffix}"
    path.write_bytes(content)
    return file_id, path


def _load(path: Path) -> list[Document]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        loader = PyPDFLoader(str(path))
    elif suffix == ".docx":
        loader = Docx2txtLoader(str(path))
    elif suffix == ".csv":
        loader = CSVLoader(str(path), encoding="utf-8")
    else:
        loader = TextLoader(str(path), autodetect_encoding=True)
    return loader.load()


def _split_markdown_sections(doc: Document) -> list[Document]:
    """按 ATX 标题划分章节，保留标题和正文原有格式。"""
    lines = doc.page_content.splitlines(keepends=True)
    starts = [0]
    fence = ""

    for index, line in enumerate(lines):
        line = line.rstrip("\r\n")
        if index == 0:
            line = line.removeprefix("\ufeff")
        match = MARKDOWN_FENCE.match(line)
        if match:
            marker, rest = match.groups()
            if fence:
                if marker.startswith(fence) and not rest.strip(" \t"):
                    fence = ""
            elif marker[0] == "~" or "`" not in rest:
                fence = marker
        elif not fence and index and MARKDOWN_HEADING.match(line):
            starts.append(index)

    if len(starts) == 1:
        return [doc]

    return [
        Document(page_content="".join(lines[start:end]), metadata=doc.metadata)
        for start, end in zip(starts, starts[1:] + [len(lines)])
    ]


def ingest_path(path: Path, file_id: str, display_name: str, settings: Settings) -> list[Document]:
    docs = _load(path)
    if path.suffix.lower() in {".md", ".markdown"}:
        docs = [section for doc in docs for section in _split_markdown_sections(doc)]
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
    )
    chunks = [chunk for chunk in splitter.split_documents(docs) if has_chunk_content(chunk.page_content)]
    for i, chunk in enumerate(chunks):
        chunk.metadata.update(
            {
                "file_id": file_id,
                "filename": display_name,
                "chunk": i,
                "source": display_name,
            }
        )
    logger.info("解析 %s -> %d 个分块", display_name, len(chunks))
    return chunks
