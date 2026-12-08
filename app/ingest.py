"""文档解析、清洗与切片。支持 txt/md/markdown/log/pdf/docx/csv/xlsx/html。"""
from __future__ import annotations

import json
import logging
import re
import uuid
import zipfile
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from xml.etree import ElementTree

from langchain_community.document_loaders import (
    CSVLoader,
    Docx2txtLoader,
    PyPDFLoader,
    TextLoader,
)
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .cleaning import (
    Block,
    CleanSettings,
    GateReport,
    build_chunks,
    content_hash,
    has_chunk_content,
    normalize_text,
    parse_markdown,
    parse_plain,
    quality_gate,
)
from .config import QUARANTINE_DIR, UPLOAD_DIR, Settings

logger = logging.getLogger("rag.ingest")

SUPPORTED_EXT = {
    ".txt", ".md", ".markdown", ".log", ".pdf", ".docx", ".csv", ".xlsx", ".html", ".htm",
}
MAX_UPLOAD_BYTES = 30 * 1024 * 1024
MARKDOWN_RULE = re.compile(r"(?:-(?:[ \t]*-){2,}|\*(?:[ \t]*\*){2,}|_(?:[ \t]*_){2,})")
MARKDOWN_HEADING = re.compile(r"^ {0,3}#{1,6}(?:[ \t]|$)")
MARKDOWN_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def has_content(text: str) -> bool:
    return has_chunk_content(text)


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


class _HTMLText(HTMLParser):
    _BREAKS = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section", "table"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.skip = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style", "noscript"}:
            self.skip += 1
        elif tag in self._BREAKS:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style", "noscript"} and self.skip:
            self.skip -= 1
        elif tag in self._BREAKS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self.skip:
            self.parts.append(data)


def _load_html(path: Path) -> list[Document]:
    parser = _HTMLText()
    parser.feed(path.read_text(encoding="utf-8", errors="replace"))
    text = re.sub(r"[ \t]+", " ", "".join(parser.parts))
    return [Document(page_content=text, metadata={"source": path.name})]


def _cell_ref_index(ref: str) -> int:
    match = re.match(r"([A-Z]+)", ref or "")
    if not match:
        return 0
    value = 0
    for char in match.group(1):
        value = value * 26 + ord(char) - 64
    return value - 1


def _load_xlsx(path: Path) -> list[Document]:
    """用标准库读取 xlsx，转换成 Markdown 表格，避免新增离线依赖。"""
    docs: list[Document] = []
    with zipfile.ZipFile(path) as archive:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in archive.namelist():
            root = ElementTree.fromstring(archive.read("xl/sharedStrings.xml"))
            for item in root.findall(f"{_NS}si"):
                shared.append("".join(node.text or "" for node in item.iter(f"{_NS}t")))
        sheets = sorted(
            name for name in archive.namelist()
            if name.startswith("xl/worksheets/sheet") and name.endswith(".xml")
        )
        for number, sheet in enumerate(sheets, 1):
            root = ElementTree.fromstring(archive.read(sheet))
            rows: list[str] = []
            for row in root.iter(f"{_NS}row"):
                cells: dict[int, str] = {}
                for cell in row.findall(f"{_NS}c"):
                    index = _cell_ref_index(cell.get("r", ""))
                    kind = cell.get("t")
                    value_node = cell.find(f"{_NS}v")
                    inline = cell.find(f"{_NS}is")
                    if kind == "s" and value_node is not None and value_node.text:
                        value = shared[int(value_node.text)]
                    elif kind == "inlineStr" and inline is not None:
                        value = "".join(node.text or "" for node in inline.iter(f"{_NS}t"))
                    else:
                        value = value_node.text if value_node is not None and value_node.text else ""
                    cells[index] = re.sub(r"\s+", " ", value).strip()
                if not cells:
                    continue
                width = max(cells) + 1
                rows.append("| " + " | ".join(cells.get(i, "") for i in range(width)) + " |")
            if len(rows) < 2:
                continue
            width = rows[0].count("|") - 1
            table = "\n".join([rows[0], "| " + " | ".join(["---"] * width) + " |", *rows[1:]])
            docs.append(Document(page_content=table, metadata={"source": path.name, "sheet": number}))
    return docs


def _load_pdf(path: Path, cfg: CleanSettings) -> list[Document]:
    docs = PyPDFLoader(str(path)).load()
    if not getattr(cfg, "ocr_enabled", False):
        return docs
    text = "\n".join(doc.page_content for doc in docs)
    if len(re.findall(r"[\u3400-\u9fffA-Za-z0-9]", text)) >= 50:
        return docs
    try:
        import pytesseract
        from pdf2image import convert_from_path
    except ImportError:
        logger.warning("检测到扫描版 PDF，但未安装 OCR 可选依赖 pytesseract/pdf2image，跳过")
        return docs
    try:
        pages = convert_from_path(str(path), dpi=200)
        lang = getattr(cfg, "ocr_lang", "chi_sim+eng")
        docs = [
            Document(
                page_content=pytesseract.image_to_string(image, lang=lang),
                metadata={"source": path.name, "page": number},
            )
            for number, image in enumerate(pages, 1)
        ]
        logger.info("OCR 完成：%s，%d 页", path.name, len(docs))
    except Exception as exc:
        logger.warning("OCR 失败，沿用原始解析结果：%s", exc)
    return docs


def _load(path: Path, cfg: CleanSettings) -> list[Document]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _load_pdf(path, cfg)
    if suffix == ".docx":
        return Docx2txtLoader(str(path)).load()
    if suffix == ".csv":
        return CSVLoader(str(path), encoding="utf-8").load()
    if suffix == ".xlsx":
        return _load_xlsx(path)
    if suffix in {".html", ".htm"}:
        return _load_html(path)
    return TextLoader(str(path), autodetect_encoding=True).load()


def _split_markdown_sections(doc: Document) -> list[Document]:
    """保留原有按标题切节的公开行为，供兼容调用使用。"""
    lines = doc.page_content.splitlines(keepends=True)
    starts = [0]
    fence = ""
    for index, line in enumerate(lines):
        stripped = line.rstrip("\r\n")
        if index == 0:
            stripped = stripped.removeprefix("\ufeff")
        match = MARKDOWN_FENCE.match(stripped)
        if match:
            marker, rest = match.groups()
            if fence:
                if marker.startswith(fence) and not rest.strip(" \t"):
                    fence = ""
            elif marker[0] == "~" or "`" not in rest:
                fence = marker
        elif not fence and index and MARKDOWN_HEADING.match(stripped):
            starts.append(index)
    if len(starts) == 1:
        return [doc]
    return [
        Document(page_content="".join(lines[start:end]), metadata=doc.metadata)
        for start, end in zip(starts, starts[1:] + [len(lines)])
    ]


def _make_splitter(settings: Settings, size: int) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=max(size, 80),
        chunk_overlap=min(settings.chunk_overlap, max(size // 4, 0)),
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
    )


def _write_quarantine(file_id: str, display_name: str, report: GateReport, chunks: list) -> None:
    if not report.quarantined:
        return
    QUARANTINE_DIR.mkdir(parents=True, exist_ok=True)
    target = QUARANTINE_DIR / f"{file_id}.jsonl"
    stamp = datetime.now(timezone.utc).isoformat()
    with target.open("w", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "file_id": file_id,
                    "filename": display_name,
                    "created_at": stamp,
                    "summary": report.as_dict(),
                },
                ensure_ascii=False,
            ) + "\n"
        )
        for chunk in chunks:
            handle.write(
                json.dumps(
                    {
                        "file_id": file_id,
                        "filename": display_name,
                        "created_at": stamp,
                        "body": chunk.body[:2000],
                        "score": chunk.quality,
                        "kind": chunk.kind,
                        "section_path": chunk.metadata.get("section_path", ""),
                    },
                    ensure_ascii=False,
                ) + "\n"
            )


def ingest_path_with_report(
    path: Path,
    file_id: str,
    display_name: str,
    settings: Settings,
    source_hash: str = "",
    cfg: CleanSettings | None = None,
) -> tuple[list[Document], GateReport]:
    """解析 -> 范式化 -> 结构分块 -> 质量门禁，返回文档与质检报告。"""
    cfg = cfg or CleanSettings(settings)
    raw_docs = _load(path, cfg)
    suffix = path.suffix.lower()
    front_meta: dict[str, str] = {}

    normalized: list[str] = []
    for doc in raw_docs:
        text = normalize_text(doc.page_content, cfg) if cfg.normalize else doc.page_content
        if text.strip():
            normalized.append(text)

    if suffix in {".md", ".markdown"} and cfg.structure:
        front_meta, blocks = parse_markdown("\n\n".join(normalized))
    elif suffix in {".md", ".markdown"}:
        blocks = parse_plain("\n\n".join(normalized))
    else:
        blocks = [
            Block("text", text, meta={key: str(value) for key, value in doc.metadata.items()})
            for text, doc in zip(normalized, raw_docs)
            if text.strip()
        ]

    splitter = _make_splitter(settings, settings.chunk_size)

    def split_text(text: str) -> list[str]:
        return [piece for piece in splitter.split_text(text) if has_content(piece)]

    chunks = build_chunks(
        blocks,
        cfg=cfg,
        doc_type=suffix.lstrip("."),
        display_name=display_name,
        file_id=file_id,
        source_hash=source_hash or content_hash(path.read_bytes()),
        front_meta=front_meta,
        split_text=split_text,
    )
    report = quality_gate(chunks, cfg=cfg)
    if cfg.quarantine and report.quarantined:
        _write_quarantine(file_id, display_name, report, report.quarantine_items)
    docs = [Document(page_content=chunk.content, metadata=chunk.metadata) for chunk in report.chunks]
    logger.info(
        "解析 %s -> %d 分块（合并 %d / 去重 %d / 隔离 %d）",
        display_name, report.kept, report.merged, report.deduped, report.quarantined,
    )
    return docs, report


def ingest_path(path: Path, file_id: str, display_name: str, settings: Settings) -> list[Document]:
    """兼容旧调用：只返回分块。"""
    docs, _ = ingest_path_with_report(path, file_id, display_name, settings)
    return docs
