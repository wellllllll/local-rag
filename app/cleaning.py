"""入库清洗管线：范式化、脱敏、结构保真、上下文元数据与质量门禁。

本模块只依赖标准库，便于独立验证；与 LangChain 的衔接由 ingest.py 完成。
"""
from __future__ import annotations

import hashlib
import html
import logging
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Callable, Iterable

logger = logging.getLogger("rag.cleaning")

# 与 bm25.technical_identifiers 保持一致，此处复制以避免本模块依赖 LangChain。
_IDENTIFIER_RE = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:[_-][A-Za-z0-9]+)+|[A-Za-z][A-Za-z0-9]*")
_FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
_FENCE_BLOCK_RE = re.compile(r"(?ms)^ {0,3}(`{3,}|~{3,})[^\n]*\n.*?^ {0,3}\1[ \t]*$")
_HEADING_RE = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.*?)[ \t]*#*\s*$")
_HRULE_RE = re.compile(r"^\s*(?:-(?:[ \t]*-){2,}|\*(?:[ \t]*\*){2,}|_(?:[ \t]*_){2,})\s*$")
_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$")
_LIST_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
_ANGLE_LINK_RE = re.compile(r"<(https?://[^>\s]+)>")
_ZERO_WIDTH = dict.fromkeys(map(ord, "\ufeff\u200b\u200c\u200d\u2060\u00ad"), None)
_PRIVATE_IP_RE = re.compile(
    r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}"
    r"|192\.168\.\d{1,3}\.\d{1,3})\b"
)
_SECRET_KV_RE = re.compile(
    r"(?i)\b(password|passwd|pwd|token|secret|api[_-]?key|access[_-]?key)\b(\s*[:=]\s*)[\"']?([^\s\"',;]{6,})"
)
_BEARER_RE = re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9._\-]{20,}")
_SK_KEY_RE = re.compile(r"\bsk-[A-Za-z0-9_\-]{20,}\b")
_AWS_KEY_RE = re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")
_INTERNAL_URL_RE = re.compile(r"https?://(?:wiki|git|nexus|jira)\.[^\s)\]]+", re.I)
_CJK_ALNUM_RE = re.compile(r"[\u3400-\u9fffA-Za-z0-9]")


class CleanSettings:
    """清洗开关的只读视图，屏蔽 Settings 具体字段，方便独立测试。"""

    def __init__(self, settings: object):
        get = lambda name, default: getattr(settings, name, default)
        self.normalize: bool = get("clean_normalize", True)
        self.structure: bool = get("clean_structure", True)
        self.metadata: bool = get("clean_metadata", True)
        self.quality_gate: bool = get("clean_quality_gate", True)
        self.min_chars: int = get("clean_min_chars", 40)
        self.max_factor: float = get("clean_max_chunk_factor", 1.5)
        self.min_score: float = get("clean_min_info_ratio", 0.35)
        self.quarantine: bool = get("clean_quarantine", True)
        self.dedup_exact: bool = get("clean_dedup_exact", True)
        self.redact: bool = get("clean_redact", False)
        self.redact_ip: bool = get("clean_redact_private_ip", True)
        self.redact_secrets: bool = get("clean_redact_secrets", True)
        self.incremental: bool = get("clean_incremental", True)
        self.dedup_near: bool = get("clean_dedup_near", True)
        self.simhash_distance: int = get("clean_simhash_distance", 3)
        self.jaccard: float = get("clean_jaccard_threshold", 0.90)
        self.chunk_size: int = get("chunk_size", 500)
        self.chunk_overlap: int = get("chunk_overlap", 80)
        self.ocr_enabled: bool = get("clean_ocr_enabled", False)
        self.ocr_lang: str = get("clean_ocr_lang", "chi_sim+eng")
        self.source_url: str = ""


@dataclass
class Block:
    """解析后的结构块。kind: heading/text/code/table/list/quote。"""

    kind: str
    text: str
    heading_path: str = ""
    meta: dict = field(default_factory=dict)


@dataclass
class CleanChunk:
    content: str
    body: str
    kind: str
    metadata: dict
    quality: float = 1.0


@dataclass
class GateReport:
    kept: int = 0
    merged: int = 0
    deduped: int = 0
    quarantined: int = 0
    average_score: float = 0.0
    reasons: list[str] = field(default_factory=list)
    chunks: list[CleanChunk] = field(default_factory=list)
    quarantine_items: list[CleanChunk] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "kept": self.kept,
            "merged": self.merged,
            "deduped": self.deduped,
            "quarantined": self.quarantined,
            "average_score": round(self.average_score, 3),
            "reasons": self.reasons[:20],
        }


def content_hash(text: str | bytes) -> str:
    if isinstance(text, str):
        text = text.encode("utf-8", errors="replace")
    return hashlib.sha256(text).hexdigest()


def has_chunk_content(text: str) -> bool:
    """过滤纯分隔线、纯标点等无正文分块。"""
    for line in text.splitlines():
        stripped = line.strip()
        if stripped and not _HRULE_RE.fullmatch(stripped) and _CJK_ALNUM_RE.search(stripped):
            return True
    return False


def identifiers(text: str, limit: int = 40) -> str:
    found = {
        token.casefold()
        for token in _IDENTIFIER_RE.findall(text)
        if "_" in token or re.search(r"[a-z][A-Z]", token) or (len(token) >= 3 and token.isupper())
    }
    return ",".join(sorted(found)[:limit])


def redact_text(text: str, cfg: CleanSettings) -> str:
    if not cfg.redact:
        return text
    if cfg.redact_secrets:
        text = _BEARER_RE.sub(r"\1<凭据已脱敏>", text)
        text = _SK_KEY_RE.sub("<API密钥已脱敏>", text)
        text = _AWS_KEY_RE.sub("<访问密钥已脱敏>", text)
        text = _SECRET_KV_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}<已脱敏>", text)
    if cfg.redact_ip:
        text = _PRIVATE_IP_RE.sub("<内网IP>", text)
    text = _INTERNAL_URL_RE.sub("<内部链接>", text)
    return text


def normalize_text(text: str, cfg: CleanSettings) -> str:
    """范式化文本；代码块只做行尾归一，避免破坏命令与示例。"""
    stashed: list[str] = []

    def _stash(match: re.Match[str]) -> str:
        stashed.append(match.group(0))
        return f"\x00CODE{len(stashed) - 1}\x00"

    text = _FENCE_BLOCK_RE.sub(_stash, text)
    text = html.unescape(text)
    text = text.translate(_ZERO_WIDTH)
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _ANGLE_LINK_RE.sub(r"\1", text)
    text = _LINK_RE.sub(lambda m: f"{m.group(1)}（{m.group(2)}）" if m.group(2) else m.group(1), text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    text = redact_text(text, cfg)

    def _restore(match: re.Match[str]) -> str:
        block = stashed[int(match.group(1))]
        return block.replace("\r\n", "\n").replace("\r", "\n")

    return re.sub(r"\x00CODE(\d+)\x00", _restore, text)


def split_front_matter(text: str) -> tuple[dict, str]:
    """解析简单的 YAML 风格头部，提取 source_url / version / updated_at 等。"""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, text
    for end in range(1, min(len(lines), 30)):
        if lines[end].strip() != "---":
            continue
        meta: dict[str, str] = {}
        for line in lines[1:end]:
            if ":" not in line:
                continue
            key, value = line.split(":", 1)
            value = value.strip().strip("\"'")
            if value:
                meta[key.strip()] = value
        return meta, "\n".join(lines[end + 1:])
    return {}, text


def _heading_path(headings: list[tuple[int, str]]) -> str:
    return " > ".join(title for _, title in headings)


def parse_markdown(text: str) -> tuple[dict, list[Block]]:
    """按标题、表格、代码块、列表、引用切分 Markdown，保留结构语义。"""
    front, text = split_front_matter(text)
    lines = text.splitlines()
    blocks: list[Block] = []
    headings: list[tuple[int, str]] = []
    index = 0

    def special(line: str) -> bool:
        stripped = line.strip()
        return (
            not stripped
            or bool(_HEADING_RE.match(line))
            or bool(_FENCE_RE.match(line))
            or bool(_HRULE_RE.fullmatch(stripped))
            or stripped.startswith(">")
            or bool(_LIST_RE.match(line))
            or (stripped.startswith("|") and index + 1 < len(lines) and bool(_TABLE_SEP_RE.match(lines[index + 1])))
        )

    while index < len(lines):
        line = lines[index]
        heading = _HEADING_RE.match(line)
        if heading:
            level = len(heading.group(1))
            title = heading.group(2).strip()
            headings = [item for item in headings if item[0] < level]
            headings.append((level, title))
            index += 1
            continue

        fence = _FENCE_RE.match(line)
        if fence:
            marker = fence.group(1)[0]
            count = len(fence.group(1))
            collected = [line]
            index += 1
            while index < len(lines):
                collected.append(lines[index])
                closing = lines[index].strip()
                if closing.startswith(marker * count) and not closing.strip(marker):
                    index += 1
                    break
                index += 1
            blocks.append(Block("code", "\n".join(collected), _heading_path(headings)))
            continue

        if _HRULE_RE.fullmatch(line.strip()):
            index += 1
            continue

        if line.lstrip().startswith("|") and index + 1 < len(lines) and _TABLE_SEP_RE.match(lines[index + 1]):
            collected = []
            while index < len(lines) and lines[index].lstrip().startswith("|"):
                collected.append(lines[index].strip())
                index += 1
            if len(collected) >= 2:
                blocks.append(Block("table", "\n".join(collected), _heading_path(headings)))
            continue

        if _LIST_RE.match(line):
            collected = []
            while index < len(lines) and (_LIST_RE.match(lines[index]) or (lines[index].startswith(("  ", "\t")) and lines[index].strip())):
                collected.append(lines[index].strip())
                index += 1
            blocks.append(Block("list", "\n".join(collected), _heading_path(headings)))
            continue

        if line.lstrip().startswith(">"):
            collected = []
            while index < len(lines) and lines[index].lstrip().startswith(">"):
                collected.append(re.sub(r"^\s*>\s?", "", lines[index]))
                index += 1
            text_block = "\n".join(part for part in collected if part.strip())
            if text_block.strip():
                blocks.append(Block("quote", text_block, _heading_path(headings)))
            continue

        collected = []
        while index < len(lines) and not special(lines[index]):
            collected.append(lines[index])
            index += 1
        paragraph = "\n".join(collected).strip()
        if paragraph:
            blocks.append(Block("text", paragraph, _heading_path(headings)))
        elif index < len(lines) and not lines[index].strip():
            index += 1

    return front, blocks


def parse_plain(text: str) -> list[Block]:
    blocks: list[Block] = []
    for part in re.split(r"\n\s*\n", text):
        part = part.strip()
        if part and has_chunk_content(part):
            blocks.append(Block("text", part))
    return blocks


def _split_table(block: Block, limit: int) -> list[str]:
    """切分大表时重复表头，保证每个分块都能独立解释列含义。"""
    rows = block.text.splitlines()
    if len(rows) < 3:
        return [block.text]
    header = rows[:2]
    groups: list[list[str]] = []
    current: list[str] = []
    for row in rows[2:]:
        size = sum(len(item) + 1 for item in header + current + [row])
        if current and size > limit:
            groups.append(current)
            current = []
        current.append(row)
    if current:
        groups.append(current)
    return ["\n".join(header + group) for group in groups]


def _group_lines(text: str, limit: int) -> list[str]:
    groups: list[str] = []
    current: list[str] = []
    for line in text.splitlines():
        if current and sum(len(item) + 1 for item in current) + len(line) > limit:
            groups.append("\n".join(current))
            current = []
        current.append(line)
    if current:
        groups.append("\n".join(current))
    return groups


def _with_context(path: str, body: str, chunk_size: int) -> str:
    """把标题路径作为上下文前缀，超长时退化为最后一级标题。"""
    if not path:
        return body
    prefix = f"{path}\n\n"
    if len(prefix) + len(body) > chunk_size * 2 and " > " in path:
        prefix = f"{path.rsplit(' > ', 1)[-1]}\n\n"
    if len(prefix) + len(body) > chunk_size * 2:
        prefix = ""
    return prefix + body


def build_chunks(
    blocks: Iterable[Block],
    *,
    cfg: CleanSettings,
    doc_type: str,
    display_name: str,
    file_id: str,
    source_hash: str = "",
    front_meta: dict | None = None,
    split_text: Callable[[str], list[str]],
) -> list[CleanChunk]:
    """结构感知分块：表格带表头、代码块与列表项原子化、段落走原有 splitter。"""
    chunks: list[CleanChunk] = []
    limit = max(cfg.chunk_size, 160)
    for block in blocks:
        body = block.text.strip()
        if not has_chunk_content(body):
            continue
        if block.kind == "table":
            parts = _split_table(block, limit)
        elif block.kind in {"code", "list"}:
            parts = [body] if block.kind == "code" else _group_lines(body, limit)
        else:
            parts = split_text(body)

        for part in parts:
            part = part.strip()
            if not has_chunk_content(part):
                continue
            content = _with_context(block.heading_path, part, limit) if cfg.metadata else part
            metadata: dict[str, str | int | float | bool] = {
                "file_id": file_id,
                "filename": display_name,
                "source": display_name,
                "doc_type": doc_type,
            }
            if cfg.metadata:
                metadata.update(
                    {
                        "section_path": block.heading_path,
                        "section": block.heading_path.rsplit(" > ", 1)[-1] if block.heading_path else "",
                        "block_type": block.kind,
                        "identifiers": identifiers(part),
                        "chunk_hash": content_hash(content),
                        "source_hash": source_hash,
                        "cleaned": True,
                    }
                )
                meta_source = {**(front_meta or {}), **block.meta}
                for key in ("source_url", "version", "updated_at"):
                    value = meta_source.get(key, "")
                    if value:
                        metadata[key] = str(value)[:500]
            chunks.append(CleanChunk(content=content, body=part, kind=block.kind, metadata=metadata))
    return chunks


def info_score(chunk: CleanChunk) -> float:
    """信息量打分：有效字符比例 + 字符多样性 + 长度充足度。"""
    body = chunk.body
    if not body:
        return 0.0
    meaningful = len(_CJK_ALNUM_RE.findall(body))
    ratio = meaningful / len(body)
    unique = len(set(body)) / len(body)
    length = min(len(body) / 160, 1.0)
    score = ratio * 0.55 + unique * 0.15 + length * 0.30
    if chunk.kind in {"code", "table"}:
        score = max(score, 0.75)
    return min(round(score, 4), 1.0)


def simhash(text: str) -> int:
    """64 位 SimHash，用于近重复候选筛选。"""
    tokens = [match.group(0) for match in re.finditer(r"[\u3400-\u9fff]{1,2}|[a-z0-9]+", text.casefold())]
    if not tokens:
        return 0
    counts: dict[str, int] = {}
    for token in tokens:
        counts[token] = counts.get(token, 0) + 1
    vector = [0] * 64
    for token, count in counts.items():
        digest = int.from_bytes(hashlib.md5(token.encode("utf-8")).digest()[:8], "big")
        for bit in range(64):
            vector[bit] += count if (digest >> bit) & 1 else -count
    result = 0
    for bit, value in enumerate(vector):
        if value > 0:
            result |= 1 << bit
    return result


def token_set(text: str) -> set[str]:
    return {match.group(0) for match in re.finditer(r"[\u3400-\u9fff]{1,2}|[a-z0-9]+", text.casefold())}


def hamming(a: int, b: int) -> int:
    # Python 3.9 没有 int.bit_count()，用兼容写法。
    return bin(a ^ b).count("1")


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def quality_gate(chunks: list[CleanChunk], *, cfg: CleanSettings) -> GateReport:
    """短块合并、信息量门禁、完全重复消解；低质块进入隔离区。"""
    report = GateReport()
    kept: list[CleanChunk] = []
    seen: set[str] = set()
    scores: list[float] = []

    def quarantine(chunk: CleanChunk, reason: str) -> None:
        report.quarantined += 1
        item = CleanChunk(
            content=chunk.content,
            body=chunk.body,
            kind=chunk.kind,
            metadata={**chunk.metadata, "quarantine_reason": reason},
            quality=chunk.quality,
        )
        report.quarantine_items.append(item)
        if len(report.reasons) < 100:
            report.reasons.append(f"{reason}: {chunk.body[:60]}")

    def same_section(left: CleanChunk, right: CleanChunk) -> bool:
        return left.metadata.get("section_path") == right.metadata.get("section_path")

    def fits(left: CleanChunk, right: CleanChunk) -> bool:
        return len(left.body) + len(right.body) <= cfg.chunk_size * cfg.max_factor

    def is_short(chunk: CleanChunk) -> bool:
        # 代码块、表格里的命令/参数本身很短但信息价值高，不按最短长度处理。
        return chunk.kind in {"text", "quote", "list"} and len(chunk.body.strip()) < cfg.min_chars

    candidates: list[CleanChunk] = []
    for chunk in chunks:
        chunk.quality = info_score(chunk)
        fingerprint = content_hash(re.sub(r"\s+", "", chunk.body))
        if cfg.dedup_exact and fingerprint in seen:
            report.deduped += 1
            continue
        if not has_chunk_content(chunk.content):
            quarantine(chunk, "无正文")
            continue
        seen.add(fingerprint)
        candidates.append(chunk)

    consumed: set[int] = set()
    for index, chunk in enumerate(candidates):
        if index in consumed:
            continue
        if cfg.quality_gate and is_short(chunk):
            previous = next(
                (item for item in reversed(kept) if same_section(item, chunk) and fits(item, chunk)),
                None,
            )
            if previous is not None:
                previous.body = f"{previous.body}\n{chunk.body}"
                previous.content = f"{previous.content}\n{chunk.body}"
                previous.metadata["chunk_hash"] = content_hash(previous.content)
                previous.quality = info_score(previous)
                report.merged += 1
                continue
            following = next(
                (
                    (number, item)
                    for number, item in enumerate(candidates[index + 1:], index + 1)
                    if number not in consumed and same_section(item, chunk)
                    and not is_short(item) and fits(item, chunk)
                ),
                None,
            )
            if following is not None:
                number, item = following
                item.body = f"{chunk.body}\n{item.body}"
                item.content = f"{chunk.content}\n{item.content}"
                item.metadata["chunk_hash"] = content_hash(item.content)
                item.quality = info_score(item)
                consumed.add(index)
                report.merged += 1
                continue
            quarantine(chunk, "短块无法合并")
            continue
        if cfg.quality_gate and chunk.quality < cfg.min_score:
            quarantine(chunk, f"信息量低({chunk.quality:.2f})")
            continue
        kept.append(chunk)

    for index, chunk in enumerate(kept):
        chunk.metadata["chunk"] = index
        chunk.metadata["quality_score"] = chunk.quality
        scores.append(chunk.quality)

    report.chunks = kept
    report.kept = len(kept)
    report.average_score = sum(scores) / len(scores) if scores else 0.0
    return report
