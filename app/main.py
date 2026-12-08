"""私有知识库服务入口：文件上传 + LangGraph 问答。"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, Response, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from .config import QUARANTINE_DIR, UPLOAD_DIR, load_settings
from .drafts import OutlineRequest, SectionRequest, plan_outline, write_section
from .graph import build_chat_model, build_graph
from .ingest import MAX_UPLOAD_BYTES, ingest_path_with_report, safe_filename, save_upload
from .sessions import SessionStore
from .vectorstore import KnowledgeBase

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("rag.main")

STATIC_DIR = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = load_settings()
    logger.info("初始化知识库，LLM=%s, base=%s", settings.llm_model, settings.llm_base_url)
    kb = KnowledgeBase(settings)
    app.state.settings = settings
    app.state.kb = kb
    app.state.sessions = SessionStore()
    app.state.llm = build_chat_model(settings) if settings.llm_ready else None
    app.state.graph = build_graph(kb, app.state.llm, settings) if app.state.llm else None
    yield


app = FastAPI(title="Private RAG", version="1.0.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    history: list[dict[str, str]] = Field(default_factory=list)
    top_k: Optional[int] = Field(default=None, ge=1, le=20)
    file_id: Optional[str] = Field(default=None, pattern=r"^[0-9a-f]{32}$")
    session_id: Optional[str] = Field(default=None, pattern=r"^[0-9a-f]{32}$")


class SessionCreate(BaseModel):
    title: Optional[str] = Field(default=None, max_length=60)


class SessionRename(BaseModel):
    title: str = Field(min_length=1, max_length=60)


def _sessions() -> SessionStore:
    return app.state.sessions


def _check_session_id(session_id: str) -> None:
    if not re.fullmatch(r"[0-9a-f]{32}", session_id):
        raise HTTPException(status_code=404, detail="会话不存在")


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict[str, Any]:
    s: Any = app.state.settings
    kb: KnowledgeBase = app.state.kb
    return {
        "status": "ok",
        "llm_ready": s.llm_ready,
        "llm_model": s.llm_model,
        "llm_base_url": s.llm_base_url,
        "embedding_provider": kb.provider,
        "embedding_model": s.embedding_model if kb.provider == "api" else kb.provider,
        "collection": kb.collection_name,
        "chunks": kb.count(),
        "files": len(kb.list_files()),
        "sessions": len(app.state.sessions.list_sessions()),
    }


@app.get("/api/documents")
def documents() -> list[dict[str, Any]]:
    """已入库文件列表，附带上传文件的大小与上传时间（取自 uploads 目录）。"""
    files = app.state.kb.list_files()
    for item in files:
        try:
            for path in UPLOAD_DIR.glob(f"{item['file_id']}.*"):
                stat = path.stat()
                item["size"] = stat.st_size
                item["uploaded_at"] = stat.st_mtime
                break
        except OSError:
            logger.warning("读取上传文件信息失败：%s", item.get("file_id"))
    return files


@app.post("/api/upload")
async def upload(file: UploadFile = File(...)) -> dict[str, Any]:
    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="文件超过 30 MB 上限")
    display_name = safe_filename(file.filename or "upload")
    return await run_in_threadpool(index_upload, content, display_name)


def index_upload(content: bytes, display_name: str) -> dict[str, Any]:
    source_hash = hashlib.sha256(content).hexdigest()
    try:
        file_id, path = save_upload(content, display_name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    try:
        chunks, report = ingest_path_with_report(
            path, file_id, display_name, app.state.settings, source_hash
        )
    except Exception as exc:
        path.unlink(missing_ok=True)
        app.state.kb.delete_file(file_id)
        logger.exception("文件解析失败")
        raise HTTPException(status_code=400, detail="文件无法解析，请检查格式和文件内容") from exc
    if not chunks:
        path.unlink(missing_ok=True)
        raise HTTPException(status_code=422, detail="没有可索引的文本。扫描版 PDF 请先开启 OCR 或进行文字识别")
    try:
        index_report = app.state.kb.add_with_report(chunks, file_id, source_hash)
    except Exception as exc:
        logger.exception("文档入库失败")
        app.state.kb.delete_file(file_id)
        path.unlink(missing_ok=True)
        raise HTTPException(status_code=503, detail="文档入库失败，请稍后重试") from exc
    return {
        "file_id": file_id,
        "filename": display_name,
        "chunks": index_report["added"],
        "quality": report.as_dict(),
        "index": {key: value for key, value in index_report.items() if key != "added"},
    }


@app.get("/api/documents/{file_id}/quarantine")
def quarantined_chunks(file_id: str) -> list[dict[str, Any]]:
    """查看被质量门禁隔离的块，确认后再决定是否人工补录。"""
    _check_session_id(file_id)
    path = QUARANTINE_DIR / f"{file_id}.jsonl"
    if not path.is_file():
        return []
    result: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            result.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return result


@app.delete("/api/documents/{file_id}")
def delete_document(file_id: str) -> dict[str, Any]:
    if not re.fullmatch(r"[0-9a-f]{32}", file_id):
        raise HTTPException(status_code=404, detail="文档不存在")
    removed = app.state.kb.delete_file(file_id)
    for path in UPLOAD_DIR.glob(f"{file_id}.*"):
        path.unlink(missing_ok=True)
    return {"file_id": file_id, "removed_chunks": removed}


@app.get("/api/sessions")
def list_sessions() -> list[dict[str, Any]]:
    """历史会话列表，按最近更新时间倒序。"""
    return _sessions().list_sessions()


@app.post("/api/sessions", status_code=201)
def create_session(payload: SessionCreate) -> dict[str, Any]:
    return _sessions().create_session(payload.title or "")


@app.get("/api/sessions/{session_id}")
def get_session(session_id: str) -> dict[str, Any]:
    _check_session_id(session_id)
    session = _sessions().get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="会话不存在")
    return session


@app.patch("/api/sessions/{session_id}")
def rename_session(session_id: str, payload: SessionRename) -> dict[str, Any]:
    _check_session_id(session_id)
    session = _sessions().rename_session(session_id, payload.title)
    if session is None:
        raise HTTPException(status_code=404, detail="会话不存在")
    return session


@app.delete("/api/sessions/{session_id}")
def delete_session(session_id: str) -> dict[str, Any]:
    _check_session_id(session_id)
    if not _sessions().delete_session(session_id):
        raise HTTPException(status_code=404, detail="会话不存在")
    return {"id": session_id, "deleted": True}


def _check_draft_scope(file_id: str | None) -> None:
    if app.state.llm is None:
        raise HTTPException(status_code=503, detail="请先配置知识库的语言模型")
    kb = app.state.kb
    if file_id and not kb.has_file(file_id):
        raise HTTPException(status_code=404, detail="所选资料已移除，请重新选择检索范围")
    if not kb.count():
        raise HTTPException(status_code=422, detail="资料库为空，请先上传并索引相关资料")


@app.post("/api/drafts/outline")
def draft_outline(req: OutlineRequest) -> dict[str, list[str]]:
    _check_draft_scope(req.file_id)
    try:
        return {"sections": plan_outline(app.state.kb, app.state.llm, req)}
    except Exception as exc:
        logger.error("大纲生成失败：%s", type(exc).__name__)
        raise HTTPException(status_code=502, detail="大纲生成失败，请重试或手动填写大纲") from exc


@app.post("/api/drafts/section")
def draft_section(req: SectionRequest) -> dict[str, Any]:
    if req.section_index >= len(req.sections):
        raise HTTPException(status_code=422, detail="章节序号超出大纲范围")
    _check_draft_scope(req.file_id)
    try:
        return write_section(app.state.kb, app.state.llm, req)
    except Exception as exc:
        logger.error("第 %d 章生成失败：%s", req.section_index + 1, type(exc).__name__)
        raise HTTPException(status_code=502, detail="本章生成失败，请重试") from exc


@app.post("/api/query")
def query(req: QueryRequest, response: Response) -> dict[str, Any]:
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="请输入问题")
    if app.state.graph is None:
        raise HTTPException(
            status_code=503,
            detail="请在 .env 中配置 LLM_BASE_URL、LLM_MODEL 和 LLM_API_KEY 后重启服务",
        )
    request_id = uuid4().hex
    response.headers["X-Request-ID"] = request_id
    logger.info("request_id=%s stage=query status=start", request_id)
    state: dict[str, Any] = {
        "request_id": request_id,
        "question": question,
        "history": req.history[-6:],
        "rewrite_count": 0,
        "top_k": req.top_k,
        "file_id": req.file_id,
    }
    try:
        result = app.state.graph.invoke(state)
    except Exception as exc:
        logger.exception("request_id=%s 问答失败", request_id)
        raise HTTPException(status_code=502, detail="问答服务暂时不可用，请稍后重试") from exc
    answer = result.get("answer", "")
    sources = result.get("sources", [])
    session: Optional[dict[str, Any]] = None
    try:
        session = _sessions().record_exchange(
            req.session_id, question, answer, sources, req.file_id
        )
    except Exception:
        # 落库失败不影响本次回答，只记日志。
        logger.exception("request_id=%s 会话保存失败", request_id)
    logger.info("request_id=%s stage=query status=complete", request_id)
    return {
        "answer": answer,
        "sources": sources,
        "used_query": result.get("rewritten_question") or question,
        "session": session,
    }
