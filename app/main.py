"""私有知识库服务入口：文件上传 + LangGraph 问答。"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from threading import Lock
from typing import Any, Optional
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, Response, UploadFile
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from openai import APIConnectionError, APIStatusError, APITimeoutError
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from .config import QUARANTINE_DIR, UPLOAD_DIR, Settings, load_settings
from .drafts import (
    IncompleteSectionError, OutlineRequest, SectionRequest, aclosing,
    plan_outline, prepare_section, stream_section, write_section,
)
from .graph import build_chat_model, build_graph, call_llm
from .ingest import MAX_UPLOAD_BYTES, ingest_path_with_report, safe_filename, save_upload
from .model_config import (
    ModelConfig,
    ModelConfigs,
    apply_model_config,
    build_model_config,
    describe_model_configs,
    load_model_configs,
    save_model_configs,
)
from .sessions import SessionStore
from .vectorstore import KnowledgeBase

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("rag.main")

STATIC_DIR = Path(__file__).parent / "static"
_config_lock = Lock()


@dataclass(frozen=True)
class ModelRuntime:
    configs: ModelConfigs
    settings: Settings
    llm: Any = None
    graph: Any = None


def _build_model_runtime(app: FastAPI, configs: ModelConfigs) -> ModelRuntime:
    settings = apply_model_config(app.state.env_settings, configs.find(configs.active_id))
    if not settings.llm_ready:
        return ModelRuntime(configs, settings)
    llm = build_chat_model(settings)
    return ModelRuntime(configs, settings, llm, build_graph(app.state.kb, llm, settings))


@asynccontextmanager
async def lifespan(app: FastAPI):
    env_settings = load_settings()
    app.state.env_settings = env_settings
    app.state.kb = KnowledgeBase(env_settings)
    app.state.sessions = SessionStore()
    app.state.model_runtime = _build_model_runtime(app, load_model_configs())
    logger.info("知识库已初始化，问答模型=%s", app.state.model_runtime.settings.llm_model)
    yield


app = FastAPI(title="Private RAG", version="1.0.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    history: list[dict[str, str]] = Field(default_factory=list)
    top_k: Optional[int] = Field(default=None, ge=1, le=20)
    file_id: Optional[str] = Field(default=None, pattern=r"^[0-9a-f]{32}$")
    session_id: Optional[str] = Field(default=None, pattern=r"^[0-9a-f]{32}$")
    use_knowledge_base: bool = True


class SessionCreate(BaseModel):
    title: Optional[str] = Field(default=None, max_length=60)


class SessionRename(BaseModel):
    title: str = Field(min_length=1, max_length=60)


class ModelConfigPayload(BaseModel):
    id: Optional[str] = Field(default=None, max_length=32)
    label: str = Field(default="", max_length=80)
    base_url: str = Field(default="", max_length=500)
    api_key: str = Field(default="", max_length=500)
    model: str = Field(default="", max_length=200)
    temperature: Optional[float] = Field(default=None, ge=0, le=2)
    timeout: Optional[float] = Field(default=None, ge=1, le=300)
    activate: bool = True


@app.exception_handler(RequestValidationError)
async def _redact_config_validation(request, exc):
    if request.url.path.startswith("/api/model-config"):
        return JSONResponse(status_code=422, content={"detail": "请检查模型配置字段的格式和范围"})
    return await request_validation_exception_handler(request, exc)


def _sessions() -> SessionStore:
    return app.state.sessions


def _model_status(runtime: ModelRuntime) -> dict[str, Any]:
    return describe_model_configs(runtime.settings, runtime.configs, app.state.env_settings)


def _get_profile(configs: ModelConfigs, profile_id: str) -> ModelConfig:
    profile = configs.find(profile_id)
    if profile is None:
        raise HTTPException(status_code=404, detail="模型配置不存在")
    return profile


def _resolve_payload(payload: ModelConfigPayload, configs: ModelConfigs) -> ModelConfig:
    existing = _get_profile(configs, payload.id) if payload.id is not None else None
    try:
        return build_model_config(
            payload.base_url, payload.model, payload.api_key, payload.label,
            payload.temperature, payload.timeout, existing,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _commit_model_configs(configs: ModelConfigs) -> dict[str, Any]:
    current = app.state.model_runtime
    if configs.active_id == current.configs.active_id and (
        configs.find(configs.active_id) == current.configs.find(current.configs.active_id)
    ):
        runtime = replace(current, configs=configs)
    else:
        try:
            runtime = _build_model_runtime(app, configs)
        except Exception as exc:
            logger.warning("初始化候选模型失败：%s", type(exc).__name__)
            raise HTTPException(status_code=422, detail="无法初始化模型，请检查连接参数") from exc
    try:
        save_model_configs(configs)
    except OSError as exc:
        logger.exception("保存页面模型配置失败")
        raise HTTPException(status_code=500, detail="模型配置保存失败，请检查数据目录权限") from exc
    app.state.model_runtime = runtime
    return _model_status(runtime)


def _check_session_id(session_id: str) -> None:
    if not re.fullmatch(r"[0-9a-f]{32}", session_id):
        raise HTTPException(status_code=404, detail="会话不存在")


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict[str, Any]:
    runtime = app.state.model_runtime
    s = runtime.settings
    kb: KnowledgeBase = app.state.kb
    return {
        "status": "ok",
        "llm_ready": s.llm_ready,
        "llm_model": s.llm_model,
        "llm_base_url": s.llm_base_url,
        "llm_source": "page" if runtime.configs.active_id else "env",
        "embedding_provider": kb.provider,
        "embedding_model": s.embedding_model if kb.provider == "api" else kb.provider,
        "collection": kb.collection_name,
        "chunks": kb.count(),
        "files": len(kb.list_files()),
        "sessions": len(app.state.sessions.list_sessions()),
    }


@app.get("/api/model-config")
def get_model_config() -> dict[str, Any]:
    return _model_status(app.state.model_runtime)


@app.put("/api/model-config")
def update_model_config(payload: ModelConfigPayload) -> dict[str, Any]:
    with _config_lock:
        configs = app.state.model_runtime.configs
        profile = _resolve_payload(payload, configs)
        if payload.id is None:
            profiles = (*configs.profiles, profile)
        else:
            profiles = tuple(profile if item.id == profile.id else item for item in configs.profiles)
        active_id = profile.id if payload.activate else configs.active_id
        status = _commit_model_configs(ModelConfigs(active_id, profiles))
        return {**status, "saved_id": profile.id}


@app.delete("/api/model-config")
def reset_model_config() -> dict[str, Any]:
    with _config_lock:
        configs = app.state.model_runtime.configs
        return _commit_model_configs(replace(configs, active_id=None))


@app.post("/api/model-config/{profile_id}/activate")
def activate_model_config(profile_id: str) -> dict[str, Any]:
    with _config_lock:
        configs = app.state.model_runtime.configs
        profile = _get_profile(configs, profile_id)
        if not profile.api_key:
            raise HTTPException(status_code=422, detail="请先为这个模型填写 API Key")
        return _commit_model_configs(replace(configs, active_id=profile.id))


@app.delete("/api/model-config/{profile_id}")
def delete_model_config(profile_id: str) -> dict[str, Any]:
    with _config_lock:
        configs = app.state.model_runtime.configs
        _get_profile(configs, profile_id)
        if profile_id == configs.active_id:
            raise HTTPException(status_code=409, detail="请先切换到其他模型，再删除此配置")
        profiles = tuple(profile for profile in configs.profiles if profile.id != profile_id)
        return _commit_model_configs(replace(configs, profiles=profiles))


@app.post("/api/model-config/test")
def test_model_config(payload: ModelConfigPayload) -> dict[str, Any]:
    profile = _resolve_payload(payload, app.state.model_runtime.configs)
    settings = apply_model_config(app.state.env_settings, profile)
    try:
        llm = build_chat_model(settings, connection_test=True)
        reply = call_llm(llm, "你是对话连通性测试助手。", "请只回复 OK。")
    except Exception as exc:
        logger.warning("模型连通性测试失败：%s", type(exc).__name__)
        status = getattr(exc, "status_code", None)
        detail = {
            401: "网关未接受此 API Key",
            403: "此 API Key 可能没有模型访问权限",
            404: "请检查网关地址或模型 ID",
            429: "网关返回限流或额度不足，请稍后再试",
        }.get(status, "请检查网关地址、模型 ID、请求参数和网络")
        return {"ok": False, "message": f"连接失败，{detail}。"}
    if not reply:
        return {"ok": False, "message": "网关已响应，但模型未返回文本。"}
    return {"ok": True, "message": "连接测试通过，模型已返回文本。"}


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
            path, file_id, display_name, app.state.env_settings, source_hash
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


def _check_draft_scope(file_id: str | None, runtime: ModelRuntime) -> None:
    if runtime.llm is None:
        raise HTTPException(status_code=503, detail="请先在「模型设置」页面配置语言模型")
    kb = app.state.kb
    if file_id and not kb.has_file(file_id):
        raise HTTPException(status_code=404, detail="所选资料已移除，请重新选择检索范围")
    if not kb.count():
        raise HTTPException(status_code=422, detail="资料库为空，请先上传并索引相关资料")


@app.post("/api/drafts/outline")
def draft_outline(req: OutlineRequest) -> dict[str, list[str]]:
    runtime = app.state.model_runtime
    _check_draft_scope(req.file_id, runtime)
    try:
        return {"sections": plan_outline(app.state.kb, runtime.llm, req)}
    except Exception as exc:
        logger.error("大纲生成失败：%s", type(exc).__name__)
        raise HTTPException(status_code=502, detail="大纲生成失败，请重试或手动填写大纲") from exc


def _section_runtime(req: SectionRequest) -> ModelRuntime:
    if req.section_index >= len(req.sections):
        raise HTTPException(status_code=422, detail="章节序号超出大纲范围")
    runtime = app.state.model_runtime
    _check_draft_scope(req.file_id, runtime)
    return runtime


def _model_error_reason(exc: Exception, *, context_limit: str) -> Optional[str]:
    if isinstance(exc, APITimeoutError):
        return "模型响应超时，可在「模型设置」中检查超时配置。"
    if isinstance(exc, APIConnectionError):
        return "无法连接模型网关，请检查网关地址、网络和代理配置。"
    if isinstance(exc, APIStatusError):
        if exc.status_code in (401, 403):
            return "模型网关拒绝访问，请检查 API Key 和模型权限。"
        if exc.status_code == 429:
            return "模型网关已限流或额度不足，请稍后重试。"
        if exc.code == "context_length_exceeded":
            return context_limit
        return f"模型网关返回 HTTP {exc.status_code}，请检查模型配置和网关日志。"
    return None


def _section_error(req: SectionRequest, request_id: str, stage: str, exc: Exception) -> str:
    logger.error(
        "request_id=%s stage=%s chapter=%d error=%s upstream_status=%s",
        request_id, stage, req.section_index + 1, type(exc).__name__,
        exc.status_code if isinstance(exc, APIStatusError) else None,
    )
    if stage == "section_retrieval":
        reason = "检索章节资料失败，请检查知识库和嵌入服务。"
    elif isinstance(exc, IncompleteSectionError):
        reason = "模型没有返回完整正文，请检查模型的输出限制后重试。"
    else:
        reason = _model_error_reason(
            exc, context_limit="章节输入超出模型的上下文限制，请缩小资料范围或调整章节。",
        ) or "章节生成异常，请根据请求编号查看服务日志。"
    return f"{reason} 请求编号 {request_id}"


@app.post("/api/drafts/section")
def draft_section(req: SectionRequest) -> dict[str, Any]:
    runtime = _section_runtime(req)
    try:
        return write_section(app.state.kb, runtime.llm, req)
    except Exception as exc:
        detail = _section_error(req, uuid4().hex, "section", exc)
        raise HTTPException(status_code=502, detail=detail) from exc


@app.post("/api/drafts/section/stream")
def draft_section_stream(req: SectionRequest) -> StreamingResponse:
    request_id = uuid4().hex
    try:
        runtime = _section_runtime(req)
        user, sources = prepare_section(app.state.kb, req)
    except HTTPException:
        raise
    except Exception as exc:
        detail = _section_error(req, request_id, "section_retrieval", exc)
        raise HTTPException(status_code=502, detail=detail) from exc

    logger.info(
        "request_id=%s stage=section_generation chapter=%d source_count=%d input_chars=%d",
        request_id, req.section_index + 1, len(sources), len(user),
    )

    async def events():
        try:
            async with aclosing(stream_section(runtime.llm, user, sources, req.section_index)) as stream:
                async for event in stream:
                    yield json.dumps(event, ensure_ascii=False) + "\n"
        except Exception as exc:
            detail = _section_error(req, request_id, "section_generation", exc)
            yield json.dumps({"type": "error", "detail": detail}, ensure_ascii=False) + "\n"

    return StreamingResponse(
        events(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "X-Request-ID": request_id},
    )


@app.post("/api/query")
def query(req: QueryRequest, response: Response) -> dict[str, Any]:
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="请输入问题")
    runtime = app.state.model_runtime
    if runtime.llm is None:
        raise HTTPException(
            status_code=503,
            detail="请先在「模型设置」页面配置网关地址、模型名称和 API Key",
        )
    request_id = uuid4().hex
    response.headers["X-Request-ID"] = request_id
    logger.info(
        "request_id=%s stage=query status=start use_knowledge_base=%s",
        request_id, req.use_knowledge_base,
    )
    file_id = req.file_id if req.use_knowledge_base else None
    try:
        if req.use_knowledge_base:
            result = runtime.graph.invoke({
                "request_id": request_id,
                "question": question,
                "history": req.history[-6:],
                "rewrite_count": 0,
                "top_k": req.top_k,
                "file_id": file_id,
            })
        else:
            result = {"answer": call_llm(
                runtime.llm,
                "你是通用聊天助手。根据对话回答用户的问题。优先使用用户的语言，遇到不确定的信息时如实说明。",
                question,
                history=req.history,
            )}
    except Exception as exc:
        reason = _model_error_reason(
            exc, context_limit="输入超出模型的上下文限制，请缩短问题或开启新对话。",
        )
        if reason is None:
            logger.exception("request_id=%s 问答失败", request_id)
            reason = "问答服务暂时不可用，请稍后重试。"
        else:
            logger.warning(
                "request_id=%s stage=query error=%s upstream_status=%s",
                request_id, type(exc).__name__,
                exc.status_code if isinstance(exc, APIStatusError) else None,
            )
        raise HTTPException(
            status_code=502, detail=f"{reason} 请求编号 {request_id}",
            headers={"X-Request-ID": request_id},
        ) from exc
    answer = result.get("answer", "")
    sources = result.get("sources", [])
    session: Optional[dict[str, Any]] = None
    try:
        session = _sessions().record_exchange(
            req.session_id, question, answer, sources, file_id,
            use_knowledge_base=req.use_knowledge_base,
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
