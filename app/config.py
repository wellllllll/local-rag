"""全局配置：所有可调整项都通过环境变量注入。"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
ENV_FILE = Path(os.getenv("ENV_FILE", str(BASE_DIR / ".env")))

# 挂载的 .env 文件在每次启动时读取；已显式传入的环境变量优先。
if ENV_FILE.is_file():
    for _line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        _line = _line.strip()
        if not _line or _line.startswith("#") or "=" not in _line:
            continue
        _key, _value = _line.split("=", 1)
        _key, _value = _key.strip(), _value.strip().strip("\"'")
        if _key and _key not in os.environ:
            os.environ[_key] = _value

DATA_DIR = Path(os.getenv("DATA_DIR", str(BASE_DIR / "data"))).resolve()
UPLOAD_DIR = DATA_DIR / "uploads"
CHROMA_DIR = DATA_DIR / "chroma"

for _d in (UPLOAD_DIR, CHROMA_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def _get(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def _get_int(name: str, default: int) -> int:
    try:
        return int(_get(name, str(default)))
    except ValueError:
        return default


def _get_float(name: str, default: float) -> float:
    try:
        return float(_get(name, str(default)))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    llm_base_url: str
    llm_api_key: str
    llm_model: str
    embedding_provider: str
    embedding_model: str
    embedding_base_url: str
    embedding_api_key: str
    top_k: int
    score_threshold: float
    max_rewrites: int
    chunk_size: int
    chunk_overlap: int
    request_timeout: float
    app_port: int

    @property
    def llm_ready(self) -> bool:
        return bool(self.llm_base_url and self.llm_api_key and self.llm_model)


def load_settings() -> Settings:
    base = _get("LLM_BASE_URL")
    if base and not base.endswith("/"):
        base += "/"
    emb_base = _get("EMBEDDING_BASE_URL") or base
    if emb_base and not emb_base.endswith("/"):
        emb_base += "/"

    return Settings(
        llm_base_url=base,
        llm_api_key=_get("LLM_API_KEY"),
        llm_model=_get("LLM_MODEL"),
        embedding_provider=_get("EMBEDDING_PROVIDER", "auto").lower(),
        embedding_model=_get("EMBEDDING_MODEL", "text-embedding-v3"),
        embedding_base_url=emb_base,
        embedding_api_key=_get("EMBEDDING_API_KEY") or _get("LLM_API_KEY"),
        top_k=_get_int("TOP_K", 4),
        score_threshold=_get_float("SCORE_THRESHOLD", 0.0),
        max_rewrites=_get_int("MAX_REWRITES", 2),
        chunk_size=_get_int("CHUNK_SIZE", 500),
        chunk_overlap=_get_int("CHUNK_OVERLAP", 80),
        request_timeout=_get_float("REQUEST_TIMEOUT", 60.0),
        app_port=_get_int("APP_PORT", 8000),
    )
