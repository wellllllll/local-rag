"""全局配置：所有可调整项都通过环境变量注入。"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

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
QUARANTINE_DIR = DATA_DIR / "quarantine"

for _d in (UPLOAD_DIR, CHROMA_DIR, QUARANTINE_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def normalize_base_url(value: str) -> str:
    """统一网关地址格式，OpenAI 兼容客户端会在其后拼接 /chat/completions。"""
    base = (value or "").strip()
    return base + "/" if base and not base.endswith("/") else base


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


def _get_bool(name: str, default: bool) -> bool:
    value = _get(name, "").casefold()
    if not value:
        return default
    return value in {"1", "true", "yes", "on"}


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
    clean_normalize: bool
    clean_structure: bool
    clean_metadata: bool
    clean_quality_gate: bool
    clean_min_chars: int
    clean_max_chunk_factor: float
    clean_min_info_ratio: float
    clean_quarantine: bool
    clean_dedup_exact: bool
    clean_redact: bool
    clean_redact_private_ip: bool
    clean_redact_secrets: bool
    clean_incremental: bool
    clean_dedup_near: bool
    clean_simhash_distance: int
    clean_jaccard_threshold: float
    clean_ocr_enabled: bool
    clean_ocr_lang: str

    llm_temperature: Optional[float] = 0.2
    llm_retrieval_temperature: Optional[float] = 0

    @property
    def llm_ready(self) -> bool:
        return bool(self.llm_base_url and self.llm_api_key and self.llm_model)


def load_settings() -> Settings:
    base = normalize_base_url(_get("LLM_BASE_URL"))
    emb_base = normalize_base_url(_get("EMBEDDING_BASE_URL") or base)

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
        clean_normalize=_get_bool("CLEAN_NORMALIZE", True),
        clean_structure=_get_bool("CLEAN_STRUCTURE", True),
        clean_metadata=_get_bool("CLEAN_METADATA", True),
        clean_quality_gate=_get_bool("CLEAN_QUALITY_GATE", True),
        clean_min_chars=_get_int("CLEAN_MIN_CHARS", 40),
        clean_max_chunk_factor=_get_float("CLEAN_MAX_CHUNK_FACTOR", 1.5),
        clean_min_info_ratio=_get_float("CLEAN_MIN_INFO_RATIO", 0.35),
        clean_quarantine=_get_bool("CLEAN_QUARANTINE", True),
        clean_dedup_exact=_get_bool("CLEAN_DEDUP_EXACT", True),
        clean_redact=_get_bool("CLEAN_REDACT", False),
        clean_redact_private_ip=_get_bool("CLEAN_REDACT_PRIVATE_IP", True),
        clean_redact_secrets=_get_bool("CLEAN_REDACT_SECRETS", True),
        clean_incremental=_get_bool("CLEAN_INCREMENTAL", True),
        clean_dedup_near=_get_bool("CLEAN_DEDUP_NEAR", True),
        clean_simhash_distance=_get_int("CLEAN_SIMHASH_DISTANCE", 3),
        clean_jaccard_threshold=_get_float("CLEAN_JACCARD_THRESHOLD", 0.90),
        clean_ocr_enabled=_get_bool("CLEAN_OCR_ENABLED", False),
        clean_ocr_lang=_get("CLEAN_OCR_LANG", "chi_sim+eng"),
    )
