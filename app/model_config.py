"""持久化独立的问答模型配置，保留启动环境中的默认模型。"""
from __future__ import annotations

import json
import logging
import os
import tempfile
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Optional
from urllib.parse import urlsplit
from uuid import uuid4

from .config import DATA_DIR, Settings, normalize_base_url

logger = logging.getLogger("rag.model_config")
MODEL_CONFIG_FILE = DATA_DIR / "model_config.json"


@dataclass(frozen=True)
class ModelConfig:
    id: str
    base_url: str
    model: str
    api_key: str = field(repr=False)
    label: str = ""
    temperature: Optional[float] = None
    timeout: Optional[float] = None


@dataclass(frozen=True)
class ModelConfigs:
    active_id: Optional[str] = None
    profiles: tuple[ModelConfig, ...] = ()

    def find(self, profile_id: Optional[str]) -> Optional[ModelConfig]:
        return next((profile for profile in self.profiles if profile.id == profile_id), None)


def load_model_configs(path: Path = MODEL_CONFIG_FILE) -> ModelConfigs:
    if not path.is_file():
        return ModelConfigs()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if "profiles" not in data:
            # 旧页面只保存一条模型配置。保留其密钥和原温度，首次修改时写入新格式。
            legacy = ModelConfig(
                id="legacy",
                base_url=normalize_base_url(data["base_url"]),
                model=data["model"],
                api_key=data["api_key"],
                temperature=0.2,
            )
            return ModelConfigs(legacy.id, (legacy,))
        profiles = tuple(ModelConfig(**item) for item in data["profiles"])
        configs = ModelConfigs(data["active_id"], profiles)
        if configs.active_id is not None and not configs.find(configs.active_id):
            raise ValueError("Missing active model")
        return configs
    except (OSError, ValueError, TypeError, KeyError):
        logger.warning("读取页面模型配置失败，改用环境配置")
        return ModelConfigs()


def save_model_configs(configs: ModelConfigs, path: Path = MODEL_CONFIG_FILE) -> None:
    """使用同目录临时文件和原子替换保存配置。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".model_config-", suffix=".json", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(asdict(configs), handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except Exception:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def build_model_config(
    base_url: str, model: str, api_key: str, label: str,
    temperature: Optional[float], timeout: Optional[float],
    existing: Optional[ModelConfig] = None,
) -> ModelConfig:
    base_url = normalize_base_url(base_url)
    try:
        base = urlsplit(base_url)
        port = base.port
    except ValueError:
        raise ValueError("请输入有效的 HTTP 或 HTTPS 网关基地址") from None
    if (
        base.scheme not in {"https", "http"} or not base.hostname
        or base.username is not None or base.password is not None
        or "?" in base_url or "#" in base_url or port == 0
        or any(char.isspace() for char in base_url)
        or "\\" in base_url
    ):
        raise ValueError("请输入有效的 HTTP 或 HTTPS 网关基地址")
    if base.path.rstrip("/").endswith("/chat/completions"):
        raise ValueError("请输入网关基地址，去掉末尾的 /chat/completions")
    model = model.strip()
    if not model:
        raise ValueError("请填写模型 ID")
    api_key = api_key.strip()
    if not api_key and existing and (base_url, model) == (existing.base_url, existing.model):
        api_key = existing.api_key
    if not api_key:
        raise ValueError("新增模型、修改模型 ID 或切换网关时，请填写对应的 API Key")
    return ModelConfig(
        id=existing.id if existing else uuid4().hex,
        base_url=base_url,
        model=model,
        api_key=api_key,
        label=label.strip(),
        temperature=temperature,
        timeout=timeout,
    )


def apply_model_config(settings: Settings, config: Optional[ModelConfig]) -> Settings:
    if config is None:
        return settings
    return replace(
        settings,
        llm_base_url=config.base_url,
        llm_api_key=config.api_key,
        llm_model=config.model,
        llm_temperature=config.temperature,
        llm_retrieval_temperature=0 if config.id == "legacy" and config.temperature == 0.2 else config.temperature,
        request_timeout=config.timeout if config.timeout is not None else settings.request_timeout,
    )


def describe_model_configs(settings: Settings, configs: ModelConfigs, env: Settings) -> dict:
    return {
        "active_id": configs.active_id,
        "base_url": settings.llm_base_url,
        "model": settings.llm_model,
        "api_key_set": bool(settings.llm_api_key),
        "source": "page" if configs.active_id else "env",
        "ready": settings.llm_ready,
        "environment": {"model": env.llm_model, "base_url": env.llm_base_url, "ready": env.llm_ready},
        "profiles": [
            {
                "id": profile.id, "label": profile.label, "base_url": profile.base_url,
                "model": profile.model, "api_key_set": bool(profile.api_key),
                "temperature": profile.temperature, "timeout": profile.timeout,
            }
            for profile in configs.profiles
        ],
    }
