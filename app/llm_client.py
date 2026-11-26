"""Minimal LLM client supporting local Ollama and an OpenAI-compatible API."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any

from app.config import settings

OLLAMA_PROVIDER = "ollama"
GLM_PROVIDER = "glm"

PROVIDER_LABELS = {
    OLLAMA_PROVIDER: "本地 Ollama",
    GLM_PROVIDER: "智谱 GLM-4-Flash",
}


class LLMUnavailableError(RuntimeError):
    """Raised when no configured LLM provider can answer."""


def _post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout: float,
) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"无法连接服务：{exc.reason}") from exc
    except TimeoutError as exc:
        raise RuntimeError("请求超时") from exc


# Ollama 调用已按需求停用，统一改用 Qwen3 API。
# def _ensure_reachable(base_url: str, timeout: float = 2.0) -> None:
#     parsed = urlparse(base_url)
#     host = parsed.hostname or "localhost"
#     port = parsed.port or (443 if parsed.scheme == "https" else 80)
#     try:
#         with socket.create_connection((host, port), timeout=timeout):
#             return
#     except OSError as exc:
#         raise RuntimeError(f"无法连接 {base_url}：{exc}") from exc
#
#
# def _chat_ollama(messages: list[dict[str, str]], temperature: float) -> dict[str, Any]:
#     base_url = settings.ollama_base_url.rstrip("/")
#     _ensure_reachable(base_url)
#     payload = {
#         "model": settings.ollama_model,
#         "messages": messages,
#         "stream": False,
#         "options": {"temperature": temperature},
#     }
#     data = _post_json(
#         f"{base_url}/api/chat", payload, {}, settings.llm_timeout_seconds
#     )
#     content = ((data.get("message") or {}).get("content") or "").strip()
#     if not content:
#         raise RuntimeError("Ollama 返回内容为空")
#     return {
#         "provider": OLLAMA_PROVIDER,
#         "provider_label": PROVIDER_LABELS[OLLAMA_PROVIDER],
#         "model": settings.ollama_model,
#         "content": content,
#     }


def _chat_glm(messages: list[dict[str, str]], temperature: float) -> dict[str, Any]:
    api_key = (settings.glm_api_key or "").strip()
    if not api_key:
        raise RuntimeError("未配置 GLM_API_KEY，请在 .env 中填入智谱 API Key")
    base_url = settings.glm_base_url.rstrip("/")
    payload = {
        "model": settings.glm_model,
        "messages": messages,
        "temperature": temperature,
        "stream": False,
    }
    data = _post_json(
        f"{base_url}/chat/completions",
        payload,
        {"Authorization": f"Bearer {api_key}"},
        settings.llm_timeout_seconds,
    )
    choices = data.get("choices") or []
    content = ""
    if choices:
        content = ((choices[0].get("message") or {}).get("content") or "").strip()
    if not content:
        raise RuntimeError("智谱接口返回内容为空")
    return {
        "provider": GLM_PROVIDER,
        "provider_label": PROVIDER_LABELS[GLM_PROVIDER],
        "model": settings.glm_model,
        "content": content,
    }


def ollama_status() -> dict[str, Any]:
    """Ollama 调用已按需求停用。"""
    return {
        "available": False,
        "disabled": True,
        "note": "Ollama 调用已停用，当前使用智谱 GLM-4-Flash",
    }


def chat(
    messages: list[dict[str, str]],
    *,
    provider: str | None = None,
    temperature: float = 0.3,
) -> dict[str, Any]:
    """统一使用智谱 GLM-4-Flash；provider 参数保留兼容。"""
    del provider
    try:
        return _chat_glm(messages, temperature)
    except Exception as exc:
        raise LLMUnavailableError(f"智谱 GLM 调用失败：{exc}") from exc
