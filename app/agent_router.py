from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.config import settings
from app.db import get_db
from app.llm_client import LLMUnavailableError
from app.stock_agent import analyze_stock_with_llm

router = APIRouter(prefix="/api/stock-agent", tags=["stock-agent"])


class StockAgentRequest(BaseModel):
    symbol: str = Field(pattern=r"^\d{6}$")
    question: str | None = Field(default=None, max_length=1000)
    provider: str | None = Field(default=None, pattern="^(auto|ollama|glm)$")


@router.get("/status")
def agent_status():
    """Report the configured LLM provider (Ollama is disabled)."""
    return {
        "default_provider": settings.llm_provider,
        "ollama": {
            "available": False,
            "disabled": True,
            "note": "Ollama 调用已停用，当前使用智谱 GLM-4-Flash",
        },
        "glm": {
            "base_url": settings.glm_base_url,
            "model": settings.glm_model,
            "configured": bool((settings.glm_api_key or "").strip()),
        },
    }


@router.post("/analyze")
def analyze_stock(
    payload: StockAgentRequest,
    db: Session = Depends(get_db),
):
    try:
        return analyze_stock_with_llm(
            db,
            payload.symbol,
            question=payload.question,
            provider=payload.provider,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except LLMUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"AI 分析失败：{exc}") from exc
