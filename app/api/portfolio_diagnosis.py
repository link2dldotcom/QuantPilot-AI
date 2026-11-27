from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.agents.portfolio_diagnosis import diagnose_portfolio
from app.db import get_db

router = APIRouter(prefix="/api/portfolio-diagnosis", tags=["portfolio-diagnosis"])


class PortfolioDiagnosisRequest(BaseModel):
    include_llm: bool = True
    question: str | None = Field(default=None, max_length=1000)
    provider: str | None = Field(default=None, pattern="^(auto|ollama|glm)$")


@router.post("")
def run_portfolio_diagnosis(
    payload: PortfolioDiagnosisRequest,
    db: Session = Depends(get_db),
):
    try:
        return diagnose_portfolio(
            db,
            include_llm=payload.include_llm,
            question=payload.question,
            provider=payload.provider,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Portfolio diagnosis failed: {exc}",
        ) from exc
