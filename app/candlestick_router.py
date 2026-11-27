"""FastAPI router for the candlestick mnemonic strategy."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from sqlalchemy.orm import Session

from app.candlestick_strategy import analyze_candlestick, backtest_candlestick
from app.db import get_db
from app.long_term_strategy import load_bars_from_csv
from app.models import Stock
from app.repository import load_bars

router = APIRouter(prefix="/api/candlestick", tags=["candlestick"])


@router.get("/analyze")
def analyze(
    symbol: str = Query(..., pattern=r"^\d{6}$"),
    initial_capital: float = Query(100_000, gt=0),
    risk_pct: float = Query(0.01, gt=0, le=0.1),
    atr_multiple: float = Query(2.0, gt=0, le=10),
    max_position_pct: float = Query(0.30, gt=0, le=1),
    db: Session = Depends(get_db),
):
    """K线形态口诀、六因子评分、信号与建议仓位。"""
    bars = load_bars(db, symbol)
    if bars.empty:
        raise HTTPException(status_code=404, detail=f"{symbol} 暂无本地日线，请先同步行情")
    try:
        result = analyze_candlestick(
            bars,
            symbol=symbol,
            initial_capital=initial_capital,
            risk_pct=risk_pct,
            atr_multiple=atr_multiple,
            max_position_pct=max_position_pct,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    stock = db.get(Stock, symbol)
    result["stock_name"] = stock.name if stock else None
    return result


@router.get("/backtest")
def backtest(
    symbol: str = Query(..., pattern=r"^\d{6}$"),
    initial_capital: float = Query(100_000, gt=0),
    entry_score: float = Query(70, ge=0, le=100),
    exit_score: float = Query(45, ge=0, le=100),
    risk_pct: float = Query(0.01, gt=0, le=0.1),
    atr_multiple: float = Query(2.0, gt=0, le=10),
    max_position_pct: float = Query(0.30, gt=0, le=1),
    cost_rate: float = Query(0.001, ge=0, le=0.1),
    db: Session = Depends(get_db),
):
    """用同一套口诀评分做简化回测。"""
    bars = load_bars(db, symbol)
    if bars.empty:
        raise HTTPException(status_code=404, detail=f"{symbol} 暂无本地日线，请先同步行情")
    try:
        return backtest_candlestick(
            bars,
            symbol=symbol,
            initial_capital=initial_capital,
            entry_score=entry_score,
            exit_score=exit_score,
            risk_pct=risk_pct,
            atr_multiple=atr_multiple,
            max_position_pct=max_position_pct,
            cost_rate=cost_rate,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/analyze-csv")
async def analyze_csv(
    request: Request,
    symbol: str | None = Query(None),
    initial_capital: float = Query(100_000, gt=0),
    risk_pct: float = Query(0.01, gt=0, le=0.1),
    atr_multiple: float = Query(2.0, gt=0, le=10),
    max_position_pct: float = Query(0.30, gt=0, le=1),
):
    """用原始 CSV 请求体分析（支持中英文 OHLCV 表头）。"""
    content = await request.body()
    if not content:
        raise HTTPException(status_code=400, detail="CSV 内容为空")
    try:
        bars = load_bars_from_csv(content)
        return analyze_candlestick(
            bars,
            symbol=symbol,
            initial_capital=initial_capital,
            risk_pct=risk_pct,
            atr_multiple=atr_multiple,
            max_position_pct=max_position_pct,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
