"""FastAPI router for the left-side oversold reversion strategy."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.db import get_db
from app.left_side_strategy import analyze_left_side, backtest_left_side
from app.models import Stock
from app.repository import load_bars

router = APIRouter(prefix="/api/left-side", tags=["left-side"])


@router.get("/analyze")
def analyze(
    symbol: str = Query(..., pattern=r"^\d{6}$"),
    initial_capital: float = Query(100_000, gt=0),
    bias_threshold: float = Query(-0.08, ge=-0.20, le=-0.02),
    rsi_oversold: float = Query(20, ge=5, le=40),
    add_drop_pct: float = Query(0.06, ge=0.02, le=0.15),
    final_drop_pct: float = Query(0.07, ge=0.02, le=0.15),
    max_loss_pct: float = Query(0.08, ge=0.03, le=0.15),
    max_hold_days: int = Query(60, ge=20, le=120),
    position_pct: float = Query(0.30, gt=0, le=1),
    cost_rate: float = Query(0.001, ge=0, le=0.1),
    entry_mode: str = Query("combined", pattern="^(combined|boll|bias)$"),
    db: Session = Depends(get_db),
):
    """左侧超跌共振状态、条件检查与金字塔建仓计划。"""
    bars = load_bars(db, symbol)
    if bars.empty:
        raise HTTPException(status_code=404, detail=f"{symbol} 暂无本地日线，请先同步行情")
    try:
        result = analyze_left_side(
            bars,
            symbol=symbol,
            initial_capital=initial_capital,
            bias_threshold=bias_threshold,
            rsi_oversold=rsi_oversold,
            add_drop_pct=add_drop_pct,
            final_drop_pct=final_drop_pct,
            max_loss_pct=max_loss_pct,
            max_hold_days=max_hold_days,
            position_pct=position_pct,
            cost_rate=cost_rate,
            entry_mode=entry_mode,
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
    bias_threshold: float = Query(-0.08, ge=-0.20, le=-0.02),
    rsi_oversold: float = Query(20, ge=5, le=40),
    add_drop_pct: float = Query(0.06, ge=0.02, le=0.15),
    final_drop_pct: float = Query(0.07, ge=0.02, le=0.15),
    max_loss_pct: float = Query(0.08, ge=0.03, le=0.15),
    max_hold_days: int = Query(60, ge=20, le=120),
    position_pct: float = Query(0.30, gt=0, le=1),
    cost_rate: float = Query(0.001, ge=0, le=0.1),
    entry_mode: str = Query("combined", pattern="^(combined|boll|bias)$"),
    db: Session = Depends(get_db),
):
    """按左侧交易状态机回测：总收益、回撤、胜率、逐笔交易与资金曲线。"""
    bars = load_bars(db, symbol)
    if bars.empty:
        raise HTTPException(status_code=404, detail=f"{symbol} 暂无本地日线，请先同步行情")
    try:
        return backtest_left_side(
            bars,
            symbol=symbol,
            initial_capital=initial_capital,
            bias_threshold=bias_threshold,
            rsi_oversold=rsi_oversold,
            add_drop_pct=add_drop_pct,
            final_drop_pct=final_drop_pct,
            max_loss_pct=max_loss_pct,
            max_hold_days=max_hold_days,
            position_pct=position_pct,
            cost_rate=cost_rate,
            entry_mode=entry_mode,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
