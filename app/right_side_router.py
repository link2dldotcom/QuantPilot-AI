"""FastAPI router for the right-side breakout pullback strategy."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.db import get_db
from app.models import Stock
from app.repository import load_bars
from app.right_side_strategy import analyze_right_side, backtest_right_side

router = APIRouter(prefix="/api/right-side", tags=["right-side"])


@router.get("/analyze")
def analyze(
    symbol: str = Query(..., pattern=r"^\d{6}$"),
    initial_capital: float = Query(100_000, gt=0),
    stop_loss_pct: float = Query(0.065, ge=0.05, le=0.08),
    vol_expand_ratio: float = Query(1.5, gt=0, le=10),
    vol_shrink_ratio: float = Query(0.6, gt=0, le=1),
    position_pct: float = Query(0.30, gt=0, le=1),
    cost_rate: float = Query(0.001, ge=0, le=0.1),
    db: Session = Depends(get_db),
):
    """右侧突破后缩量回踩（第二买点）状态、条件检查与建仓计划。"""
    bars = load_bars(db, symbol)
    if bars.empty:
        raise HTTPException(status_code=404, detail=f"{symbol} 暂无本地日线，请先同步行情")
    try:
        result = analyze_right_side(
            bars,
            symbol=symbol,
            initial_capital=initial_capital,
            stop_loss_pct=stop_loss_pct,
            vol_expand_ratio=vol_expand_ratio,
            vol_shrink_ratio=vol_shrink_ratio,
            position_pct=position_pct,
            cost_rate=cost_rate,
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
    stop_loss_pct: float = Query(0.065, ge=0.05, le=0.08),
    vol_expand_ratio: float = Query(1.5, gt=0, le=10),
    vol_shrink_ratio: float = Query(0.6, gt=0, le=1),
    position_pct: float = Query(0.30, gt=0, le=1),
    cost_rate: float = Query(0.001, ge=0, le=0.1),
    db: Session = Depends(get_db),
):
    """按右侧交易状态机回测：总收益、回撤、胜率、逐笔交易与资金曲线。"""
    bars = load_bars(db, symbol)
    if bars.empty:
        raise HTTPException(status_code=404, detail=f"{symbol} 暂无本地日线，请先同步行情")
    try:
        return backtest_right_side(
            bars,
            symbol=symbol,
            initial_capital=initial_capital,
            stop_loss_pct=stop_loss_pct,
            vol_expand_ratio=vol_expand_ratio,
            vol_shrink_ratio=vol_shrink_ratio,
            position_pct=position_pct,
            cost_rate=cost_rate,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
