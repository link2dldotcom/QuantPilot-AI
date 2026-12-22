"""FastAPI routes for BIAS analysis and single-symbol research backtests."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.bias_strategy import analyze_bias, backtest_bias
from app.db import get_db
from app.models import Stock
from app.repository import load_bars

router = APIRouter(prefix="/api/bias", tags=["bias"])


@router.get("/analyze")
def analyze(
    symbol: str = Query(..., pattern=r"^\d{6}$"),
    bias_period: int = Query(6),
    db: Session = Depends(get_db),
):
    """Return separate BIAS signal states, factor score, and risk checks."""
    bars = load_bars(db, symbol)
    if bars.empty:
        raise HTTPException(status_code=404, detail=f"{symbol} 暂无本地日线，请先同步行情")
    try:
        result = analyze_bias(bars, symbol=symbol, bias_period=bias_period)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    stock = db.get(Stock, symbol)
    result["stock_name"] = stock.name if stock else None
    return result


@router.get("/backtest")
def backtest(
    symbol: str = Query(..., pattern=r"^\d{6}$"),
    signal_type: str = Query("BIAS_PULLBACK"),
    bias_period: int = Query(6),
    initial_capital: float = Query(100_000, gt=0),
    stop_loss_pct: float = Query(0.08, gt=0, le=0.2),
    exit_rule: str = Query("bias_target", pattern="^(bias_target|ma20_break)$"),
    exit_bias_threshold: float = Query(5, ge=0, le=20),
    cost_rate: float = Query(0.001, ge=0, le=0.1),
    db: Session = Depends(get_db),
):
    """Backtest one BIAS signal with explicit, configurable execution assumptions."""
    bars = load_bars(db, symbol)
    if bars.empty:
        raise HTTPException(status_code=404, detail=f"{symbol} 暂无本地日线，请先同步行情")
    try:
        result = backtest_bias(
            bars,
            symbol=symbol,
            signal_type=signal_type,
            bias_period=bias_period,
            initial_capital=initial_capital,
            stop_loss_pct=stop_loss_pct,
            exit_rule=exit_rule,
            exit_bias_threshold=exit_bias_threshold,
            cost_rate=cost_rate,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return result
