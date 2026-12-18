"""FastAPI router for the right-side breakout pullback strategy."""

from __future__ import annotations

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.db import get_db
from app.models import Stock
from app.repository import get_stocks, load_bars
from app.right_side_strategy import analyze_right_side, backtest_right_side
from app.right_side_volume_pullback import (
    prepare_daily_data,
    screen_volume_pullback_candidates,
)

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


@router.get("/portfolio-screen")
def portfolio_screen(
    db: Session = Depends(get_db),
):
    """Find confirmed buy signals for enabled stocks using only local daily bars."""
    stock_pool = get_stocks(db)
    if not stock_pool:
        raise HTTPException(status_code=404, detail="本地股票池没有启用的股票")

    stock_data = []
    latest_dates = []
    for stock in stock_pool:
        bars = load_bars(db, stock.symbol)
        if bars.empty:
            stock_data.append((stock, None, "本地没有日线数据"))
            continue
        bars = bars.copy()
        bars["date"] = pd.to_datetime(bars["trade_date"], errors="coerce")
        if bars["date"].isna().any():
            stock_data.append((stock, None, "本地日线日期无效"))
            continue
        latest_dates.append(bars["date"].max())
        stock_data.append((stock, bars, None))

    if not latest_dates:
        raise HTTPException(status_code=404, detail="本地股票池没有可用日线数据")
    as_of_date = max(latest_dates)
    frames = []
    excluded_stocks = []
    stock_names = {}
    for stock, bars, initial_exclusion in stock_data:
        if initial_exclusion:
            excluded_stocks.append({
                "code": stock.symbol,
                "name": stock.name,
                "reason": initial_exclusion,
            })
            continue
        if bars["date"].max() != as_of_date:
            excluded_stocks.append({
                "code": stock.symbol,
                "name": stock.name,
                "reason": "最新本地日线早于股票池最新数据日",
            })
            continue
        if len(bars) < 62:
            excluded_stocks.append({
                "code": stock.symbol,
                "name": stock.name,
                "reason": "本地有效日线少于62个交易日",
            })
            continue
        if bars["turnover_rate"].isna().any():
            excluded_stocks.append({
                "code": stock.symbol,
                "name": stock.name,
                "reason": "本地历史换手率缺失",
            })
            continue

        frame = bars.assign(code=stock.symbol)[
            ["date", "code", "open", "high", "low", "close", "volume", "turnover_rate"]
        ]
        try:
            prepare_daily_data(frame, allow_missing_universe_fields=True)
        except ValueError as exc:
            excluded_stocks.append({
                "code": stock.symbol,
                "name": stock.name,
                "reason": str(exc),
            })
            continue
        frames.append(frame)
        stock_names[stock.symbol] = stock.name

    candidates = []
    buyable_count = 0
    watch_count = 0
    if frames:
        try:
            screen_result = screen_volume_pullback_candidates(
                pd.concat(frames, ignore_index=True)
            )
            candidates = screen_result["candidates"]
            buyable_count = screen_result["buyable_count"]
            watch_count = screen_result["watch_count"]
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    for candidate in candidates:
        candidate["stock_name"] = stock_names.get(candidate["code"])
        candidate["start_return_pct"] = round(candidate["start_return_pct"] * 100, 2)
        candidate["start_volume_ratio"] = round(candidate["start_volume_ratio"], 2)
        candidate["volume_ratio"] = round(candidate["volume_ratio"], 2)
        candidate["turnover_rate"] = round(candidate["turnover_rate"], 2)
        candidate["pullback_pct"] = round(candidate["pullback_pct"], 2)
        candidate["close"] = round(candidate["close"], 3)
        candidate["strength"] = round(candidate["strength"], 3)

    return {
        "data_source": "本地股票池与本地日线",
        "as_of_date": as_of_date.date().isoformat(),
        "stock_pool_count": len(stock_pool),
        "scanned_count": len(frames),
        "candidate_count": len(candidates),
        "buyable_count": buyable_count,
        "watch_count": watch_count,
        "excluded_stocks": excluded_stocks,
        "candidates": candidates,
    }
