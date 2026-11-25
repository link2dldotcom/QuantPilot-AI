"""FastAPI router for the medium/long-term trend strategy."""

from __future__ import annotations

from datetime import date, timedelta

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from sqlalchemy.orm import Session

from app.data_provider import fetch_index_daily_bars
from app.db import get_db
from app.long_term_strategy import (
    analyze_long_term,
    backtest_long_term,
    load_bars_from_csv,
)
from app.repository import load_bars

router = APIRouter(prefix="/api/long-term", tags=["long-term"])

SUPPORTED_INDICES = (
    {"code": "000001", "name": "上证综指"},
    {"code": "399001", "name": "深证成指"},
    {"code": "399006", "name": "创业板指"},
    {"code": "000300", "name": "沪深300"},
    {"code": "000016", "name": "上证50"},
    {"code": "000905", "name": "中证500"},
    {"code": "000852", "name": "中证1000"},
    {"code": "000688", "name": "科创50"},
)
INDEX_HISTORY_YEARS = 5
_INDEX_SPECS = {item["code"]: item for item in SUPPORTED_INDICES}


def _resolve_index(code: str) -> dict:
    spec = _INDEX_SPECS.get(code)
    if spec is None:
        raise HTTPException(status_code=400, detail=f"暂不支持该指数：{code}")
    return spec


def _load_index_bars(code: str):
    start = (date.today() - timedelta(days=365 * INDEX_HISTORY_YEARS)).strftime(
        "%Y%m%d"
    )
    try:
        return fetch_index_daily_bars(code, start_date=start)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"指数行情获取失败：{exc}") from exc


def _with_index_meta(result: dict, spec: dict, bars) -> dict:
    result["instrument_type"] = "index"
    result["instrument_name"] = spec["name"]
    result["data_source"] = bars.attrs.get("data_source")
    result["data_source_warning"] = bars.attrs.get("data_source_warning")
    return result


@router.get("/indices")
def index_options():
    """List the major A-share indices supported by the long-term strategy."""
    return {"indices": [dict(item) for item in SUPPORTED_INDICES]}


@router.get("/analyze-index")
def analyze_index(
    code: str = Query(..., pattern=r"^\d{6}$"),
    initial_capital: float = Query(100_000, gt=0),
    risk_pct: float = Query(0.01, gt=0, le=0.1),
    atr_multiple: float = Query(2.0, gt=0, le=10),
    max_position_pct: float = Query(0.30, gt=0, le=1),
):
    """Run the medium/long-term strategy on a major A-share index."""
    spec = _resolve_index(code)
    bars = _load_index_bars(code)
    try:
        result = analyze_long_term(
            bars,
            symbol=code,
            initial_capital=initial_capital,
            risk_pct=risk_pct,
            atr_multiple=atr_multiple,
            max_position_pct=max_position_pct,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _with_index_meta(result, spec, bars)


@router.get("/backtest-index")
def backtest_index(
    code: str = Query(..., pattern=r"^\d{6}$"),
    initial_capital: float = Query(100_000, gt=0),
    entry_score: float = Query(70, ge=0, le=100),
    exit_score: float = Query(45, ge=0, le=100),
    risk_pct: float = Query(0.01, gt=0, le=0.1),
    atr_multiple: float = Query(2.0, gt=0, le=10),
    max_position_pct: float = Query(0.30, gt=0, le=1),
    cost_rate: float = Query(0.001, ge=0, le=0.1),
):
    """Run the simplified long-term backtest on a major A-share index."""
    spec = _resolve_index(code)
    bars = _load_index_bars(code)
    try:
        result = backtest_long_term(
            bars,
            symbol=code,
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
    result["instrument_type"] = "index"
    result["instrument_name"] = spec["name"]
    result["data_source"] = bars.attrs.get("data_source")
    result["data_source_warning"] = bars.attrs.get("data_source_warning")
    return result


@router.get("/analyze")
def analyze(
    symbol: str = Query(..., pattern=r"^\d{6}$"),
    initial_capital: float = Query(100_000, gt=0),
    risk_pct: float = Query(0.01, gt=0, le=0.1),
    atr_multiple: float = Query(2.0, gt=0, le=10),
    max_position_pct: float = Query(0.30, gt=0, le=1),
    db: Session = Depends(get_db),
):
    """Multi-timeframe trend, pivots, patterns, score, signal and position."""
    bars = load_bars(db, symbol)
    if bars.empty:
        raise HTTPException(status_code=404, detail=f"{symbol} 暂无本地日线，请先同步行情")
    try:
        return analyze_long_term(
            bars,
            symbol=symbol,
            initial_capital=initial_capital,
            risk_pct=risk_pct,
            atr_multiple=atr_multiple,
            max_position_pct=max_position_pct,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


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
    """Simplified long-term backtest using the same signals."""
    bars = load_bars(db, symbol)
    if bars.empty:
        raise HTTPException(status_code=404, detail=f"{symbol} 暂无本地日线，请先同步行情")
    try:
        return backtest_long_term(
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
    """Analyse a raw CSV request body (English or Chinese OHLCV headers)."""
    content = await request.body()
    if not content:
        raise HTTPException(status_code=400, detail="CSV 内容为空")
    try:
        bars = load_bars_from_csv(content)
        return analyze_long_term(
            bars,
            symbol=symbol,
            initial_capital=initial_capital,
            risk_pct=risk_pct,
            atr_multiple=atr_multiple,
            max_position_pct=max_position_pct,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
