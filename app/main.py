from pathlib import Path
from urllib.parse import quote
from fastapi import FastAPI, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy.orm import Session
from sqlalchemy import select
from app.config import settings
from app.data_provider import fetch_stock_name_with_fallback, latest_completed_daily_end_date
from app.db import init_db, get_db
from app.models import Stock
from app.market_filter import BENCHMARK_INDEX_CODE
from app.schemas import (
    StockCreate,
    StockOut,
    BacktestOut,
    BacktestRecommendationOut,
    IndustryRotationReviewOut,
)
from app.backtest import ENTRY_SCORE, EXIT_SCORE
from app.long_term_router import router as long_term_router
from app.candlestick_router import router as candlestick_router
from app.bias_router import router as bias_router
from app.right_side_router import router as right_side_router
from app.left_side_router import router as left_side_router
from app.agent_router import router as stock_agent_router
from app.api.portfolio_diagnosis import router as portfolio_diagnosis_router
from app.exports import (
    create_backtest_filename,
    create_backtest_workbook,
    create_industry_rotation_filename,
    create_industry_rotation_workbook,
)
from app.repository import upsert_stock, get_stocks
from app.services import (
    industry_rotation_review as get_industry_rotation_review,
    market_review_report as get_market_review_report,
    board_top_stocks as get_board_top_stocks,
    industry_board_options as get_industry_board_options,
    scan_universe,
    sync_symbol,
    sync_market_index,
    analyze_ashare_mtf_symbol,
    backtest_symbol,
    recommend_backtest_symbol,
    screen_strategy_pool,
)


app = FastAPI(title=settings.app_name, version="1.0.0", description="Personal A-share quantitative research API")
app.include_router(long_term_router)
app.include_router(candlestick_router)
app.include_router(bias_router)
app.include_router(right_side_router)
app.include_router(left_side_router)
app.include_router(stock_agent_router)
app.include_router(portfolio_diagnosis_router)


@app.on_event("startup")
def startup():
    init_db()


@app.get("/health")
def health():
    return {"status": "ok", "app": settings.app_name}


@app.get("/api/stocks", response_model=list[StockOut])
def list_stocks(db: Session = Depends(get_db)):
    return get_stocks(db)


@app.get("/api/stocks/name")
def lookup_stock_name(
    symbol: str = Query(..., pattern=r"^\d{6}$"),
    db: Session = Depends(get_db),
):
    """按代码查询股票简称，供添加股票时自动填充名称。"""
    stock = db.get(Stock, symbol)
    if stock is not None and stock.name:
        return {"symbol": symbol, "name": stock.name}
    try:
        name = fetch_stock_name_with_fallback(symbol)
    except Exception as exc:  # noqa: BLE001 - 第三方接口异常统一提示
        raise HTTPException(status_code=502, detail=f"股票名称获取失败：{exc}") from exc
    if not name:
        raise HTTPException(status_code=404, detail=f"{symbol} 未查询到股票名称")
    return {"symbol": symbol, "name": name}


@app.post("/api/stocks", response_model=StockOut)
def create_or_update_stock(payload: StockCreate, db: Session = Depends(get_db)):
    try:
        return upsert_stock(
            db, payload.symbol, payload.name, payload.group,
            payload.quantity, payload.cost_price,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.delete("/api/stocks/{symbol}")
def disable_stock(symbol: str, db: Session = Depends(get_db)):
    stock = db.get(Stock, symbol)
    if stock is None:
        raise HTTPException(status_code=404, detail="Stock not found")
    stock.enabled = False
    db.commit()
    return {"status": "disabled", "symbol": symbol}


@app.post("/api/data/sync")
def sync_data(
    symbol: str = Query(..., pattern=r"^\d{6}$"),
    closed_daily_bars_only: bool = False,
    db: Session = Depends(get_db),
):
    stocks = get_stocks(db, symbol)
    if not stocks:
        raise HTTPException(status_code=404, detail="No enabled stocks found")
    results = []
    end_date = latest_completed_daily_end_date() if closed_daily_bars_only else None
    for stock in stocks:
        try:
            result = sync_symbol(db, stock.symbol, end_date=end_date)
            result["requested_end_date"] = end_date
            results.append(result)
        except Exception as exc:
            results.append({"symbol": stock.symbol, "status": "error", "message": str(exc)})
    try:
        market_index_sync = sync_market_index(db, end_date=end_date)
    except Exception as exc:
        market_index_sync = {
            "index_code": BENCHMARK_INDEX_CODE,
            "status": "error",
            "message": str(exc),
        }
    for result in results:
        result["market_index_sync"] = market_index_sync
        if market_index_sync["status"] == "error":
            result.setdefault("warnings", []).append(
                f"上证综指数据同步失败：{market_index_sync['message']}"
            )
        elif market_index_sync.get("warnings"):
            result.setdefault("warnings", []).extend(market_index_sync["warnings"])
        if result["status"] == "ok" and (
            market_index_sync["status"] == "error"
            or market_index_sync["status"] == "partial"
        ):
            result["status"] = "partial"
        result["warnings"] = list(dict.fromkeys(result.get("warnings", [])))
    return results


@app.get("/api/scan")
def scan(
    symbol: str | None = None,
    sort: str = Query("desc", pattern="^(asc|desc)$"),
    db: Session = Depends(get_db),
):
    return scan_universe(db, symbol, score_sort=sort)


@app.get("/api/strategy-pool")
def strategy_pool(
    strategy: str = Query(
        "oversold_rebound",
        pattern="^(score_threshold|oversold_rebound|boll_kdj_rsi|long_term_trend|candlestick_pattern|right_side_pullback|left_side_reversion|low_position_surge|volume_turnover_ma|bias)$",
    ),
    entry_score_threshold: int = Query(ENTRY_SCORE, ge=0, le=100),
    exit_score_threshold: int = Query(EXIT_SCORE, ge=0, le=100),
    db: Session = Depends(get_db),
):
    try:
        return screen_strategy_pool(
            db,
            strategy=strategy,
            entry_score_threshold=entry_score_threshold,
            exit_score_threshold=exit_score_threshold,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/strategy-pool-compare")
def strategy_pool_compare(
    strategies: str = Query(..., min_length=1, description="逗号分隔的策略键"),
    db: Session = Depends(get_db),
):
    keys: list[str] = []
    for raw in strategies.split(","):
        key = raw.strip()
        if key and key not in keys:
            keys.append(key)
    if not keys:
        raise HTTPException(status_code=400, detail="至少选择一个策略")
    if len(keys) > 8:
        raise HTTPException(status_code=400, detail="一次最多对比 8 个策略")

    per_strategy = {}
    for key in keys:
        try:
            per_strategy[key] = screen_strategy_pool(db, strategy=key)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    stocks: dict[str, dict] = {}
    for key, result in per_strategy.items():
        for row in result["stocks"]:
            symbol = row["symbol"]
            item = stocks.get(symbol)
            if item is None:
                item = {
                    "symbol": symbol,
                    "name": row.get("name"),
                    "group": row.get("group"),
                    "entries": {},
                }
                stocks[symbol] = item
            item["entries"][key] = {
                "status": row.get("status"),
                "action": row.get("action"),
                "title": row.get("title"),
                "trade_date": row.get("trade_date"),
                "close": row.get("close"),
                "message": row.get("message"),
            }

    return {
        "strategies": keys,
        "totals": {
            key: {
                "total_count": result["total_count"],
                "screened_count": result["screened_count"],
                "unavailable_count": result["unavailable_count"],
                "action_counts": result["action_counts"],
            }
            for key, result in per_strategy.items()
        },
        "stock_count": len(stocks),
        "stocks": list(stocks.values()),
    }


@app.get("/api/active-sector-top-stocks", include_in_schema=False)
@app.get("/api/industry-rotation-review")
def industry_rotation_review():
    try:
        return get_industry_rotation_review()
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Industry rotation review failed: {exc}",
        ) from exc


@app.post(
    "/api/industry-rotation-review/export",
    response_class=StreamingResponse,
    responses={
        200: {
            "content": {
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": {
                    "schema": {"type": "string", "format": "binary"}
                }
            }
        }
    },
)
def export_industry_rotation_review(
    payload: IndustryRotationReviewOut,
) -> StreamingResponse:
    workbook = create_industry_rotation_workbook(payload)
    filename = create_industry_rotation_filename(payload)
    return StreamingResponse(
        workbook,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={
            "Content-Disposition": (
                f'attachment; filename="industry-rotation-{payload.as_of_date}.xlsx"; '
                f"filename*=UTF-8''{quote(filename, safe='')}"
            )
        },
    )


@app.get("/api/market-review")
def market_review():
    try:
        return get_market_review_report()
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Market review failed: {exc}",
        ) from exc


@app.get("/api/board-industries")
def board_industries():
    try:
        return get_industry_board_options()
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Industry board list failed: {exc}",
        ) from exc


@app.get("/api/board-top-stocks")
@app.get("/api/main-board-chinext-top-stocks")
def board_top_stocks(
    board: str = Query(..., min_length=1, description="行业板块名称"),
    limit: int = Query(10, ge=1, le=50),
    db: Session = Depends(get_db),
):
    try:
        return get_board_top_stocks(db, board=board, limit=limit)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Board ranking failed: {exc}",
        ) from exc


@app.get("/api/backtest", response_model=BacktestOut)
def backtest(
    symbol: str = Query(..., pattern=r"^\d{6}$"),
    strategy: str = Query("score_threshold", pattern="^(score_threshold|oversold_rebound|boll_kdj_rsi)$"),
    initial_capital: float = Query(100_000, gt=0),
    cost_rate: float = Query(0.001, ge=0, le=0.1),
    entry_score_threshold: int = Query(ENTRY_SCORE, ge=0, le=100),
    exit_score_threshold: int = Query(EXIT_SCORE, ge=0, le=100),
    db: Session = Depends(get_db),
):
    try:
        return backtest_symbol(
            db,
            symbol,
            initial_capital,
            cost_rate,
            entry_score_threshold,
            exit_score_threshold,
            strategy,
            include_intraday_advice=(strategy == "oversold_rebound"),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/strategy/ashare-mtf")
def ashare_mtf_strategy(
    symbol: str = Query(..., pattern=r"^\d{6}$"),
    initial_capital: float = Query(100_000, gt=0),
    db: Session = Depends(get_db),
):
    try:
        return analyze_ashare_mtf_symbol(db, symbol, initial_capital)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"A-share MTF analysis failed: {exc}",
        ) from exc


@app.post(
    "/api/backtest/export",
    response_class=StreamingResponse,
    responses={
        200: {
            "content": {
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": {
                    "schema": {"type": "string", "format": "binary"}
                }
            }
        }
    },
)
def export_backtest(payload: BacktestOut) -> StreamingResponse:
    workbook = create_backtest_workbook(payload)
    filename = create_backtest_filename(payload)
    fallback_filename = (
        f"backtest-{payload.symbol}-{payload.start_date}-{payload.end_date}.xlsx"
    )
    return StreamingResponse(
        workbook,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={
            "Content-Disposition": (
                f'attachment; filename="{fallback_filename}"; '
                f"filename*=UTF-8''{quote(filename, safe='')}"
            )
        },
    )


@app.get("/api/backtest/recommend", response_model=BacktestRecommendationOut)
def recommend_backtest_conditions(
    symbol: str = Query(..., pattern=r"^\d{6}$"),
    initial_capital: float = Query(100_000, gt=0),
    cost_rate: float = Query(0.001, ge=0, le=0.1),
    db: Session = Depends(get_db),
):
    try:
        return recommend_backtest_symbol(db, symbol, initial_capital, cost_rate)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


frontend_dist = Path(__file__).resolve().parent.parent / "frontend" / "dist"
if frontend_dist.is_dir():
    app.mount("/", StaticFiles(directory=frontend_dist, html=True), name="frontend")
