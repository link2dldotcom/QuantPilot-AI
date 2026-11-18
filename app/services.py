from datetime import date
from app.data_provider import (
    fetch_active_sectors,
    fetch_daily_bars,
    fetch_sector_constituents,
    fetch_stock_name,
    fetch_supplemental_factors,
)
from app.indicators import add_indicators
from app.scoring import score_latest
from app.models import Stock
from app.repository import (
    get_stocks,
    save_bars,
    save_supplemental_factors,
    load_bars,
    save_scan,
    get_stored_symbols,
)
from app.config import settings
from app.backtest import backtest_bars


def sync_symbol(db, symbol: str):
    stock = db.get(Stock, symbol)
    name = stock.name if stock else None
    warnings = []
    if not name:
        try:
            name = fetch_stock_name(symbol)
        except Exception as exc:
            warnings.append(f"股票名称获取失败：{exc}")
        if name and stock:
            stock.name = name
            db.commit()

    frame = fetch_daily_bars(symbol)
    if frame.empty:
        return {
            "symbol": symbol,
            "name": name,
            "status": "no_data",
            "rows": 0,
            "warnings": warnings,
        }
    save_bars(db, symbol, frame)
    supplemental, supplemental_warnings = fetch_supplemental_factors(symbol)
    warnings.extend(supplemental_warnings)
    if not supplemental.empty:
        save_supplemental_factors(db, symbol, supplemental)
    return {
        "symbol": symbol,
        "name": name,
        "status": "partial" if warnings else "ok",
        "rows": len(frame),
        "latest_date": str(frame.iloc[-1]["trade_date"]),
        "supplemental_rows": len(supplemental),
        "warnings": warnings,
    }


def scan_symbol(db, stock):
    return _score_symbol(db, stock.symbol, stock.name, persist=True)


def score_cached_symbol(db, symbol: str, name: str | None = None):
    return _score_symbol(db, symbol, name, persist=False)


def _score_symbol(db, symbol: str, name: str | None, persist: bool):
    bars = load_bars(db, symbol)
    if len(bars) < settings.min_history_days:
        return {
            "symbol": symbol, "name": name, "status": "insufficient_data",
            "rows": len(bars), "required_rows": settings.min_history_days,
        }
    enriched = add_indicators(bars)
    result = score_latest(enriched)
    latest_date = enriched.iloc[-1]["trade_date"]
    if persist:
        save_scan(db, symbol, latest_date, result)
    return {
        "symbol": symbol, "name": name, "status": "ok",
        "trade_date": str(latest_date), "close": result["metrics"]["close"],
        "total_score": result["total_score"], "signal": result["signal"],
        "factor_scores": result["factor_scores"], "metrics": result["metrics"],
        "available_factors_weight_pct": result["available_factors_weight_pct"],
        "patterns": result["patterns"],
        "explanation": result["explanation"],
    }


def active_sector_top_stocks(db, limit: int = 10, sector_limit: int = 5):
    sectors = [dict(sector) for sector in fetch_active_sectors(sector_limit)]
    members_by_symbol = {}
    names_by_symbol = {}

    for sector in sectors:
        constituents = fetch_sector_constituents(sector["type"], sector["code"])
        sector_symbols = set()
        for constituent in constituents:
            symbol = constituent["symbol"]
            sector_symbols.add(symbol)
            if constituent["name"] and not names_by_symbol.get(symbol):
                names_by_symbol[symbol] = constituent["name"]
            members_by_symbol.setdefault(symbol, []).append(
                {"type": sector["type"], "name": sector["name"]}
            )
        sector["constituent_count"] = len(sector_symbols)
        sector["cached_count"] = 0
        sector["scored_count"] = 0
        sector["_symbols"] = sector_symbols

    stored_symbols = set(get_stored_symbols(db))
    cached_symbols = set(members_by_symbol).intersection(stored_symbols)
    for sector in sectors:
        sector["cached_count"] = len(sector["_symbols"].intersection(cached_symbols))

    scored = []
    insufficient_history_count = 0
    for symbol in sorted(cached_symbols):
        result = score_cached_symbol(db, symbol, names_by_symbol.get(symbol))
        if result["status"] != "ok":
            insufficient_history_count += 1
            continue
        result["sectors"] = members_by_symbol[symbol]
        scored.append(result)

    for sector in sectors:
        sector["scored_count"] = sum(
            1
            for result in scored
            if any(
                item["type"] == sector["type"] and item["name"] == sector["name"]
                for item in result["sectors"]
            )
        )
        del sector["_symbols"]

    scored.sort(key=lambda result: (-result["total_score"], result["symbol"]))
    qualified = [result for result in scored if result["total_score"] > 70]
    candidate_count = len(members_by_symbol)
    return {
        "limit": limit,
        "sector_limit": sector_limit,
        "minimum_score_exclusive": 70,
        "data_scope": "仅对本地已有日线的板块成分股评分；未缓存成分股不会自动同步",
        "candidate_count": candidate_count,
        "scored_count": len(scored),
        "qualified_count": len(qualified),
        "uncached_count": candidate_count - len(cached_symbols),
        "insufficient_history_count": insufficient_history_count,
        "sectors": sectors,
        "stocks": qualified[:limit],
    }


def scan_universe(db, symbol: str | None = None):
    stocks = get_stocks(db, symbol)
    results = [scan_symbol(db, stock) for stock in stocks]
    return sorted(
        results,
        key=lambda x: x.get("total_score", -1),
        reverse=True,
    )


def backtest_symbol(
    db,
    symbol: str,
    initial_capital: float = 100_000,
    cost_rate: float = 0.001,
):
    bars = load_bars(db, symbol)
    if bars.empty:
        raise ValueError(f"No stored daily bars for {symbol}; fetch data first")
    result = backtest_bars(
        bars,
        initial_capital=initial_capital,
        cost_rate=cost_rate,
        minimum_history_days=settings.min_history_days,
    )
    return {"symbol": symbol, **result}
