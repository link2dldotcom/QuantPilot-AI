import pandas as pd
from datetime import date
from sqlalchemy import select
from sqlalchemy.orm import Session
from app.models import (
    Stock,
    DailyBar,
    MarketIndexBar,
    SupplementalDailyFactor,
    ScanResult,
)


def upsert_stock(db: Session, symbol: str, name: str | None = None, group: str = "watchlist",
                 quantity: int = 0, cost_price: float | None = None) -> Stock:
    if group not in {"watchlist", "holding"}:
        raise ValueError("group must be watchlist or holding")
    stock = db.get(Stock, symbol)
    if stock is None:
        stock = Stock(symbol=symbol, name=name, group=group, quantity=quantity, cost_price=cost_price)
        db.add(stock)
    else:
        stock.name = name or stock.name
        stock.group = group
        stock.quantity = quantity
        stock.cost_price = cost_price
        stock.enabled = True
    db.commit()
    db.refresh(stock)
    return stock


def add_scored_stocks_to_management(db: Session, stocks: list[dict]) -> None:
    for item in stocks:
        stock = db.get(Stock, item["symbol"])
        if stock is None:
            stock = Stock(
                symbol=item["symbol"],
                name=item.get("name"),
                group="watchlist",
            )
            db.add(stock)
        else:
            stock.name = item.get("name") or stock.name
            stock.enabled = True
    db.commit()


def get_stocks(db: Session, symbol: str | None = None):
    stmt = select(Stock).where(Stock.enabled.is_(True))
    if symbol:
        stmt = stmt.where(Stock.symbol == symbol)
    return list(db.scalars(stmt.order_by(Stock.symbol)).all())


def get_stored_symbols(db: Session):
    return list(db.scalars(select(DailyBar.symbol).distinct()).all())


def save_bars(db: Session, symbol: str, frame):
    for item in frame.to_dict("records"):
        existing = db.scalar(
            select(DailyBar).where(
                DailyBar.symbol == symbol,
                DailyBar.trade_date == item["trade_date"],
            )
        )
        values = {
            "open": float(item["open"]), "high": float(item["high"]),
            "low": float(item["low"]), "close": float(item["close"]),
            "volume": float(item["volume"]),
            "amount": None if item["amount"] is None else float(item["amount"]),
            "turnover_rate": None if item["turnover_rate"] is None else float(item["turnover_rate"]),
            "pct_change": None if item["pct_change"] is None else float(item["pct_change"]),
        }
        if existing:
            for key, value in values.items():
                setattr(existing, key, value)
        else:
            db.add(DailyBar(symbol=symbol, trade_date=item["trade_date"], **values))
    db.commit()


def load_bars(db: Session, symbol: str):
    rows = db.scalars(
        select(DailyBar).where(DailyBar.symbol == symbol).order_by(DailyBar.trade_date)
    ).all()
    bars = pd.DataFrame([{
        "trade_date": r.trade_date, "open": r.open, "high": r.high,
        "low": r.low, "close": r.close, "volume": r.volume,
        "amount": r.amount, "turnover_rate": r.turnover_rate, "pct_change": r.pct_change,
    } for r in rows])
    if bars.empty:
        return bars

    factor_rows = db.scalars(
        select(SupplementalDailyFactor)
        .where(SupplementalDailyFactor.symbol == symbol)
        .order_by(SupplementalDailyFactor.trade_date)
    ).all()
    factors = pd.DataFrame(
        [{
            "trade_date": r.trade_date,
            "chip_concentration_70": r.chip_concentration_70,
            "main_net_inflow": r.main_net_inflow,
        } for r in factor_rows],
        columns=["trade_date", "chip_concentration_70", "main_net_inflow"],
    )
    return bars.merge(factors, on="trade_date", how="left")


def save_market_index_bars(db: Session, index_code: str, frame):
    for item in frame.to_dict("records"):
        trade_date = item["trade_date"]
        record = db.get(MarketIndexBar, (index_code, trade_date))
        if record is None:
            record = MarketIndexBar(index_code=index_code, trade_date=trade_date)
            db.add(record)
        record.close = float(item["close"])
        change = item.get("pct_change")
        record.pct_change = None if change is None or pd.isna(change) else float(change)
    db.commit()


def load_market_index_bars(db: Session, index_code: str):
    rows = db.scalars(
        select(MarketIndexBar)
        .where(MarketIndexBar.index_code == index_code)
        .order_by(MarketIndexBar.trade_date)
    ).all()
    return pd.DataFrame(
        [
            {
                "trade_date": row.trade_date,
                "close": row.close,
                "pct_change": row.pct_change,
            }
            for row in rows
        ],
        columns=["trade_date", "close", "pct_change"],
    )


def save_supplemental_factors(db: Session, symbol: str, frame):
    for item in frame.to_dict("records"):
        trade_date = item["trade_date"]
        record = db.get(SupplementalDailyFactor, (symbol, trade_date))
        if record is None:
            record = SupplementalDailyFactor(symbol=symbol, trade_date=trade_date)
            db.add(record)
        for field in ("chip_concentration_70", "main_net_inflow"):
            value = item.get(field)
            if value is not None and not pd.isna(value):
                setattr(record, field, float(value))
    db.commit()


def save_scan(db: Session, symbol: str, trade_date: date, result: dict):
    scores = result["factor_scores"]
    record = ScanResult(
        symbol=symbol, trade_date=trade_date, total_score=result["total_score"],
        trend_score=scores["trend"], volume_price_score=scores["volume_price"],
        turnover_score=scores["turnover"], momentum_score=scores["momentum"],
        risk_score=scores["risk"],
        chip_concentration_score=scores.get("chip_concentration"),
        main_fund_flow_score=scores.get("main_fund_flow"),
        signal=result["signal"],
        explanation="；".join(result["explanation"]),
    )
    db.add(record)
    db.commit()
    return record
