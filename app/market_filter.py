import numpy as np
import pandas as pd


BENCHMARK_INDEX_CODE = "000001"
BENCHMARK_INDEX_NAME = "上证综指"
MAX_DAILY_DECLINE_PCT = 1.5


def add_market_buy_filter(
    bars: pd.DataFrame,
    market_index_bars: pd.DataFrame | None,
) -> pd.DataFrame:
    data = bars.copy()
    data["trade_date"] = pd.to_datetime(data["trade_date"]).dt.date

    if market_index_bars is None or market_index_bars.empty:
        return _add_unavailable_filter(data)
    if not {"trade_date", "close"}.issubset(market_index_bars.columns):
        raise ValueError("Market index data must include trade_date and close")

    index = market_index_bars[["trade_date", "close"]].copy()
    index["trade_date"] = pd.to_datetime(index["trade_date"]).dt.date
    index["close"] = pd.to_numeric(index["close"], errors="coerce")
    index = (
        index.dropna(subset=["trade_date", "close"])
        .sort_values("trade_date")
        .drop_duplicates("trade_date", keep="last")
    )
    index["market_index_ma20"] = index["close"].rolling(20, min_periods=20).mean()
    index["market_index_pct_change"] = index["close"].pct_change() * 100
    index["market_index_available"] = (
        index["close"].notna()
        & (index["market_index_ma20"].notna() | index["market_index_pct_change"].notna())
    )
    above_ma20 = index["close"] > index["market_index_ma20"]
    decline_below_limit = index["market_index_pct_change"] > -MAX_DAILY_DECLINE_PCT
    index["market_buy_allowed"] = (
        (above_ma20 | decline_below_limit) & index["market_index_available"]
    ).fillna(False)
    index = index.rename(columns={"close": "market_index_close"})

    data = data.merge(
        index[
            [
                "trade_date",
                "market_index_close",
                "market_index_ma20",
                "market_index_pct_change",
                "market_index_available",
                "market_buy_allowed",
            ]
        ],
        on="trade_date",
        how="left",
    )
    data["market_index_available"] = data["market_index_available"].fillna(False).astype(bool)
    data["market_buy_allowed"] = data["market_buy_allowed"].fillna(False).astype(bool)
    return data


def market_filter_check(row: pd.Series) -> dict[str, bool | str]:
    available = bool(row.get("market_index_available", False))
    name = f"大盘过滤：{BENCHMARK_INDEX_NAME}"
    if not available:
        return {
            "name": name,
            "passed": False,
            "description": "指数收盘数据不足或缺失；按安全规则暂停新买入，卖出信号照常执行",
        }

    close = float(row["market_index_close"])
    ma20 = row["market_index_ma20"]
    pct_change = row["market_index_pct_change"]
    above_ma20 = pd.notna(ma20) and close > float(ma20)
    decline_below_limit = (
        pd.notna(pct_change)
        and float(pct_change) > -MAX_DAILY_DECLINE_PCT
    )
    ma_text = f"{float(ma20):.2f}" if pd.notna(ma20) else "数据不足"
    change_text = f"{float(pct_change):+.2f}%" if pd.notna(pct_change) else "数据不足"
    passed = bool(above_ma20 or decline_below_limit)
    return {
        "name": name,
        "passed": passed,
        "description": (
            f"收盘{close:.2f}，MA20 {ma_text}；当日涨跌{change_text}。"
            "允许条件：收盘高于MA20，或当日跌幅小于1.5%。"
            if passed
            else f"收盘{close:.2f}未站上MA20 {ma_text}，且当日跌幅{change_text}未低于1.5%；"
            "暂停新买入，卖出信号照常执行。"
        ),
    }


def _add_unavailable_filter(data: pd.DataFrame) -> pd.DataFrame:
    data["market_index_close"] = np.nan
    data["market_index_ma20"] = np.nan
    data["market_index_pct_change"] = np.nan
    data["market_index_available"] = False
    data["market_buy_allowed"] = False
    return data
