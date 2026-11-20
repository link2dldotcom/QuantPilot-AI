from __future__ import annotations

import math
from datetime import datetime, time, timedelta, timezone

import numpy as np
import pandas as pd


STRATEGY_NAME = "ashare_mtf"
LOT_SIZE = 100
CHINA_TIMEZONE = timezone(timedelta(hours=8))


def _with_indicators(bars: pd.DataFrame, *, intraday: bool) -> pd.DataFrame:
    required = ("open", "high", "low", "close", "volume")
    missing = [column for column in required if column not in bars.columns]
    if missing:
        raise ValueError(f"MTF bars missing columns: {missing}")

    data = bars.copy()
    sort_column = "trade_time" if intraday else "trade_date"
    if sort_column not in data.columns:
        raise ValueError(f"MTF bars missing {sort_column}")
    data[sort_column] = pd.to_datetime(data[sort_column], errors="coerce")
    for column in required:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = (
        data.dropna(subset=[sort_column, *required])
        .sort_values(sort_column)
        .drop_duplicates(sort_column, keep="last")
        .reset_index(drop=True)
    )
    if data.empty or not np.isfinite(data[list(required)].to_numpy()).all():
        raise ValueError("MTF bars must contain finite OHLCV values")
    if (data[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("MTF prices must be positive")
    if (data["volume"] < 0).any() or (data["high"] < data["low"]).any():
        raise ValueError("MTF bars contain invalid volume or price ranges")

    close = data["close"]
    data["ema20"] = close.ewm(span=20, adjust=False, min_periods=20).mean()
    data["ema60"] = close.ewm(span=60, adjust=False, min_periods=60).mean()
    fast = close.ewm(span=12, adjust=False, min_periods=12).mean()
    slow = close.ewm(span=26, adjust=False, min_periods=26).mean()
    data["dif"] = fast - slow
    data["dea"] = data["dif"].ewm(span=9, adjust=False, min_periods=9).mean()
    data["macd_hist"] = data["dif"] - data["dea"]
    data["volume_ma5"] = data["volume"].rolling(5, min_periods=5).mean()
    data["volume_ma10"] = data["volume"].rolling(10, min_periods=10).mean()
    return data


def _check(name: str, passed: bool | None, description: str) -> dict:
    return {"name": name, "passed": passed, "description": description}


def _is_bullish_candle(data: pd.DataFrame) -> bool:
    if len(data) < 3:
        return False
    latest = data.iloc[-1]
    previous = data.iloc[-2]
    two_bars_back = data.iloc[-3]
    body = abs(float(latest["close"]) - float(latest["open"]))
    lower_wick = min(float(latest["open"]), float(latest["close"])) - float(latest["low"])
    hammer = lower_wick >= max(body * 2, float(latest["close"]) * 0.003)
    engulfing = (
        float(previous["close"]) < float(previous["open"])
        and float(latest["close"]) > float(latest["open"])
        and float(latest["open"]) <= float(previous["close"])
        and float(latest["close"]) >= float(previous["open"])
    )
    first_body_midpoint = (
        float(two_bars_back["open"]) + float(two_bars_back["close"])
    ) / 2
    morning_star = (
        float(two_bars_back["close"]) < float(two_bars_back["open"])
        and abs(float(previous["close"]) - float(previous["open"]))
        < abs(float(two_bars_back["close"]) - float(two_bars_back["open"])) * 0.5
        and float(latest["close"]) > float(latest["open"])
        and float(latest["close"]) > first_body_midpoint
    )
    return bool(hammer or engulfing or morning_star)


def _bottom_divergence(data: pd.DataFrame) -> bool:
    if len(data) < 12:
        return False
    prior = data.iloc[-12:-2]
    prior_low_index = prior["low"].idxmin()
    current = data.iloc[-1]
    return bool(
        float(current["low"]) < float(data.loc[prior_low_index, "low"])
        and float(current["dif"]) > float(data.loc[prior_low_index, "dif"])
    )


def _second_golden_cross(data: pd.DataFrame) -> bool:
    if len(data) < 22:
        return False
    dif = data["dif"]
    dea = data["dea"]
    crosses_up = (dif > dea) & (dif.shift(1) <= dea.shift(1))
    crosses_down = (dif < dea) & (dif.shift(1) >= dea.shift(1))
    previous_crosses = crosses_up.iloc[-21:-1]
    if not bool(crosses_up.iloc[-1]) or float(dif.iloc[-1]) >= 0:
        return False
    earlier = len(data) - 21 + np.flatnonzero(previous_crosses.to_numpy())
    return any(
        bool(crosses_down.iloc[position + 1 : -1].any())
        for position in earlier
    )


def _daily_volume_expansion(daily: pd.DataFrame) -> bool:
    if len(daily) < 25:
        return False
    recent = daily["volume"].iloc[-5:]
    prior_average = float(daily["volume"].iloc[-25:-5].mean())
    return bool(
        prior_average > 0
        and float(daily["volume_ma5"].iloc[-1])
        > float(daily["volume_ma10"].iloc[-1])
        and (recent > prior_average * 1.2).any()
    )


def evaluate_ashare_mtf(
    daily_bars: pd.DataFrame,
    hourly_bars: pd.DataFrame,
    quarter_hour_bars: pd.DataFrame,
    market_index_bars: pd.DataFrame,
    *,
    now: datetime | None = None,
    position_quantity: int = 0,
    initial_capital: float = 100_000,
) -> dict:
    """Evaluate the short-swing 1D + 60M + 15M A-share setup."""
    if position_quantity < 0:
        raise ValueError("position_quantity must not be negative")
    if not math.isfinite(initial_capital) or initial_capital <= 0:
        raise ValueError("initial_capital must be a finite positive number")

    daily = _with_indicators(daily_bars, intraday=False)
    hourly = _with_indicators(hourly_bars, intraday=True)
    quarter = _with_indicators(quarter_hour_bars, intraday=True)
    if len(daily) < 60 or len(hourly) < 60 or len(quarter) < 26:
        raise ValueError(
            "Insufficient MTF history: need 60 daily, 60 hourly, and "
            "26 15-minute bars"
        )

    current = now or datetime.now(CHINA_TIMEZONE)
    if current.tzinfo is not None:
        current = current.astimezone(CHINA_TIMEZONE).replace(tzinfo=None)
    else:
        current = current.replace(tzinfo=None)
    current_date = current.date()
    current_time = current.time()
    completed_hourly = hourly[
        hourly["trade_time"] + pd.Timedelta(minutes=60) <= pd.Timestamp(current)
    ]
    completed_quarter = quarter[
        quarter["trade_time"] + pd.Timedelta(minutes=15) <= pd.Timestamp(current)
    ]
    if completed_hourly.empty or completed_quarter.empty:
        raise ValueError("No completed 60-minute and 15-minute bars are available")
    hourly = completed_hourly.reset_index(drop=True)
    quarter = completed_quarter.reset_index(drop=True)

    latest_daily = daily.iloc[-1]
    latest_hourly = hourly.iloc[-1]
    previous_hourly = hourly.iloc[-2]
    latest_quarter = quarter.iloc[-1]

    index = market_index_bars.copy()
    if not {"trade_date", "close"}.issubset(index.columns):
        raise ValueError("Market index data must include trade_date and close")
    index["trade_date"] = pd.to_datetime(index["trade_date"], errors="coerce")
    index["close"] = pd.to_numeric(index["close"], errors="coerce")
    index = (
        index.dropna(subset=["trade_date", "close"])
        .sort_values("trade_date")
        .drop_duplicates("trade_date", keep="last")
        .reset_index(drop=True)
    )
    index["ema20"] = index["close"].ewm(
        span=20, adjust=False, min_periods=20
    ).mean()
    index["pct_change"] = index["close"].pct_change() * 100
    eligible_index = index[index["trade_date"] <= latest_daily["trade_date"]]
    market_available = (
        len(eligible_index) >= 21
        and eligible_index.iloc[-1]["trade_date"].date()
        == latest_daily["trade_date"].date()
    )
    market_row = eligible_index.iloc[-1] if market_available else None
    market_ok = False
    if market_row is not None:
        above_ema20 = float(market_row["close"]) > float(market_row["ema20"])
        stabilizing = (
            pd.notna(market_row["pct_change"])
            and float(market_row["pct_change"]) > -1.5
            and (
                len(eligible_index) < 2
                or float(market_row["close"])
                >= float(eligible_index.iloc[-2]["close"])
            )
        )
        market_ok = bool(above_ema20 or stabilizing)

    daily_trend = bool(
        float(latest_daily["close"]) > float(latest_daily["ema20"])
        and float(latest_daily["close"]) > float(latest_daily["ema60"])
        and float(latest_daily["ema20"]) > float(latest_daily["ema60"])
    )
    daily_macd = bool(
        pd.notna(latest_daily["dif"])
        and pd.notna(latest_daily["dea"])
        and float(latest_daily["dif"]) > 0
        and float(latest_daily["dea"]) > 0
    )
    volume_expansion = _daily_volume_expansion(daily)

    support_candidates = [
        float(latest_hourly["ema20"]),
        float(latest_hourly["ema60"]),
    ]
    support = min(
        support_candidates,
        key=lambda value: abs(float(latest_hourly["low"]) / value - 1),
    )
    near_support = bool(
        float(latest_hourly["low"]) <= support * 1.02
        and float(latest_hourly["close"]) >= support * 0.97
    )
    recent_peak_volume = float(hourly["volume"].iloc[-21:-3].max())
    pullback_volume = float(hourly["volume"].iloc[-3:].mean())
    volume_contraction = recent_peak_volume > 0 and pullback_volume < recent_peak_volume * 0.5
    hourly_momentum = bool(
        float(latest_hourly["macd_hist"]) < 0
        and float(latest_hourly["macd_hist"])
        > float(previous_hourly["macd_hist"])
    )

    in_trading_window = bool(
        current_time >= time(10, 30) and current_time < time(14, 45)
    )
    current_day_bars = quarter[
        quarter["trade_time"].dt.date == current_date
    ].reset_index(drop=True)
    current_day_is_live = not current_day_bars.empty
    macd_turn = bool(
        _bottom_divergence(quarter)
        or _second_golden_cross(quarter)
    )
    breakout = bool(
        len(quarter) >= 6
        and float(latest_quarter["close"]) > float(latest_quarter["ema20"])
        and float(latest_quarter["close"])
        > float(quarter["high"].iloc[-6:-1].max())
        and float(latest_quarter["volume"]) > float(latest_quarter["volume_ma10"])
    )
    bullish_candle = _is_bullish_candle(quarter)

    checks = [
        _check(
            "大盘环境",
            market_ok if market_available else None,
            (
                "指数高于EMA20或当日止跌，且未触发单日大跌过滤"
                if market_available
                else "指数历史不足，无法核验大盘环境"
            ),
        ),
        _check("板块热度", None, "当前未接入个股所属板块的实时排名与资金流"),
        _check("日线多头排列", daily_trend, "要求收盘高于EMA20/EMA60且EMA20高于EMA60"),
        _check("日线MACD零轴", daily_macd, "要求MACD DIF与DEA均位于零轴上方"),
        _check("日线上涨放量", volume_expansion, "近5日需至少有一日成交量高于前20日均量的1.2倍"),
        _check("60M回调支撑", near_support, "回踩EMA20/EMA60附近，且收盘未明显跌破支撑"),
        _check("60M回调缩量", volume_contraction, "最近3根60M均量低于前期峰值量的50%"),
        _check("60M空头动能衰减", hourly_momentum, "MACD绿柱为负且较前一根缩短"),
        _check(
            "15M操作时段",
            in_trading_window and current_day_is_live,
            "仅分析当日10:30至14:45之前的已完成15M K线",
        ),
        _check("15M MACD转强", macd_turn, "零轴下方底背离或MACD金叉确认"),
        _check("15M放量突破EMA20", breakout, "需放量突破近5根高点并重新站上EMA20"),
        _check("15M止跌K线", bullish_candle, "需出现长下影线或看涨吞没"),
        _check("公告与ST风险", None, "未接入点时公告、ST、停牌与解禁信息，请人工核验"),
    ]

    chart_setup = all(
        check["passed"] is True
        for check in checks
        if check["name"] not in {"板块热度", "公告与ST风险"}
    )
    action = "wait"
    title = "等待多周期条件"
    detail = "入场条件尚未全部满足；该结果仅为规则筛查，不构成投资建议。"
    suggested_quantity = 0

    if chart_setup and position_quantity == 0:
        entry_price = float(latest_quarter["close"])
        risk_per_share = entry_price - support * 0.98
        if risk_per_share > 0:
            trial_budget = initial_capital * 0.5
            risk_budget = initial_capital * 0.02
            shares_by_budget = math.floor(trial_budget / entry_price / LOT_SIZE) * LOT_SIZE
            shares_by_risk = math.floor(risk_budget / risk_per_share / LOT_SIZE) * LOT_SIZE
            suggested_quantity = min(shares_by_budget, shares_by_risk)

    if position_quantity > 0:
        trail_broken = float(latest_hourly["close"]) < float(latest_hourly["ema20"])
        hard_stop = float(latest_hourly["close"]) < support * 0.98
        latest_daily_volume_peak = (
            len(daily) >= 21
            and float(latest_daily["volume"]) > float(daily["volume"].iloc[-21:-1].max())
        )
        daily_body = abs(float(latest_daily["close"]) - float(latest_daily["open"]))
        upper_wick = float(latest_daily["high"]) - max(
            float(latest_daily["open"]),
            float(latest_daily["close"]),
        )
        stagnant_or_upper_shadow = (
            latest_daily_volume_peak
            and (
                abs(float(latest_daily["close"]) / float(latest_daily["open"]) - 1) < 0.005
                or upper_wick >= max(daily_body * 1.5, float(latest_daily["close"]) * 0.003)
            )
        )
        if hard_stop:
            action, title = "sell", "跌破60M支撑止损"
            detail = "收盘低于60M支撑2%以上；A股T+1下按下一交易日计划评估止损。"
            suggested_quantity = position_quantity
        elif trail_broken:
            action, title = "sell", "跌破60M EMA20"
            detail = "60M收盘跌破EMA20，趋势止盈条件触发；按下一交易日计划评估退出。"
            suggested_quantity = position_quantity
        elif stagnant_or_upper_shadow and float(latest_quarter["close"]) < float(latest_quarter["ema20"]):
            action, title = "reduce", "放量滞涨且15M失守EMA20"
            detail = "冲高放量滞涨后15M跌破EMA20，建议评估减仓约50%。"
            suggested_quantity = min(
                position_quantity,
                max(LOT_SIZE, (position_quantity // 2 // LOT_SIZE) * LOT_SIZE),
            )
        else:
            action, title = "hold", "60M趋势未破"
            detail = "持仓暂未触发本策略退出条件，继续以60M EMA20跟踪。"
    elif chart_setup:
        title = "图表共振候选，待人工核验"
        detail = (
            "日线趋势、60M缩量回调与15M确认条件满足，但板块热度和公告/ST风险未接入；"
            "完成人工核验前不生成买入建议。"
        )

    return {
        "strategy": STRATEGY_NAME,
        "signal_date": current_date.isoformat(),
        "close": round(float(latest_quarter["close"]), 4),
        "action": action,
        "title": title,
        "detail": detail,
        "chart_setup": chart_setup,
        "checks": checks,
        "position_quantity": position_quantity,
        "suggested_quantity": suggested_quantity,
        "execution": "信号为研究参考；A股T+1下买入后次日方可卖出",
        "timeframes": {
            "daily_bars": len(daily),
            "hourly_bars": len(hourly),
            "quarter_hour_bars": len(quarter),
        },
        "data_warning": (
            "板块热度、资金流及公告/ST/停牌风险未接入；请人工核验。"
            "候选股数按50%试探仓和单笔风险不超过2%估算，跳空仍可能扩大亏损；"
            "本地持仓未记录开仓日，无法判断次日补仓；"
            "分钟线为按需行情源数据，不构成完整历史回测。"
        ),
    }
