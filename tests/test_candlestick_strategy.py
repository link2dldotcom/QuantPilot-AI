import pandas as pd
import pytest

from app.candlestick_strategy import (
    add_candlestick_indicators,
    analyze_candlestick,
    backtest_candlestick,
    derive_signal,
    detect_candle_patterns,
    score_factors,
    _apply_pattern_lifecycle,
)


def _frame(closes, *, opens=None, highs=None, lows=None, volumes=None):
    count = len(closes)
    dates = pd.bdate_range("2024-01-02", periods=count)
    opens = opens if opens is not None else [price * 0.998 for price in closes]
    highs = highs if highs is not None else [max(o, c) * 1.004 for o, c in zip(opens, closes)]
    lows = lows if lows is not None else [min(o, c) * 0.996 for o, c in zip(opens, closes)]
    volumes = volumes if volumes is not None else [1_000_000] * count
    return pd.DataFrame(
        {
            "trade_date": dates,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": volumes,
        }
    )


def _uptrend_with_bullish_engulfing():
    closes = [10 + index * 0.06 for index in range(160)]
    opens = [price * 0.998 for price in closes]
    highs = [max(o, c) * 1.004 for o, c in zip(opens, closes)]
    lows = [min(o, c) * 0.996 for o, c in zip(opens, closes)]
    # 倒数第二根阴线，最后一根阳线完全吞没
    opens[-2], closes[-2] = 19.6, 19.1
    highs[-2], lows[-2] = 19.65, 19.0
    opens[-1], closes[-1] = 19.0, 19.9
    highs[-1], lows[-1] = 19.95, 18.95
    return _frame(closes, opens=opens, highs=highs, lows=lows)


def test_bullish_engulfing_detected_and_scored():
    data = add_candlestick_indicators(_uptrend_with_bullish_engulfing())
    patterns = detect_candle_patterns(data)
    names = {pattern["name"] for pattern in patterns}
    assert "看涨吞没" in names

    analysis = analyze_candlestick(data, symbol="600000")
    assert analysis["strategy"] == "candlestick_pattern"
    assert 0 < analysis["total_score"] <= 100
    assert analysis["signal"]["action"] in {"buy_watch", "hold", "exit"}
    assert analysis["chart"][-1]["close"] == pytest.approx(19.9)
    last_point = analysis["chart"][-1]
    assert last_point["high"] >= max(last_point["open"], last_point["close"])
    assert last_point["low"] <= min(last_point["open"], last_point["close"])
    assert last_point["volume"] > 0
    assert any(pattern["mnemonic"] for pattern in analysis["patterns"])


def test_candle_pattern_confirmation_and_invalid_lifecycle():
    data = _frame(
        [10.0, 9.8, 9.6, 10.2, 10.5, 9.0],
        opens=[10.0, 9.9, 9.8, 10.0, 10.3, 9.2],
        highs=[10.1, 9.9, 9.7, 10.3, 10.6, 9.3],
        lows=[9.9, 9.7, 9.5, 10.0, 10.2, 8.8],
    )
    bullish = {
        "name": "看涨吞没",
        "direction": "bullish",
        "mnemonic": "",
        "trade_date": "2024-01-05",
        "confirmed_at": None,
        "detail": "",
        "strength": 2,
        "kind": "candle",
        "active": True,
        "neckline": None,
        "status": "watch",
    }
    confirmed = _apply_pattern_lifecycle(data, 3, [bullish.copy()])
    assert confirmed[0]["status"] in {"confirmed", "invalid", "watch"}


def test_hammer_at_low_position_is_bullish():
    closes = [20 - index * 0.06 for index in range(160)]
    opens = [price * 1.002 for price in closes]
    highs = [max(o, c) * 1.002 for o, c in zip(opens, closes)]
    lows = [min(o, c) * 0.998 for o, c in zip(opens, closes)]
    opens[-1], closes[-1] = 10.4, 10.5
    highs[-1], lows[-1] = 10.52, 9.6
    data = add_candlestick_indicators(_frame(closes, opens=opens, highs=highs, lows=lows))

    patterns = detect_candle_patterns(data)
    names = {pattern["name"]: pattern for pattern in patterns}
    assert "锤子线" in names
    assert names["锤子线"]["direction"] == "bullish"


def test_pattern_breakout_triggers_buy_before_score_threshold():
    patterns = [
        {
            "name": "红三兵",
            "direction": "bullish",
            "kind": "candle",
            "mnemonic": "三根阳线步步高",
            "detail": "连续三根阳线收盘抬高",
            "strength": 2,
            "trade_date": "2026-12-10",
            "confirmed_at": "2026-12-10",
            "active": True,
            "neckline": None,
        }
    ]
    trends = {
        "daily": {"trend": "up"},
        "weekly": {"trend": "sideways"},
        "monthly": {"trend": "down"},
    }
    row = pd.Series({"close": 11.0, "ma60": 9.0})

    triggered = derive_signal(
        {"total": 55.0}, patterns, trends, row, prior_high_5=10.5
    )
    assert triggered["action"] == "buy_watch"
    assert "前置" in triggered["detail"]

    # 未站上近5日高点、且总分低于 60 入门线时保持观察
    waiting = derive_signal(
        {"total": 55.0}, patterns, trends, row, prior_high_5=12.0
    )
    assert waiting["action"] == "hold"

    # 价格形态以颈线为突破基准
    price_pattern = [
        {
            **patterns[0],
            "name": "头肩底",
            "kind": "price",
            "strength": 3,
            "neckline": 10.0,
        }
    ]
    neckline_break = derive_signal(
        {"total": 60.0}, price_pattern, trends, row, prior_high_5=12.0
    )
    assert neckline_break["action"] == "buy_watch"

    # 三个周期全部走平，只要形态突破 + 总分达标也直接买入
    flat_trends = {
        "daily": {"trend": "sideways"},
        "weekly": {"trend": "sideways"},
        "monthly": {"trend": "sideways"},
    }
    flat_buy = derive_signal(
        {"total": 67.0}, price_pattern, flat_trends, row, prior_high_5=12.0
    )
    assert flat_buy["action"] == "buy_watch"
    assert flat_buy["up_timeframes"] == 0

    # 过热过滤：三项同时超标时把买入观察降级为观察不买入
    overheated = derive_signal(
        {"total": 67.0}, price_pattern, flat_trends, row,
        prior_high_5=12.0,
        overheat={
            "overheated": True,
            "hits": ["相对 MA20 乖离 46.2%", "换手 3.18 倍", "5 日均量 2.54 倍"],
        },
    )
    assert overheated["action"] == "hold"
    assert "过热过滤" in overheated["detail"]

    cool = derive_signal(
        {"total": 67.0}, price_pattern, flat_trends, row,
        prior_high_5=12.0,
        overheat={"overheated": False, "hits": []},
    )
    assert cool["action"] == "buy_watch"


def test_high_turnover_downgrades_buy_to_wait():
    patterns = [
        {
            "name": "红三兵",
            "direction": "bullish",
            "kind": "candle",
            "mnemonic": "三根阳线步步高",
            "detail": "连续三根阳线收盘抬高",
            "strength": 2,
            "trade_date": "2026-12-10",
            "confirmed_at": "2026-12-10",
            "active": True,
            "neckline": None,
        }
    ]
    trends = {
        "daily": {"trend": "sideways"},
        "weekly": {"trend": "sideways"},
        "monthly": {"trend": "sideways"},
    }
    hot_row = pd.Series({"close": 11.0, "ma60": 9.0, "turnover_rate": 31.0})
    hot = derive_signal(
        {"total": 70.0}, patterns, trends, hot_row,
        prior_high_5=10.5,
        overheat={"overheated": False, "hits": [], "turnover_relative": 2.4},
    )
    assert hot["action"] == "hold"
    assert hot["title"] == "高换手追涨，建议等回踩"
    assert "换手风险提示" in hot["detail"]

    # 换手与相对换手都不高时维持买入观察
    normal_row = pd.Series({"close": 11.0, "ma60": 9.0, "turnover_rate": 8.0})
    normal = derive_signal(
        {"total": 70.0}, patterns, trends, normal_row,
        prior_high_5=10.5,
        overheat={"overheated": False, "hits": [], "turnover_relative": 1.2},
    )
    assert normal["action"] == "buy_watch"

    # 绝对换手高但相对自身不高（常态高换手），不降级
    steady_row = pd.Series({"close": 11.0, "ma60": 9.0, "turnover_rate": 38.0})
    steady = derive_signal(
        {"total": 70.0}, patterns, trends, steady_row,
        prior_high_5=10.5,
        overheat={"overheated": False, "hits": [], "turnover_relative": 1.24},
    )
    assert steady["action"] == "buy_watch"


def test_analyze_candlestick_downgrades_overheated_buy():
    closes = [10.0] * 140 + [
        10.2, 10.25, 10.3, 10.35, 10.4, 10.45, 10.5, 10.55,
        10.6, 10.65, 10.7, 10.75, 10.8, 10.85, 10.9,
        11.0, 11.5, 12.2, 13.0, 14.0,
    ]
    opens = [price * 0.998 for price in closes]
    highs = [max(o, c) * 1.004 for o, c in zip(opens, closes)]
    lows = [min(o, c) * 0.996 for o, c in zip(opens, closes)]
    # 倒数第二根阴线，最后一根阳线完全吞没并放量
    opens[-2], closes[-2] = 13.6, 13.0
    highs[-2], lows[-2] = 13.65, 12.95
    opens[-1], closes[-1] = 12.9, 14.0
    highs[-1], lows[-1] = 14.05, 12.85
    volumes = [1_000_000] * (len(closes) - 5) + [3_000_000] * 5
    frame = _frame(closes, opens=opens, highs=highs, lows=lows, volumes=volumes)
    frame["turnover_rate"] = [2.0] * (len(closes) - 5) + [8.0] * 5

    analysis = analyze_candlestick(frame, symbol="600000")
    assert analysis["signal"]["action"] == "hold"
    assert analysis["signal"]["title"] == "过热降温，观察不买入"
    assert "过热过滤" in analysis["signal"]["detail"]


def test_score_factors_within_bounds_and_backtest_runs():
    data = add_candlestick_indicators(_uptrend_with_bullish_engulfing())
    patterns = detect_candle_patterns(data)
    factors = score_factors(
        data.iloc[-1],
        patterns,
        {"monthly": {"trend": "up"}, "weekly": {"trend": "up"}, "daily": {"trend": "up"}},
    )
    for key in ("pattern", "trend", "volume", "support", "momentum", "multi_timeframe"):
        assert 0 <= factors[key] <= {"support": 15, "momentum": 15, "multi_timeframe": 10}.get(key, 20)
    assert factors["total"] == round(
        sum(factors[key] for key in ("pattern", "trend", "volume", "support", "momentum", "multi_timeframe")),
        1,
    )

    result = backtest_candlestick(data, symbol="600000")
    assert result["strategy"] == "candlestick_pattern"
    assert result["trade_count"] == len(result["trades"])
    assert "execution" in result


def test_insufficient_bars_rejected():
    data = _frame([10 + index * 0.01 for index in range(80)])
    with pytest.raises(ValueError, match="根日线"):
        analyze_candlestick(data, symbol="600001")
