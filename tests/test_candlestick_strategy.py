import pandas as pd
import pytest

from app.candlestick_strategy import (
    add_candlestick_indicators,
    analyze_candlestick,
    backtest_candlestick,
    derive_signal,
    detect_candle_patterns,
    score_factors,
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
        {"total": 60.0}, patterns, trends, row, prior_high_5=10.5
    )
    assert triggered["action"] == "buy_watch"
    assert "前置" in triggered["detail"]

    # 未站上近5日高点仍保持观察
    waiting = derive_signal(
        {"total": 60.0}, patterns, trends, row, prior_high_5=12.0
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
