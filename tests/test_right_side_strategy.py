import pandas as pd
import pytest

from app.right_side_strategy import (
    analyze_right_side,
    backtest_right_side,
    add_right_side_indicators,
    _is_breakout,
    _stop_fall_candle,
)


def _frame(closes, opens, highs, lows, volumes):
    return pd.DataFrame(
        {
            "trade_date": pd.bdate_range("2024-01-02", periods=len(closes)),
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": volumes,
        }
    )


def _base_rows():
    """80 根横盘 + 6 根回落 + T0 放量突破 + 缩量回踩收阳，末尾即首笔买点。"""
    closes, opens, highs, lows, volumes = [], [], [], [], []

    def add(close, open_, high, low, volume):
        closes.append(close)
        opens.append(open_)
        highs.append(high)
        lows.append(low)
        volumes.append(volume)

    for _ in range(80):
        add(20.0, 19.98, 20.12, 19.9, 1_000_000)
    for index in range(6):
        close = 19.9 - index * 0.1
        add(close, close + 0.08, close + 0.1, close - 0.08, 1_000_000)
    add(20.65, 19.45, 20.7, 19.4, 5_000_000)   # T0 突破
    add(19.95, 19.85, 20.0, 19.75, 1_800_000)  # 缩量回踩 + 阳线
    return closes, opens, highs, lows, volumes


def _bars(continuation):
    closes, opens, highs, lows, volumes = _base_rows()
    for close, open_, high, low, volume in continuation:
        closes.append(close)
        opens.append(open_)
        highs.append(high)
        lows.append(low)
        volumes.append(volume)
    return _frame(closes, opens, highs, lows, volumes)


UPTREND_CONTINUATION = [
    (20.2, 19.95, 20.3, 19.9, 2_000_000),
    (20.6, 20.2, 20.7, 20.1, 2_200_000),
    (21.0, 20.6, 21.1, 20.5, 2_000_000),
    (21.4, 21.0, 21.5, 20.9, 2_000_000),
    (21.8, 21.4, 21.9, 21.3, 2_000_000),
    (22.2, 21.8, 22.3, 21.7, 2_000_000),
    (22.6, 22.2, 22.8, 22.1, 2_000_000),
    (21.6, 22.5, 22.6, 21.5, 2_000_000),
    (20.8, 21.5, 21.6, 20.7, 2_000_000),
    (20.5, 20.8, 20.9, 20.4, 2_000_000),
    (20.4, 20.5, 20.6, 20.3, 2_000_000),
    (20.1, 20.3, 20.2, 20.0, 2_000_000),
]

CRASH_CONTINUATION = [
    (19.6, 19.95, 19.8, 19.5, 2_000_000),
    (18.0, 19.6, 19.6, 17.9, 3_000_000),
    (17.6, 17.9, 17.8, 17.5, 2_000_000),
]


def test_breakout_and_pullback_rules_detected():
    data = add_right_side_indicators(_bars([]))
    t0 = data.iloc[-2]
    assert _is_breakout(t0, 1.5)
    assert _stop_fall_candle(data.iloc[-1])[0]
    assert t0["volume"] >= 1.5 * t0["volume_ma5"]
    assert t0["macd_dif"] > t0["macd_dea"] and t0["macd_bar"] > 0


def test_analyze_reports_first_entry_ready():
    analysis = analyze_right_side(_bars([]), symbol="600000")
    assert analysis["strategy"] == "right_side_pullback"
    assert analysis["state"]["stage"] == "first_entry_ready"
    assert analysis["signal"]["action"] == "buy_first"
    assert analysis["state"]["breakout"]["trade_date"] == analysis["chart"]["points"][-2]["trade_date"]
    assert analysis["state"]["pullback"]["stop_fall"] == "阳线"
    assert analysis["plan"]["first_quantity"] > 0
    assert analysis["plan"]["add_quantity"] > 0
    kinds = {marker["kind"] for marker in analysis["chart"]["markers"]}
    assert {"breakout", "pullback", "trigger"} <= kinds
    assert all(check["stage"] for check in analysis["checks"])
    # 阶段二的回踩、守住 MA20 与缩量三条同时满足
    stage_two = next(item for item in analysis["checks"] if item["tone"] == "pullback")
    assert all(condition["passed"] for condition in stage_two["items"])


def test_analyze_includes_volume_ratio_and_turnover_rate():
    bars = _bars([])
    bars["turnover_rate"] = 1.37

    analysis = analyze_right_side(bars, symbol="600000")
    expected_volume_ratio = add_right_side_indicators(bars).iloc[-1]["volume_ratio"]

    assert analysis["indicators"]["volume_ratio"] == pytest.approx(round(expected_volume_ratio, 3))
    assert analysis["indicators"]["turnover_rate"] == pytest.approx(1.37)


def test_backtest_builds_tranches_and_exits_on_ma20_break():
    result = backtest_right_side(_bars(UPTREND_CONTINUATION), symbol="600000")
    assert result["strategy"] == "right_side_pullback"
    assert result["trade_count"] == 1
    trade = result["trades"][0]
    assert trade["tranches"] == 2
    assert trade["exit_reason"] == "跌破MA20"
    assert trade["quantity"] % 100 == 0
    assert trade["entry_date"] < trade["exit_date"]
    assert result["open_position"] is None
    assert result["equity_curve"][-1]["trade_date"] > trade["entry_date"]
    assert result["max_drawdown_pct"] <= 0


def test_backtest_hard_stop_loss():
    result = backtest_right_side(_bars(CRASH_CONTINUATION), symbol="600000", stop_loss_pct=0.065)
    assert result["trade_count"] == 1
    trade = result["trades"][0]
    assert trade["exit_reason"] == "硬止损"
    assert trade["return_pct"] < 0


def test_stop_loss_pct_out_of_range_rejected():
    with pytest.raises(ValueError, match="stop_loss_pct"):
        analyze_right_side(_bars([]), symbol="600000", stop_loss_pct=0.2)


def test_insufficient_bars_rejected():
    bars = _frame([20.0] * 40, [19.98] * 40, [20.1] * 40, [19.9] * 40, [1_000_000] * 40)
    with pytest.raises(ValueError, match="根日线"):
        analyze_right_side(bars, symbol="600001")
