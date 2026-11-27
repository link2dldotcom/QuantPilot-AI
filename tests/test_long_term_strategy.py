from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.long_term_strategy import (
    _detect_box,
    _detect_cup_and_handle,
    _detect_flag,
    _detect_head_shoulders_bottom,
    _detect_rounding_bottom,
    _detect_triangle,
    _detect_w_bottom,
    add_long_term_indicators,
    analyze_long_term,
    backtest_long_term,
    calculate_position,
    detect_confirmed_pivots,
    detect_patterns,
    load_bars_from_csv,
    pivots_as_of,
)


def _make_bars(count: int = 420, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=count)
    trend = np.linspace(10.0, 14.0, count)
    wave = np.sin(np.linspace(0, 10 * np.pi, count)) * 1.3
    close = trend + wave + rng.normal(0, 0.05, count)
    open_price = close + rng.normal(0, 0.08, count)
    high = np.maximum(open_price, close) + np.abs(rng.normal(0, 0.15, count))
    low = np.minimum(open_price, close) - np.abs(rng.normal(0, 0.15, count))
    volume = rng.integers(1_000_000, 5_000_000, count).astype(float)
    return pd.DataFrame(
        {
            "trade_date": dates,
            "open": open_price,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        }
    )


def _pivot(kind: str, price: float, index: int, right: int = 3) -> dict:
    return {
        "kind": kind,
        "price": price,
        "pivot_index": index,
        "confirmed_index": index + right,
        "pivot_date": pd.Timestamp("2024-01-01") + pd.Timedelta(days=index),
        "confirmed_at": pd.Timestamp("2024-01-01") + pd.Timedelta(days=index + right),
    }


def test_indicators_have_finite_values():
    data = add_long_term_indicators(_make_bars())
    last = data.iloc[-1]
    assert last["atr14"] > 0
    assert 0 <= last["rsi14"] <= 100
    assert np.isfinite(last["macd_hist"])
    for column in ("ma5", "ma10", "ma20", "ma60", "volume_ma5", "volume_ma20", "volume_ratio"):
        assert column in data.columns


def test_pivots_record_confirmed_at_and_hide_future_pivots():
    data = add_long_term_indicators(_make_bars())
    pivots = detect_confirmed_pivots(data)
    assert pivots
    for pivot in pivots:
        assert pivot["confirmed_index"] == pivot["pivot_index"] + 3
        assert pivot["confirmed_at"] >= pivot["pivot_date"]

    crafted = [_pivot("low", 10.0, 0)]
    assert pivots_as_of(crafted, pd.Timestamp("2024-01-02")) == []
    assert len(pivots_as_of(crafted, pd.Timestamp("2024-01-10"))) == 1


def test_w_bottom_and_head_shoulders_bottom_detection():
    w_pivots = [
        _pivot("low", 10.0, 0),
        _pivot("high", 12.0, 5),
        _pivot("low", 10.1, 10),
    ]
    w_bottom = _detect_w_bottom(w_pivots, close=12.5)
    assert w_bottom is not None
    assert w_bottom["name"] == "W底"
    assert w_bottom["active"] is True
    assert len(w_bottom["points"]) == 3
    assert [point["trade_date"] for point in w_bottom["points"]] == sorted(
        point["trade_date"] for point in w_bottom["points"]
    )

    hs_pivots = [
        _pivot("low", 10.0, 0),
        _pivot("high", 12.0, 4),
        _pivot("low", 9.0, 8),
        _pivot("high", 12.1, 12),
        _pivot("low", 10.1, 16),
    ]
    hs_bottom = _detect_head_shoulders_bottom(hs_pivots, close=12.5)
    assert hs_bottom is not None
    assert hs_bottom["name"] == "头肩底"
    assert len(hs_bottom["points"]) == 5

    patterns = detect_patterns(
        add_long_term_indicators(_make_bars()), w_pivots
    )
    assert any(pattern["name"] == "W底" for pattern in patterns)


def test_score_signal_and_position_bounds():
    result = analyze_long_term(_make_bars(), symbol="000001", initial_capital=100_000)
    assert result["strategy"] == "long_term_trend"
    assert 0 <= result["total_score"] <= 100
    assert set(result["factor_scores"]) == {
        "trend",
        "momentum",
        "volume",
        "pattern",
        "risk",
        "relative_strength",
    }
    assert abs(sum(result["factor_scores"].values()) - result["total_score"]) < 0.11
    assert set(result["trends"]) == {"monthly", "weekly", "daily"}
    assert result["signal"]["action"] in {"buy_watch", "hold", "exit"}
    assert 0 < len(result["chart"]) <= 120
    assert set(result["chart"][0]) == {"trade_date", "close"}

    position = result["position"]
    assert position["suggested_quantity"] % 100 == 0
    assert position["stop_price"] <= position["close"]
    assert position["position_value"] <= 100_000 * position["max_position_pct"] + 1


def test_position_sizing_respects_risk_and_cap():
    data = add_long_term_indicators(_make_bars())
    position = calculate_position(data, 200_000, risk_pct=0.01, atr_multiple=2.0, max_position_pct=0.2)
    assert position["suggested_quantity"] % 100 == 0
    assert position["position_value"] <= 200_000 * 0.2 + 1
    assert position["risk_per_share"] > 0


def test_csv_adapter_supports_chinese_headers_and_sorts():
    csv_bytes = (
        "日期,开盘,最高,最低,收盘,成交量\n"
        "2024-01-03,10,11,9,10.5,1000\n"
        "2024-01-02,9.5,10,9,9.8,900\n"
    ).encode("utf-8")
    frame = load_bars_from_csv(csv_bytes)
    assert list(frame.columns[:6]) == ["trade_date", "open", "high", "low", "close", "volume"]
    assert frame["trade_date"].is_monotonic_increasing
    assert frame.iloc[0]["close"] == pytest.approx(9.8)

    with pytest.raises(ValueError):
        load_bars_from_csv(b"trade_date,close\n2024-01-02,10\n")


def _frame_from_closes(closes) -> pd.DataFrame:
    values = np.asarray(closes, dtype=float)
    dates = pd.bdate_range("2023-01-02", periods=len(values))
    return pd.DataFrame(
        {
            "trade_date": dates,
            "open": values,
            "high": values * 1.01,
            "low": values * 0.99,
            "close": values,
            "volume": 1_000_000.0,
        }
    )


def test_rounding_bottom_cup_handle_flag_and_box():
    x = np.linspace(-1, 1, 120)
    rounding_closes = 10 + 1.8 * x**2
    rounding_closes[-1] = 12.0
    rounding_data = _frame_from_closes(rounding_closes)
    rounding = _detect_rounding_bottom(rounding_data)
    assert rounding is not None and rounding["name"] == "圆弧底"
    assert rounding["active"] is True
    assert len(rounding["points"]) >= 5

    cup = 12 - 2 * np.sin(np.pi * np.linspace(0, 1, 72))
    handle = np.array([11.9, 11.7, 11.5, 11.4, 11.3, 11.4, 11.7, 12.3])
    cup_handle = _detect_cup_and_handle(_frame_from_closes(np.concatenate([cup, handle])))
    assert cup_handle is not None and cup_handle["name"] == "杯柄"
    assert cup_handle["active"] is True
    assert len(cup_handle["points"]) >= 5

    flag_closes = np.array(
        [10.0] * 35 + [10.5, 11.0, 11.5, 12.0, 12.6, 12.5, 12.4, 12.45, 12.4, 12.9]
    )
    flag = _detect_flag(_frame_from_closes(flag_closes))
    assert flag is not None and flag["name"] == "旗形"
    assert flag["direction"] == "bullish" and flag["active"] is True
    assert len(flag["points"]) == 3

    box_data = _frame_from_closes([10.5] * 39 + [11.5])
    box_pivots = [
        _pivot("low", 10.0, 4),
        _pivot("high", 11.0, 8),
        _pivot("low", 10.02, 12),
        _pivot("high", 11.02, 16),
        _pivot("low", 9.99, 20),
        _pivot("high", 10.98, 24),
    ]
    box = _detect_box(box_data, box_pivots)
    assert box is not None and box["name"] == "箱体整理"
    assert box["active"] is True and box["direction"] == "bullish"
    assert len(box["points"]) == 5
    assert box["points"][0]["trade_date"] == box["points"][-1]["trade_date"]

    assert "圆弧底" in {pattern["name"] for pattern in detect_patterns(rounding_data, [])}


def test_triangle_variants():
    ascending = [
        _pivot("high", 12.0, 5),
        _pivot("low", 10.0, 8),
        _pivot("high", 12.02, 12),
        _pivot("low", 10.8, 15),
    ]
    triangle = _detect_triangle(ascending, close=12.2)
    assert triangle is not None and triangle["name"] == "上升三角形"
    assert triangle["active"] is True
    assert len(triangle["points"]) == 4

    descending = [
        _pivot("high", 12.0, 5),
        _pivot("low", 10.0, 8),
        _pivot("high", 11.2, 12),
        _pivot("low", 10.02, 15),
    ]
    triangle = _detect_triangle(descending, close=9.9)
    assert triangle is not None and triangle["name"] == "下降三角形"
    assert triangle["active"] is True

    symmetrical = [
        _pivot("high", 12.0, 5),
        _pivot("low", 10.0, 8),
        _pivot("high", 11.3, 12),
        _pivot("low", 10.7, 15),
    ]
    triangle = _detect_triangle(symmetrical, close=11.9)
    assert triangle is not None and triangle["name"] == "对称三角形"
    assert triangle["direction"] == "bullish"
    assert triangle["active"] is True


def test_simplified_backtest_returns_metrics():
    result = backtest_long_term(_make_bars(), symbol="000001", initial_capital=100_000)
    assert result["ending_equity"] > 0
    assert -100 <= result["max_drawdown_pct"] <= 0
    assert result["trade_count"] == len(result["trades"])
    for trade in result["trades"]:
        assert trade["exit_date"] >= trade["entry_date"]
        assert trade["quantity"] % 100 == 0
