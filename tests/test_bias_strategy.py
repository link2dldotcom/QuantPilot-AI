import numpy as np
import pandas as pd
import pytest

from types import SimpleNamespace

from fastapi import HTTPException

from app import bias_router, bias_strategy
from app.bias_strategy import (
    _confirmed_swing_lows,
    add_bias_indicators,
    analyze_bias,
    backtest_bias,
)


def _bars(closes, *, turnover=True):
    closes = np.asarray(closes, dtype=float)
    frame = pd.DataFrame({
        "trade_date": pd.bdate_range("2024-01-02", periods=len(closes)),
        "open": closes * 0.995,
        "high": closes * 1.01,
        "low": closes * 0.99,
        "close": closes,
        "volume": np.full(len(closes), 1_000_000.0),
    })
    if turnover:
        frame["turnover_rate"] = 1.5
    return frame


def test_bias_values_match_close_to_rolling_average_formula():
    closes = 20 + np.sin(np.arange(40) / 2)
    data = add_bias_indicators(_bars(closes))
    expected_ma = np.mean(closes[-6:])
    expected_bias = (closes[-1] - expected_ma) / expected_ma * 100

    assert data.iloc[-1]["bias6"] == pytest.approx(expected_bias)


def test_oversold_is_a_watch_signal_in_a_continuing_downtrend():
    closes = 100 * 0.97 ** np.arange(40)

    result = analyze_bias(_bars(closes), symbol="600000")

    assert result["signals"]["BIAS_OVERSOLD"]["status"] == "watch"
    assert result["summary"]["status"] == "watch"
    assert result["signals"]["BIAS_OVERSOLD"]["checks"][-1]["passed"] is False
    assert result["score"]["available_weight_pct"] == 100


def test_confirmed_entry_signal_is_labeled_buy_watch(monkeypatch):
    frame = _bars(np.linspace(10, 12, 40))

    def signal_states(data, index, bias_period, pivots):
        return {
            key: {
                "status": "confirmed" if key == "BIAS_PULLBACK" else "inactive",
                "reason": "fixture",
                "checks": [],
                "evidence": {},
            }
            for key in bias_strategy.BIAS_SIGNAL_KEYS
        }

    monkeypatch.setattr(bias_strategy, "_evaluate_signals", signal_states)

    result = analyze_bias(frame)

    assert result["signals"]["BIAS_PULLBACK"]["action"] == "buy"
    assert "风险收益比及硬性风控待核验" in result["signals"]["BIAS_PULLBACK"]["action_label"]
    assert result["summary"]["action"] == "buy"
    assert "风险收益比" in result["summary"]["action_label"]


def test_exit_conditions_are_labeled_sell_or_watch():
    overbought = analyze_bias(_bars(100 * 1.03 ** np.arange(40)))
    overheat = next(
        signal for signal in overbought["exit_signals"]
        if signal["key"] == "BIAS_OVERHEAT"
    )
    assert overheat["triggered"] is True
    assert overheat["action"] == "sell"
    zero_return = next(
        signal for signal in overbought["exit_signals"]
        if signal["key"] == "BIAS_ZERO_RETURN"
    )
    assert zero_return["triggered"] is False

    crossing_closes = np.full(40, 10.0)
    crossing_closes[-2] = 9.0
    zero_cross = analyze_bias(_bars(crossing_closes))
    zero_return = next(
        signal for signal in zero_cross["exit_signals"]
        if signal["key"] == "BIAS_ZERO_RETURN"
    )
    assert zero_return["triggered"] is True

    closes = np.full(40, 10.0)
    closes[-2:] = 9.0
    trend_break = analyze_bias(_bars(closes))
    ma20_exit = next(
        signal for signal in trend_break["exit_signals"]
        if signal["key"] == "BIAS_MA20_BREAK"
    )
    assert ma20_exit["triggered"] is True
    assert ma20_exit["action"] == "sell"
    assert trend_break["summary"]["action"] == "sell"


def test_missing_turnover_factor_is_excluded_and_score_is_normalized():
    result = analyze_bias(_bars(np.linspace(10, 12, 40), turnover=False))

    assert result["score"]["available_weight_pct"] == 85
    turnover_factor = next(
        factor for factor in result["score"]["factors"]
        if factor["name"] == "量比与换手率配合"
    )
    assert turnover_factor["available"] is False
    assert 0 <= result["score"]["total_score"] <= 100


def test_swing_low_is_confirmed_only_after_three_right_bars():
    lows = np.full(20, 10.0)
    lows[8] = 8.0
    lows[9:12] = 9.0
    frame = _bars(np.full(20, 10.0))
    frame["low"] = lows
    data = add_bias_indicators(frame)

    pivot = next(item for item in _confirmed_swing_lows(data, 6) if item["index"] == 8)

    assert pivot["confirmation_index"] == 11
    assert pivot["confirmation_index"] - pivot["index"] == 3


def test_backtest_enters_on_the_session_after_close_confirmation(monkeypatch):
    dates = pd.bdate_range("2024-01-02", periods=35)
    frame = _bars(np.full(len(dates), 10.0))
    frame["open"] = 10.5

    def signal_states(data, index, bias_period, pivots):
        return {
            key: {"status": "confirmed" if key == "BIAS_PULLBACK" and index == 29 else "inactive"}
            for key in bias_strategy.BIAS_SIGNAL_KEYS
        }

    monkeypatch.setattr(bias_strategy, "_evaluate_signals", signal_states)
    result = backtest_bias(
        frame,
        symbol="600000",
        signal_type="BIAS_PULLBACK",
        exit_rule="ma20_break",
        initial_capital=10_000,
    )

    assert result["open_position"]["entry_date"] == dates[30].date().isoformat()
    assert result["open_position"]["avg_price"] == 10.5
    buy = next(item for item in result["signal_log"] if item["action"] == "buy")
    assert buy["trade_date"] == dates[30].date().isoformat()
    assert result["trade_count"] == 0


def test_backtest_stop_exit_fills_at_following_open(monkeypatch):
    dates = pd.bdate_range("2024-01-02", periods=35)
    frame = _bars(np.full(len(dates), 10.0))
    frame.loc[30, ["open", "high", "low", "close"]] = [10.5, 10.6, 10.4, 10.5]
    frame.loc[31, ["open", "high", "low", "close"]] = [9.7, 9.8, 9.4, 9.5]
    frame.loc[32, ["open", "high", "low", "close"]] = [9.4, 9.5, 9.3, 9.4]

    def signal_states(data, index, bias_period, pivots):
        return {
            key: {"status": "confirmed" if key == "BIAS_PULLBACK" and index == 29 else "inactive"}
            for key in bias_strategy.BIAS_SIGNAL_KEYS
        }

    monkeypatch.setattr(bias_strategy, "_evaluate_signals", signal_states)
    result = backtest_bias(
        frame,
        signal_type="BIAS_PULLBACK",
        exit_rule="ma20_break",
        stop_loss_pct=0.08,
        initial_capital=10_000,
    )

    assert result["trades"][0]["entry_date"] == dates[30].date().isoformat()
    assert result["trades"][0]["exit_date"] == dates[32].date().isoformat()
    assert result["trades"][0]["exit_price"] == 9.4
    assert result["trades"][0]["exit_reason"] == "收盘触发固定比例止损"


def test_analysis_rejects_unsupported_period_and_insufficient_history():
    with pytest.raises(ValueError, match="bias_period"):
        analyze_bias(_bars(np.linspace(10, 12, 40)), bias_period=8)
    with pytest.raises(ValueError, match="至少需要 30 根"):
        analyze_bias(_bars(np.linspace(10, 12, 29)))


def test_analyze_route_uses_local_bars_and_includes_stock_name(monkeypatch):
    bars = _bars(np.linspace(10, 12, 40))
    monkeypatch.setattr(bias_router, "load_bars", lambda db, symbol: bars)
    monkeypatch.setattr(
        bias_router,
        "analyze_bias",
        lambda source, **kwargs: {
            "symbol": kwargs["symbol"],
            "selected_bias_period": kwargs["bias_period"],
        },
    )
    db = SimpleNamespace(get=lambda model, symbol: SimpleNamespace(name="测试股"))

    result = bias_router.analyze(symbol="600000", bias_period=12, db=db)

    assert result == {
        "symbol": "600000",
        "selected_bias_period": 12,
        "stock_name": "测试股",
    }


def test_analyze_route_reports_missing_local_bars(monkeypatch):
    monkeypatch.setattr(bias_router, "load_bars", lambda db, symbol: pd.DataFrame())

    with pytest.raises(HTTPException) as error:
        bias_router.analyze(
            symbol="600000",
            bias_period=6,
            db=SimpleNamespace(),
        )

    assert error.value.status_code == 404
