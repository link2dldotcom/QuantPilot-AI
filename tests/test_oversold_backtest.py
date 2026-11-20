import pandas as pd
import pytest

import app.oversold_backtest as oversold
from app.oversold_backtest import (
    add_oversold_indicators,
    backtest_oversold_rebound,
    passes_fundamental_filter,
)


def _bars(rows=60):
    return pd.DataFrame(
        {
            "trade_date": pd.date_range("2025-01-01", periods=rows).date,
            "open": [10.0] * rows,
            "high": [10.5] * rows,
            "low": [9.5] * rows,
            "close": [10.0] * rows,
            "volume": [1000.0] * rows,
        }
    )


def _market_index_bars(bars):
    dates = list(bars["trade_date"])
    previous_date = (pd.Timestamp(dates[0]) - pd.Timedelta(days=1)).date()
    return pd.DataFrame(
        {
            "trade_date": [previous_date, *dates],
            "close": [100.0] * (len(dates) + 1),
        }
    )


def test_kdj_uses_recursive_sma_and_fundamental_filter_bounds():
    smoothed = oversold._recursive_sma(pd.Series([9.0, 0.0, 9.0]), 3)
    assert smoothed.tolist() == pytest.approx([9.0, 6.0, 7.0])

    assert passes_fundamental_filter(
        is_st=False, is_suspended=False, profit_yoy_pct=0.01, pe_ttm=44.99
    )
    assert not passes_fundamental_filter(
        is_st=False, is_suspended=False, profit_yoy_pct=0, pe_ttm=20
    )
    assert not passes_fundamental_filter(
        is_st=True, is_suspended=False, profit_yoy_pct=10, pe_ttm=20
    )
    assert not passes_fundamental_filter(
        is_st=False, is_suspended=False, profit_yoy_pct=10, pe_ttm=45
    )


def test_oversold_indicators_and_empty_backtest_return_expected_fields():
    frame = add_oversold_indicators(_bars())

    assert {"ub", "mb", "lb", "dif", "dea", "macd_hist", "k", "d", "j", "cci", "cci20", "sell_cci_overbought", "ma10_vol", "ma50_vol"} <= set(frame.columns)
    assert frame["buy_signal"].dtype == bool
    result = backtest_oversold_rebound(_bars())

    assert result["strategy"] == "oversold_rebound"
    assert result["trade_count"] == 0
    assert result["sharpe_ratio"] is None
    assert result["fundamental_filter_applied"] is False
    assert len(result["chart_data"]) == 60
    assert result["total_return_pct"] == 0


def test_today_advice_uses_latest_signal_and_managed_position(monkeypatch):
    frame = _bars()
    prepared = add_oversold_indicators(frame)
    for column in (
        "buy_signal",
        "sell_lower_break",
        "sell_new_low",
        "sell_upper_band",
        "sell_j_overbought",
        "touch_mid",
    ):
        prepared[column] = False
    prepared.loc[59, "mb"] = 10.2
    prepared.loc[59, "lb"] = 10.2
    prepared.loc[58, "j"] = -1
    prepared.loc[59, "j"] = 0
    prepared.loc[59, "k"] = 10
    prepared.loc[59, "d"] = 11
    prepared.loc[58, "macd_hist"] = -0.2
    prepared.loc[59, "macd_hist"] = -0.1
    prepared.loc[59, "dif"] = -0.01
    prepared.loc[59, "ma10_vol"] = 1200
    prepared.loc[59, "ma50_vol"] = 1500
    prepared.loc[59, "buy_signal"] = True
    monkeypatch.setattr(oversold, "add_oversold_indicators", lambda bars: prepared.copy())

    index_bars = _market_index_bars(frame)
    no_position = backtest_oversold_rebound(
        frame,
        market_index_bars=index_bars,
    )
    assert no_position["today_advice"]["action"] == "buy"
    assert no_position["today_advice"]["checks"][4]["passed"] is True
    assert no_position["today_advice"]["signal_date"] == "2025-03-01"
    assert all(
        check["passed"] for check in no_position["today_advice"]["checks"][:4]
    )
    assert "最低价" in no_position["today_advice"]["checks"][0]["description"]

    prepared.loc[59, "buy_signal"] = False
    prepared.loc[59, "touch_mid"] = True
    monkeypatch.setattr(oversold, "add_oversold_indicators", lambda bars: prepared.copy())
    held_position = backtest_oversold_rebound(frame, position_quantity=300)
    assert held_position["today_advice"]["action"] == "reduce"
    assert held_position["today_advice"]["suggested_quantity"] == 100

    stopped_position = backtest_oversold_rebound(
        frame, position_quantity=300, cost_price=11
    )
    assert stopped_position["today_advice"]["action"] == "sell"
    assert stopped_position["today_advice"]["suggested_quantity"] == 300

    prepared.loc[59, "buy_signal"] = True
    blocked_index_bars = index_bars.copy()
    blocked_index_bars.loc[len(blocked_index_bars) - 1, "close"] = 98
    blocked_entry = backtest_oversold_rebound(
        frame,
        market_index_bars=blocked_index_bars,
    )
    assert blocked_entry["today_advice"]["action"] == "wait"
    assert blocked_entry["today_advice"]["checks"][4]["passed"] is False


def test_oversold_strategy_fills_on_next_open_and_applies_exit_costs(monkeypatch):
    frame = _bars(55)
    frame.loc[53, ["open", "high", "low", "close"]] = [11.0, 11.2, 10.8, 11.0]
    frame.loc[54, ["open", "high", "low", "close"]] = [12.0, 12.2, 11.8, 12.0]
    prepared = frame.copy()
    prepared["mb"] = 11.0
    prepared["ub"] = 15.0
    prepared["lb"] = 8.0
    prepared["ma10_vol"] = 1000.0
    prepared["ma50_vol"] = 1000.0
    prepared["dif"] = -0.1
    prepared["macd_hist"] = -0.1
    prepared["j"] = 10.0
    prepared["k"] = 10.0
    prepared["d"] = 20.0
    prepared["buy_signal"] = False
    prepared["sell_lower_break"] = False
    prepared["sell_new_low"] = False
    prepared["sell_upper_band"] = False
    prepared["sell_j_overbought"] = False
    prepared["touch_mid"] = False
    prepared.loc[50, "buy_signal"] = True
    prepared.loc[52, "touch_mid"] = True
    monkeypatch.setattr(oversold, "add_oversold_indicators", lambda bars: prepared.copy())

    index_bars = _market_index_bars(frame)
    blocked_index_bars = index_bars.copy()
    blocked_index_bars.loc[51, "close"] = 98
    blocked_result = backtest_oversold_rebound(
        frame,
        initial_capital=10_000,
        market_index_bars=blocked_index_bars,
    )
    assert blocked_result["trade_count"] == 0

    result = backtest_oversold_rebound(
        frame,
        initial_capital=10_000,
        market_index_bars=index_bars,
    )

    assert result["trade_count"] == 1
    trade = result["trades"][0]
    assert trade["entry_date"] == str(frame.iloc[51]["trade_date"])
    assert trade["exit_date"] == str(frame.iloc[54]["trade_date"])
    assert trade["exit_reason"] == "mid_rejection"
    assert trade["entry_price"] > 10
    assert trade["exit_price"] == pytest.approx(12 * (1 - oversold.SLIPPAGE_RATE))
    assert trade["pnl"] > 0
    assert trade["return_pct"] > 0
    assert result["ending_equity"] - result["initial_capital"] == pytest.approx(
        trade["pnl"], abs=0.01
    )
    assert result["chart_data"][51]["buy"] is True
    assert result["chart_data"][53]["sell"] is True
    assert result["chart_data"][51]["buy_price"] == pytest.approx(trade["entry_price"])
    assert result["chart_data"][53]["sell_price"] == pytest.approx(
        11 * (1 - oversold.SLIPPAGE_RATE)
    )
    assert result["commission_rate_pct"] == pytest.approx(0.025)
    assert result["stamp_tax_rate_pct"] == pytest.approx(0.05)
    assert result["slippage_rate_pct"] == pytest.approx(0.1)


def test_oversold_strategy_closes_open_position_at_period_end(monkeypatch):
    frame = _bars(55)
    prepared = frame.copy()
    prepared["mb"] = 11.0
    prepared["ub"] = 15.0
    prepared["lb"] = 8.0
    prepared["ma10_vol"] = 1000.0
    prepared["ma50_vol"] = 1000.0
    prepared["dif"] = -0.1
    prepared["macd_hist"] = -0.1
    prepared["j"] = 10.0
    prepared["k"] = 10.0
    prepared["d"] = 20.0
    for column in (
        "buy_signal",
        "sell_lower_break",
        "sell_new_low",
        "sell_upper_band",
        "sell_j_overbought",
        "touch_mid",
    ):
        prepared[column] = False
    prepared.loc[52, "buy_signal"] = True
    monkeypatch.setattr(oversold, "add_oversold_indicators", lambda bars: prepared.copy())

    result = backtest_oversold_rebound(
        frame,
        initial_capital=10_000,
        market_index_bars=_market_index_bars(frame),
    )

    assert result["trade_count"] == 1
    assert result["trades"][0]["entry_date"] == str(frame.iloc[53]["trade_date"])
    assert result["trades"][0]["exit_date"] == str(frame.iloc[54]["trade_date"])
    assert result["trades"][0]["exit_reason"] == "end_of_period"
    assert result["chart_data"][53]["buy"] is True
    assert result["chart_data"][54]["sell"] is True
    assert result["ending_equity"] < result["initial_capital"]
