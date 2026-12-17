import pandas as pd
import pytest

import app.oversold_backtest as oversold
from app import services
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
    macd_check = next(
        check for check in result["today_advice"]["checks"] if "MACD" in check["name"]
    )
    assert macd_check["passed"] is None
    assert "60分钟" in macd_check["description"]


def test_hourly_macd_context_uses_only_completed_bars_through_signal_date():
    times = pd.date_range(end="2025-01-03 14:00", periods=80, freq="h")
    hourly = pd.DataFrame(
        {
            "trade_time": [
                *times,
                pd.Timestamp("2025-01-03 14:30"),
                pd.Timestamp("2025-01-04 09:30"),
            ],
            "close": [*range(80, 0, -1), 500, 1000],
        }
    )

    context = oversold._hourly_macd_context(
        hourly,
        signal_date=pd.Timestamp("2025-01-03").date(),
        as_of=pd.Timestamp("2025-01-03 15:00", tz="Asia/Shanghai"),
    )

    completed = hourly[
        (hourly["trade_time"].dt.date <= pd.Timestamp("2025-01-03").date())
        & (hourly["trade_time"] + pd.Timedelta(minutes=60) <= pd.Timestamp("2025-01-03 15:00"))
    ]
    close = completed["close"]
    dif = close.ewm(span=10, adjust=False, min_periods=10).mean() - close.ewm(
        span=21, adjust=False, min_periods=21
    ).mean()
    histogram = (dif - dif.ewm(span=7, adjust=False, min_periods=7).mean()) * 2
    assert context == pytest.approx((dif.iloc[-1], histogram.iloc[-2], histogram.iloc[-1]))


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
    prepared.loc[58, "cci20"] = -120
    prepared.loc[59, "cci20"] = -110
    prepared.loc[58, "dif"] = 0.01
    prepared.loc[59, "dif"] = 0.01
    prepared.loc[58, "macd_hist"] = 0.2
    prepared.loc[59, "macd_hist"] = 0.1
    monkeypatch.setattr(
        oversold,
        "_hourly_macd_context",
        lambda bars, signal_date, as_of: (-0.01, -0.2, -0.1),
    )
    prepared.loc[59, "buy_signal"] = True
    monkeypatch.setattr(oversold, "add_oversold_indicators", lambda bars: prepared.copy())

    index_bars = _market_index_bars(frame)
    no_position = backtest_oversold_rebound(
        frame,
        market_index_bars=index_bars,
        hourly_bars=pd.DataFrame(),
    )
    assert no_position["today_advice"]["action"] == "buy"
    macd_check = next(
        check for check in no_position["today_advice"]["checks"] if "MACD" in check["name"]
    )
    assert macd_check["passed"] is True
    assert "60M DIF" in macd_check["description"]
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
        hourly_bars=pd.DataFrame(),
    )
    assert blocked_entry["today_advice"]["action"] == "wait"
    assert blocked_entry["today_advice"]["checks"][4]["passed"] is False


def test_oversold_advice_buys_when_three_of_five_conditions_pass(monkeypatch):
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
    # A 空间、B KDJ、D 成交量 满足；C MACD 与 E CCI 不满足 → 3/5
    prepared.loc[59, "mb"] = 10.2
    prepared.loc[59, "lb"] = 10.2
    prepared.loc[58, "j"] = -1
    prepared.loc[59, "j"] = 0
    prepared.loc[59, "k"] = 10
    prepared.loc[59, "d"] = 11
    prepared.loc[59, "ma10_vol"] = 1200
    prepared.loc[59, "ma50_vol"] = 1500
    prepared.loc[58, "cci20"] = -90
    prepared.loc[59, "cci20"] = -80
    monkeypatch.setattr(oversold, "add_oversold_indicators", lambda bars: prepared.copy())
    monkeypatch.setattr(
        oversold,
        "_hourly_macd_context",
        lambda bars, signal_date, as_of: (0.01, 0.2, 0.1),
    )

    result = backtest_oversold_rebound(
        frame,
        market_index_bars=_market_index_bars(frame),
        hourly_bars=pd.DataFrame(),
    )

    advice = result["today_advice"]
    assert advice["action"] == "buy"
    assert "3/5" in advice["detail"]
    passed = [check["passed"] for check in advice["checks"]]
    assert passed[0] is True and passed[1] is True and passed[3] is True
    assert passed[2] is False and passed[5] is False


def test_oversold_advice_waits_below_three_conditions(monkeypatch):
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
    # 只有 A、B 满足（D 放量、C/E 不满足）→ 2/5
    prepared.loc[59, "mb"] = 10.2
    prepared.loc[59, "lb"] = 10.2
    prepared.loc[58, "j"] = -1
    prepared.loc[59, "j"] = 0
    prepared.loc[59, "k"] = 10
    prepared.loc[59, "d"] = 11
    prepared.loc[59, "ma10_vol"] = 900
    prepared.loc[59, "ma50_vol"] = 900
    prepared.loc[58, "cci20"] = -90
    prepared.loc[59, "cci20"] = -80
    monkeypatch.setattr(oversold, "add_oversold_indicators", lambda bars: prepared.copy())
    monkeypatch.setattr(
        oversold,
        "_hourly_macd_context",
        lambda bars, signal_date, as_of: (0.01, 0.2, 0.1),
    )

    result = backtest_oversold_rebound(
        frame,
        market_index_bars=_market_index_bars(frame),
        hourly_bars=pd.DataFrame(),
    )

    advice = result["today_advice"]
    assert advice["action"] == "wait"
    assert "2/5" in advice["detail"]


def test_oversold_advice_respects_market_filter_with_three_conditions(monkeypatch):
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
    prepared.loc[59, "ma10_vol"] = 1200
    prepared.loc[59, "ma50_vol"] = 1500
    prepared.loc[58, "cci20"] = -90
    prepared.loc[59, "cci20"] = -80
    monkeypatch.setattr(oversold, "add_oversold_indicators", lambda bars: prepared.copy())
    monkeypatch.setattr(
        oversold,
        "_hourly_macd_context",
        lambda bars, signal_date, as_of: (0.01, 0.2, 0.1),
    )
    blocked_index = _market_index_bars(frame)
    blocked_index.loc[len(blocked_index) - 1, "close"] = 98.0
    blocked_index.loc[len(blocked_index) - 2, "close"] = 100.0

    result = backtest_oversold_rebound(
        frame,
        market_index_bars=blocked_index,
        hourly_bars=pd.DataFrame(),
    )

    advice = result["today_advice"]
    assert advice["action"] == "wait"
    assert advice["title"] == "大盘过滤未通过，暂停买入"
    assert advice["checks"][4]["passed"] is False


def test_backtest_symbol_fetches_hourly_data_only_when_advice_is_requested(monkeypatch):
    hourly_bars = pd.DataFrame(
        {"trade_time": [pd.Timestamp("2025-01-03 14:00")], "close": [10.0]}
    )
    fetches = []
    received = {}
    monkeypatch.setattr(services, "load_bars", lambda db, symbol: _bars())
    monkeypatch.setattr(
        services,
        "load_market_index_bars",
        lambda db, code: pd.DataFrame(),
    )
    monkeypatch.setattr(services, "fetch_intraday_bars", lambda *args, **kwargs: (
        fetches.append((args, kwargs)) or hourly_bars
    ))
    monkeypatch.setattr(
        services,
        "backtest_oversold_rebound",
        lambda bars, **kwargs: received.update(kwargs) or {"today_advice": {}},
    )
    db = type("FakeDb", (), {"get": lambda self, model, symbol: None})()

    services.backtest_symbol(db, "600001", strategy="oversold_rebound")
    assert fetches == []

    services.backtest_symbol(
        db,
        "600001",
        strategy="oversold_rebound",
        include_intraday_advice=True,
    )

    assert len(fetches) == 1
    assert fetches[0][0] == ("600001", "60")
    assert received["hourly_bars"] is hourly_bars
    assert received["hourly_advice_as_of"] is not None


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
